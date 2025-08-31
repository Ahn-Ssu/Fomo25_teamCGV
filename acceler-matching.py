import os
# os.environ['NCCL_P2P_LEVEL'] = 'NVL'
# os.environ['NCCL_P2P_DISABLE'] = '1'
# os.environ['NCCL_IB_DISABLE'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch
import torch.nn.functional as F
from monai import transforms
from monai.data import DataLoader
from monai.utils import set_determinism
from tqdm import tqdm


from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs


from cosine_annealing_warmup import CosineAnnealingWarmupRestarts
import model.fomo as fomo
from task_dataset import task1_MRI_supportdataset, task1_MRI_supportdataset_val
from misc.augmentation_generator import task1_augmentations

from sklearn.model_selection import KFold
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score,roc_auc_score

from misc import misc
import yaml
from datetime import date
import glob

def tensor_to_grid_2d_k(tensor, k=1, max_images=4):
    """
    3D multi-modal 텐서를 TensorBoard용 2D grid로 변환
    - tensor: [B, C, H, W, D]
    - k: 모달리티 수(채널별로 가로로 붙임)
    - max_images: 총 전시 이미지 수 (B * k를 합친 뒤 최대 이 수만큼)
    """
    B, C, H, W, D = tensor.shape
    tensor = tensor.detach().cpu().float()
    # [0,1] normalize per sample
    tensor_norm = tensor


    # 채널(k)를 가로로 붙임, batch에서 max_images//k만큼 추출
    num_batches = min(B, max_images // k)
    grids = []
    for b in range(num_batches):
        # slice 중앙값만 뽑아서 2D로 [C, H, W]
        mid_d = D // 2
        slice_imgs = tensor_norm[b, :k, :, :, mid_d] # [k, H, W]
        # k개의 모달리티를 가로로 concat [H, W*k]
        concat_a = torch.cat([slice_imgs[i:i+1] for i in range(k)], dim=2)
        
        # slice 중앙값만 뽑아서 2D로 [C, H, W]
        mid_d = W // 2
        slice_imgs = tensor_norm[b, :k, :, mid_d, :] # [k, H, W]
        # k개의 모달리티를 가로로 concat [H, W*k]
        concat_s = torch.cat([slice_imgs[i:i+1] for i in range(k)], dim=2)
        
        # slice 중앙값만 뽑아서 2D로 [C, H, W]
        mid_d = H // 2
        slice_imgs = tensor_norm[b, :k, mid_d, :, :] # [k, H, W]
        # k개의 모달리티를 가로로 concat [H, W*k]
        concat_c = torch.cat([slice_imgs[i:i+1] for i in range(k)], dim=2)
        
        concat = torch.cat([concat_a, concat_c, concat_s], dim=1)
        grids.append(concat)
    # 여러 배치라면 [H*num_batches, W*k]
    grid = torch.cat(grids, dim=2)
    return grid  # TensorBoard: dataformats="HW"
    
# for reproducibility purposes set a seed
set_determinism(42)


ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
accelerator = Accelerator(mixed_precision='bf16', kwargs_handlers=[ddp_kwargs])
# accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
device = accelerator.device
print(f'\t {accelerator.is_main_process=}, {device=}')


# CUDA_VISIBLE_DEVICES='0,1,2,3' accelerate launch --num_processes 4 --multi_gpu --gpu_ids='all' --main_process_port 29500 acceler-VCM-newSemantics.py
misc.setup_for_distributed(accelerator.is_local_main_process) # verbose =1 only for main process


print('dataset prep')
# scan_case별 MRI 수 계산
subject_dir_list = glob.glob('/root/FOMO-MRI/fomo-task1/preprocessed/sub*/ses*')
print(f'Number of scan cases: {len(subject_dir_list)}')



t1_keys = ['adc', 'dwi','flair','additional']
t1_transforms = transforms.Compose(task1_augmentations(keys=t1_keys))
t1_val_transforms = transforms.Compose(task1_augmentations(keys=t1_keys, train=False))


kf = KFold(n_splits=5)
for fold, (train_idx, val_idx) in enumerate(kf.split(subject_dir_list)):
    train_files = [subject_dir_list[i] for i in train_idx]
    val_files = [subject_dir_list[i] for i in val_idx]
    
    
    t1_train_dataset = task1_MRI_supportdataset(subject_dir_list=train_files,
                                    transform=t1_transforms,
                                    k=1)
    t1_val_dataset = task1_MRI_supportdataset_val(val_subject_list=val_files,
                                                  trained_subject_list=train_files,
                                                  transform=t1_val_transforms)
    print(len(train_files), len(val_files), len(t1_train_dataset), len(t1_val_dataset))
    t1_train_loader = DataLoader(t1_train_dataset, batch_size=1, shuffle=True, num_workers=8, persistent_workers=False, drop_last=True)
    t1_val_loader = DataLoader(t1_val_dataset, batch_size=1, shuffle=True, num_workers=2, persistent_workers=False, drop_last=False)
    print('\t datset, BZ, loader done')


    print('model construction, load the weights')
    model = fomo.Unet_mixer_matching(
        dimension=3,  # Only 3D supported for now
        input_nc=1,  # number of input channels
        output_nc=16,  # number of output channels
        num_downs=4,  # number of downsampling layers
        ngf=16,  # channel multiplier
        num_modality=4
        )
    model.load_weight_from_state_dict('/root/fomo25/experiments/stage2-prep3-evalBN-rework/2025-08-28/weight/0/model.pt')

    print('training stratagy - DDPM schduler, scale_factor, optimizer, scheduler')


    n_epochs = 20
    init_lr = 5e-4
    scale = 1e-1


    iteration_per_epc = len(t1_train_loader) // accelerator.num_processes
    target_iter = n_epochs * iteration_per_epc # 62 is # number of train dataset // the size of BZ
    warm_up = iteration_per_epc * 1


    optimizer = torch.optim.AdamW(params=model.parameters(), lr=init_lr, weight_decay=0.01)
    # optimizer = torch.optim.AdamW(params=learnable.parameters(), lr=init_lr, weight_decay=0.05)
    scheduler = CosineAnnealingWarmupRestarts(optimizer=optimizer, first_cycle_steps=target_iter//2, max_lr=init_lr, min_lr=init_lr*scale, warmup_steps=warm_up, gamma=0.8)
    global_steps = 0
    # global_steps = 1000 * 62 # run epoch number * iteration per epoch
    print(f"\t training CFG done")


    if accelerator.is_main_process:
        from torch.utils.tensorboard import SummaryWriter
        # out_dir = f'/root/fomo25/experiments/test'
        out_dir = f'/root/fomo25/experiments/task1-inval/linMix+Conv+MN+encoderUNf/fold{fold}'
        os.makedirs(out_dir, exist_ok=True)
        writer = SummaryWriter(out_dir)
        # with open(f'{out_dir}/cfg.yaml', 'w') as file:
        #     yaml.dump(d, file)

    
    print(type(model))

    model, t1_train_loader, t1_val_loader, optimizer, scheduler = accelerator.prepare(
        model, t1_train_loader, t1_val_loader, optimizer, scheduler
    )

    print(type(model))


    # we can load the pre-trained weights if needed
    
    # global_steps = 5 * iteration_per_epc # run epoch number * iteration per epoch
    # scheduler.step(global_steps)


    if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
        model.module.train()
    else:
        model.train()

    for epoch in range(n_epochs):
        epoch_loss = 0
        if accelerator.is_main_process:
            progress_bar = tqdm(enumerate(t1_train_loader), total=len(t1_train_loader), ncols=120)
            progress_bar.set_description(f"Epoch {epoch}")
        else:
            progress_bar = enumerate(t1_train_loader)
        
        
        train_pred = []
        train_label = []
        train_prob = []
        train_loss = []
        for step, batch in progress_bar:
            # if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
            #     print('sanity check:', model.module.model[1].weight, model.module.model[0].weight[0]) # BN no learning check
            # else:
            #     print('sanity check:', model.model[1].weight, model.module.model[0].weight[0])
            support_images, support_labels, target_image, target_label = batch
            # print(support_images.shape, support_labels.shape, target_image.shape, target_label.shape)
            # k1_image, = batch
            optimizer.zero_grad(set_to_none=True)

            pred = model(target_image=target_image,
                            support_set_images=support_images,
                            support_set_labels_one_hot=support_labels, 
                            train=True, memory_supports=False, inference=False)
            # print(pred.shape)
            # loss = F.cross_entropy(pred, target_label)
            loss = F.nll_loss(torch.log(pred+1e-8), target_label)

            accelerator.backward(loss)
            optimizer.step()
            scheduler.step(global_steps)
            global_steps += 1 

            epoch_loss += loss.item()
            # prob = F.softmax(pred, dim=1)[:, 1]
            prob = pred[:, 1] # already prob since we use softmax function
            predictions, labels, probs = accelerator.gather_for_metrics((pred.argmax(dim=1), target_label, prob))
            train_pred.append(predictions.detach().cpu().numpy())
            train_label.append(labels.detach().cpu().numpy())
            train_prob.append(probs.detach().cpu().numpy())
            train_loss.append(loss.detach().cpu().numpy())
            
            
            if accelerator.is_main_process:
                writer.add_scalar("Epoch Loss", epoch_loss / (step + 1), global_steps)
                writer.add_scalar("Learning Rate", scheduler.get_lr()[0], global_steps)
                progress_bar.set_postfix({'loss': f'{epoch_loss / (step + 1):.4f}',
                                        'LR': f'{scheduler.get_lr()[0]:.4f}'})
                
                
        if accelerator.is_main_process:
            train_pred = np.concatenate(train_pred)
            train_label = np.concatenate(train_label)
            train_prob = np.concatenate(train_prob)
            train_loss = np.stack(train_loss)
            
            # AUROC 계산
            try:
                auroc = roc_auc_score(train_label, train_prob)
            except ValueError:
                auroc = float('nan')  # 클래스가 한쪽에 몰리면 AUROC 계산 불가

            # precision_score, recall_score, f1_score
            # Log confusion matrix
            cm = confusion_matrix(train_label, train_pred, labels=[0, 1])
            precision_scores = precision_score(train_label, train_pred, average=None)
            recall_scores = recall_score(train_label, train_pred, average=None)
            accuracy_scores = accuracy_score(train_label, train_pred)
            writer.add_scalar("train/Precision", precision_scores.mean(), global_steps)
            writer.add_scalar("train/Recall", recall_scores.mean(), global_steps)
            writer.add_scalar("train/ACC", accuracy_scores, global_steps)
            writer.add_scalar("train/auroc", auroc, global_steps)
            writer.add_scalar("Loss/Train Loss", train_loss.mean(), global_steps)
            writer.add_scalar("Learning Rate", scheduler.get_lr()[0], global_steps)
            writer.flush()
            print('[train monitor] -->', 'loss', f'{train_loss.mean():.4f}',
                    'Precision:', f'{precision_scores.mean():.4f}',
                    'Recall:', f'{recall_scores.mean():.4f}',
                    'Accuracy:', f'{accuracy_scores:.4f}',
                    'AUROC:', f'{auroc:.4f}'
                    )
        
        ################### Training Monitor: sampling comparison ####################
        val_pred = []
        val_label = []
        val_prob = []
        val_loss = []
        register_flag = False
        if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
            model.module.eval()
        else:
            model.eval()
        for batch in t1_val_loader:
            support_images, support_labels, target_image, target_label = batch
            # print(support_images.shape, support_labels.shape, target_image.shape, target_label.shape)
            with torch.no_grad():
                # if not register_flag:
                #     result = model(target_image=target_image,
                #                 support_set_images=support_images,
                #                 support_set_labels_one_hot=support_labels, 
                #                 train=False, memory_supports=True, inference=False)
                    
                #     print(result, 'support_registration results')
                
                pred = model(target_image=target_image,
                               support_set_images=support_images,
                               support_set_labels_one_hot=support_labels, 
                               train=False, memory_supports=False, inference=True)
            
            loss = F.nll_loss(torch.log(pred + 1e-8), target_label)
            prob = pred[:, 1]
            predictions, labels, probs = accelerator.gather_for_metrics((pred.argmax(dim=1), target_label, prob))
            val_pred.append(predictions.detach().cpu().numpy())
            val_label.append(labels.detach().cpu().numpy())
            val_prob.append(probs.detach().cpu().numpy())
            val_loss.append(loss.detach().cpu().numpy())
            
        if accelerator.is_main_process:
            val_pred = np.concatenate(val_pred)
            val_label = np.concatenate(val_label)
            val_prob = np.concatenate(val_prob)
            val_loss = np.stack(val_loss)
            
            # AUROC 계산
            try:
                auroc = roc_auc_score(val_label, val_prob)
            except ValueError:
                auroc = float('nan')  # 클래스가 한쪽에 몰리면 AUROC 계산 불가
            
            # Log confusion matrix
            cm = confusion_matrix(val_label, val_pred, labels=[0, 1])
            precision_scores = precision_score(val_label, val_pred, average=None)
            recall_scores = recall_score(val_label, val_pred, average=None)
            accuracy_scores = accuracy_score(val_label, val_pred)
            writer.add_scalar("inval/Precision Score", precision_scores.mean(), global_steps)
            writer.add_scalar("inval/Recall Score", recall_scores.mean(), global_steps)
            writer.add_scalar("inval/ACC", accuracy_scores, global_steps)
            writer.add_scalar("inval/auroc", auroc, global_steps)
            writer.add_scalar("Loss/Val Loss", val_loss.mean(), global_steps)
            writer.flush()
            print('[val monitor] -->', 'loss', f'{val_loss.mean():.4f}',
                    'Precision:', f'{precision_scores.mean():.4f}',
                    'Recall:', f'{recall_scores.mean():.4f}',
                    'Accuracy:', f'{accuracy_scores:.4f}',
                    'AUROC:', f'{auroc:.4f}'
                    )
            
    if accelerator.is_main_process:
        val_path = f'{out_dir}/weight/{n_epochs}'
        os.makedirs(val_path, exist_ok=True)
        torch.save(model.state_dict(), f'{val_path}/model.pt')