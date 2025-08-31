import os
os.environ['NCCL_P2P_LEVEL'] = 'NVL'
os.environ['NCCL_P2P_DISABLE'] = '1'
os.environ['NCCL_IB_DISABLE'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
import torch
import torch.nn.functional as F
from monai import transforms
from monai.data import DataLoader
from monai.utils import set_determinism
from tqdm import tqdm


from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs


from cosine_annealing_warmup import CosineAnnealingWarmupRestarts
import model.regFomo as regFomo
from task_dataset import task3_MRI_dataset
from misc.augmentation_generator import task3_augmentations

from sklearn.model_selection import KFold
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score,roc_auc_score
from scipy.stats import pearsonr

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


ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
accelerator = Accelerator(mixed_precision='bf16', kwargs_handlers=[ddp_kwargs])
# accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])
device = accelerator.device
print(f'\t {accelerator.is_main_process=}, {device=}')


# CUDA_VISIBLE_DEVICES='0,1,2,3' accelerate launch --num_processes 4 --multi_gpu --gpu_ids='all' --main_process_port 29500 acceler-VCM-newSemantics.py
misc.setup_for_distributed(accelerator.is_local_main_process) # verbose =1 only for main process


print('dataset prep')
# scan_case별 MRI 수 계산
subject_dir_list = glob.glob('/root/FOMO-MRI/fomo-task3/preprocessed/sub*/ses*')
print(f'Number of scan cases: {len(subject_dir_list)}')



t3_keys = ['t1', 't2']
t3_transforms = transforms.Compose(task3_augmentations(keys=t3_keys, train=False))
t3_val_transforms = transforms.Compose(task3_augmentations(keys=t3_keys, train=False))


kf = KFold(n_splits=5)
for fold, (train_idx, val_idx) in enumerate(kf.split(subject_dir_list)):
    train_files = [subject_dir_list[i] for i in train_idx]
    val_files = [subject_dir_list[i] for i in val_idx]
    
    
    t3_train_dataset = task3_MRI_dataset(subject_dir_list=train_files,
                                    transform=t3_transforms)
    t3_val_dataset = task3_MRI_dataset(subject_dir_list=val_files,
                                    transform=t3_transforms)
    print(len(train_files), len(val_files), len(t3_train_dataset), len(t3_val_dataset))
    saver = transforms.SaveImage()
    
    # sample = t3_train_dataset[1]
    # saver(sample[0], filename='/root/fomo25/monitor/dataform')
    # exit()
    t3_train_loader = DataLoader(t3_train_dataset, batch_size=1, shuffle=True, num_workers=8, persistent_workers=False, drop_last=True)
    t3_val_loader = DataLoader(t3_val_dataset, batch_size=1, shuffle=True, num_workers=2, persistent_workers=False, drop_last=False)
    print('\t datset, BZ, loader done')


    print('model construction, load the weights')
    # model = fomo.Unet_mixer_ssf(
    #     dimension=3,  # Only 3D supported for now
    #     input_nc=1,  # number of input channels
    #     output_nc=16,  # number of output channels
    #     num_downs=4,  # number of downsampling layers
    #     ngf=16,  # channel multiplier
    #     num_modality=4,
    #     use_ssf=True
    #     )
    model = regFomo.Unet_mixer_reg(
        dimension=3,  # Only 3D supported for now
        input_nc=1,  # number of input channels
        output_nc=16,  # number of output channels
        num_downs=4,  # number of downsampling layers
        ngf=16,  # channel multiplier
        num_modality=2
        )
    model.load_weight_from_state_dict('/root/fomo25/experiments/stage2-prep3/2025-08-20/weight/15/model.pt')

    print('training stratagy - DDPM schduler, scale_factor, optimizer, scheduler')


    n_epochs = 20
    init_lr = 5e-4
    scale = 1e-1


    iteration_per_epc = len(t3_train_loader) // accelerator.num_processes
    target_iter = n_epochs * iteration_per_epc # 62 is # number of train dataset // the size of BZ
    warm_up = iteration_per_epc * (n_epochs//20)


    optimizer = torch.optim.AdamW(params=model.parameters(), lr=init_lr, weight_decay=0.01)
    # optimizer = torch.optim.AdamW(params=learnable.parameters(), lr=init_lr, weight_decay=0.05)
    scheduler = CosineAnnealingWarmupRestarts(optimizer=optimizer, first_cycle_steps=target_iter//2, max_lr=init_lr, min_lr=init_lr*scale, warmup_steps=warm_up, gamma=0.8)
    global_steps = 0
    # global_steps = 1000 * 62 # run epoch number * iteration per epoch
    print(f"\t training CFG done")


    if accelerator.is_main_process:
        from torch.utils.tensorboard import SummaryWriter
        # out_dir = f'/root/fomo25/experiments/test'
        out_dir = f'/root/fomo25/experiments/task3-inval/stage3-FF-noAug/fold{fold}'
        os.makedirs(out_dir, exist_ok=True)
        writer = SummaryWriter(out_dir)
        # with open(f'{out_dir}/cfg.yaml', 'w') as file:
        #     yaml.dump(d, file)

    
    print(type(model))

    model, t3_train_loader, t3_val_loader, optimizer, scheduler = accelerator.prepare(
        model, t3_train_loader, t3_val_loader, optimizer, scheduler
    )

    print(type(model))
    print(out_dir)


    # we can load the pre-trained weights if needed
    
    # global_steps = 5 * iteration_per_epc # run epoch number * iteration per epoch
    # scheduler.step(global_steps)

    
    if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
        model.module.train()
        # model.module.apply(misc.set_bn_eval)
    else:
        model.train()
        # model.apply(misc.set_bn_eval)

    for epoch in range(n_epochs):
        epoch_loss = 0
        if accelerator.is_main_process:
            progress_bar = tqdm(enumerate(t3_train_loader), total=len(t3_train_loader), ncols=120)
            progress_bar.set_description(f"{fold}-fold | Epoch {epoch}")
        else:
            progress_bar = enumerate(t3_train_loader)
        
        
        train_pred = []
        train_label = []
        for step, batch in progress_bar:
            # if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
            #     print('sanity check:', model.module.encoder.model[1].norm.training, model.module.encoder.model[1].norm.weight ) # BN no learning check
            # else:
            #     print('sanity check:', model.encoder.model[1].weight, model.encoder.model[0].weight[0])
            image, label = batch
            # k1_image, = batch
            optimizer.zero_grad(set_to_none=True)

            pred = model(image)
            loss = F.l1_loss(pred[:, 0], label/100)

            accelerator.backward(loss)
            optimizer.step()
            scheduler.step(global_steps)
            global_steps += 1 

            epoch_loss += loss.item() * 100
            predictions, labels = accelerator.gather_for_metrics((pred, label))
            train_pred.append(predictions.detach().cpu().numpy())
            train_label.append(labels.detach().cpu().numpy())
            
            if accelerator.is_main_process:
                writer.add_scalar("Epoch Loss", epoch_loss / (step + 1), global_steps)
                writer.add_scalar("Learning Rate", scheduler.get_lr()[0], global_steps)
                progress_bar.set_postfix({'loss': f'{epoch_loss / (step + 1):.4f}',
                                        'LR': f'{scheduler.get_lr()[0]:.4f}'})
                
                
        if accelerator.is_main_process:
            train_pred = np.concatenate(train_pred)[:, 0]
            train_label = np.concatenate(train_label)
            
            
            corr, pval = pearsonr(train_pred, train_label)
            mae = np.abs(train_pred - train_label).mean()

            writer.add_scalar("train/Corr", corr, global_steps)
            writer.add_scalar("train/MAE", mae, global_steps)
            writer.add_scalar("train/pval", pval, global_steps)
            writer.add_scalar("Learning Rate", scheduler.get_lr()[0], global_steps)
            writer.flush()
            print('[train monitor] -->', 'loss', f'{mae:.4f}',
                    'Corr:', f'{corr:.4f}'
                    'Pval:', f'{pval:.4f}'
                    )
        
        ################### Training Monitor: sampling comparison ####################
        val_pred = []
        val_label = []
        if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
            model.module.eval()
        else:
            model.eval()
        for batch in t3_val_loader:
            image, label = batch
            with torch.no_grad():
                pred = model(image)
            
            epoch_loss += loss.item()
            predictions, labels = accelerator.gather_for_metrics((pred, label))
            val_pred.append(predictions.detach().cpu().numpy())
            val_label.append(labels.detach().cpu().numpy())
            
        if accelerator.is_main_process:
            val_pred = np.concatenate(val_pred)[:, 0]
            val_label = np.concatenate(val_label)
            
            corr, pval = pearsonr(val_pred, val_label)
            mae = np.abs(val_pred - val_label).mean()

            writer.add_scalar("val/Corr", corr, global_steps)
            writer.add_scalar("val/MAE", mae, global_steps)
            writer.add_scalar("val/pval", pval, global_steps)
            writer.flush()
            print('[val monitor] -->', 'loss', f'{mae:.4f}',
                    'Corr:', f'{corr:.4f}'
                    'Pval:', f'{pval:.4f}'
                    )
        if accelerator.is_main_process and epoch % 5 == 0:
            val_path = f'{out_dir}/weight/{epoch}'
            os.makedirs(val_path, exist_ok=True)
            torch.save(model.state_dict(), f'{val_path}/model.pt')
            
    if accelerator.is_main_process:
        val_path = f'{out_dir}/weight/{n_epochs}'
        os.makedirs(val_path, exist_ok=True)
        torch.save(model.state_dict(), f'{val_path}/model.pt')