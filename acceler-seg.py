import os
os.environ['NCCL_P2P_LEVEL'] = 'NVL'
os.environ['NCCL_P2P_DISABLE'] = '1'
os.environ['NCCL_IB_DISABLE'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
import torch
import torch.nn.functional as F
from monai import transforms
from monai.data import DataLoader
from monai.utils import set_determinism
from tqdm import tqdm


from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs


from cosine_annealing_warmup import CosineAnnealingWarmupRestarts
import model.segFomo as segFomo
from task_dataset import task2_MRI_dataset
from misc.augmentation_generator import task2_augmentations
from monai.losses import DiceFocalLoss, DiceLoss
from monai.metrics import compute_average_surface_distance
from monai.inferers import sliding_window_inference
from sklearn.model_selection import KFold
import numpy as np
# from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score,roc_auc_score
# from monai.metrics import surface_distance, 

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
subject_dir_list = glob.glob('/root/FOMO-MRI/fomo-task2/preprocessed/sub*/ses*')
print(f'Number of scan cases: {len(subject_dir_list)}')



t2_keys = ['flair','dwi','additional']
roi_size = (192,192,128)
t2_transforms = transforms.Compose(task2_augmentations(keys=t2_keys, train=True, patch_size=roi_size, 
                                        seg_resize_mode='trilinear'))
t2_val_transforms = transforms.Compose(task2_augmentations(keys=t2_keys, train=False, patch_size=roi_size, 
                                        seg_resize_mode='trilinear'))


kf = KFold(n_splits=5)
for fold, (train_idx, val_idx) in enumerate(kf.split(subject_dir_list)):
    if fold == 5 :
        break
    train_files = [subject_dir_list[i] for i in train_idx]
    val_files = [subject_dir_list[i] for i in val_idx]
    
    
    t2_train_dataset = task2_MRI_dataset(subject_dir_list=train_files,
                                    transform=t2_transforms)
    t2_val_dataset = task2_MRI_dataset(subject_dir_list=val_files,
                                    transform=t2_val_transforms)
    print(len(train_files), len(val_files), len(t2_train_dataset), len(t2_val_dataset))
    saver = transforms.SaveImage(print_log=False)
    
    # sample = t2_train_dataset[0]
    # saver(sample[0], filename='/root/fomo25/monitor/dataform')
    # saver(sample[1], filename='/root/fomo25/monitor/seg')
    # exit()
    t2_train_loader = DataLoader(t2_train_dataset, batch_size=1, shuffle=True, num_workers=8, persistent_workers=False, drop_last=True)
    t2_val_loader = DataLoader(t2_val_dataset, batch_size=1, shuffle=True, num_workers=2, persistent_workers=False, drop_last=False)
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
    model = segFomo.Unet_mixer2(
        dimension=3,  # Only 3D supported for now
        input_nc=1,  # number of input channels
        output_nc=16,  # number of output channels
        num_downs=4,  # number of downsampling layers
        ngf=16,  # channel multiplier
        num_modality=1
        )
    model.load_weight_from_state_dict('/root/fomo25/experiments/stage2-prep3/2025-08-20/weight/15/model.pt')
    # exit()
    # print(model)

    print('training stratagy - DDPM schduler, scale_factor, optimizer, scheduler')


    n_epochs = 200
    init_lr = 1e-4
    scale = 1e-1


    iteration_per_epc = len(t2_train_loader) // accelerator.num_processes
    target_iter = n_epochs * iteration_per_epc # 62 is # number of train dataset // the size of BZ
    warm_up = iteration_per_epc * 10


    optimizer = torch.optim.AdamW(params=model.parameters(), lr=init_lr, weight_decay=0.01)
    # optimizer = torch.optim.AdamW(params=learnable.parameters(), lr=init_lr, weight_decay=0.05)
    scheduler = CosineAnnealingWarmupRestarts(optimizer=optimizer, first_cycle_steps=target_iter//2, max_lr=init_lr, min_lr=init_lr*scale, warmup_steps=warm_up, gamma=0.8)
    global_steps = 0
    # global_steps = 1000 * 62 # run epoch number * iteration per epoch
    print(f"\t training CFG done")


    if accelerator.is_main_process:
        from torch.utils.tensorboard import SummaryWriter
        # out_dir = f'/root/fomo25/experiments/test'
        out_dir = f'/root/fomo25/experiments/task2-inval/late_fusion+trilinear+stage2/CNNmixer-lastTwo-Bneval-flairRes-1e-4/fold{fold}'
        os.makedirs(out_dir, exist_ok=True)
        writer = SummaryWriter(out_dir)
        # with open(f'{out_dir}/cfg.yaml', 'w') as file:
        #     yaml.dump(d, file)

    
    print(type(model))

    model, t2_train_loader, t2_val_loader, optimizer, scheduler = accelerator.prepare(
        model, t2_train_loader, t2_val_loader, optimizer, scheduler
    )

    print(type(model))
    print('Expr TAG:', out_dir)


    # we can load the pre-trained weights if needed
    # compute_average_surface_distance
    # global_steps = 5 * iteration_per_epc # run epoch number * iteration per epoch
    # scheduler.step(global_steps)

    segloss_function = DiceFocalLoss(softmax=True, to_onehot_y=True, include_background=False)
    dice_loss = DiceLoss(softmax=True, to_onehot_y=True, include_background=False)
    if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
        model.module.train()
        model.module.apply(misc.set_bn_eval)
    else:
        model.train()
        model.apply(misc.set_bn_eval)

    for epoch in range(n_epochs):
        epoch_loss = 0
        if accelerator.is_main_process:
            progress_bar = tqdm(enumerate(t2_train_loader), total=len(t2_train_loader), ncols=120)
            progress_bar.set_description(f"{fold}-fold | Epoch {epoch}")
        else:
            progress_bar = enumerate(t2_train_loader)
        
        if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
            model.module.train()
            model.module.apply(misc.set_bn_eval)
        else:
            model.train()
            model.apply(misc.set_bn_eval)
        
        train_dice = []
        train_loss = []
        for step, batch in progress_bar:
            # if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
            #     print('sanity check:', model.module.encoder.model[1].norm.training, model.module.encoder.model[1].norm.weight ) # BN no learning check
            # else:
            #     print('sanity check:', model.encoder.model[1].weight, model.encoder.model[0].weight[0])
            image, seg_mask = batch
            optimizer.zero_grad(set_to_none=True)

            seg_pred = model(image)
            seg_loss = segloss_function(seg_pred, seg_mask)

            accelerator.backward(seg_loss)
            optimizer.step()
            scheduler.step(global_steps)
            global_steps += 1 

            epoch_loss += seg_loss.item()
            prob = F.softmax(seg_pred, dim=1)[:, 1]
            
            if seg_mask.sum() > 0 or torch.where(prob > .5, 1 , 0).sum() > 0:
                dice_value = 1. - dice_loss(seg_pred, seg_mask)
            else:
                dice_value = torch.tensor(-1., device=accelerator.device)
                
            # print(dice_value, seg_loss)
            
            dice_value = dice_value.unsqueeze(0).unsqueeze(0)
            seg_loss = seg_loss.unsqueeze(0).unsqueeze(0)
            seg_losses, dice_values = accelerator.gather_for_metrics((seg_loss, dice_value))
            train_loss.append(seg_loss.detach().cpu().numpy())
            train_dice.append(dice_values.detach().cpu().numpy())
            
            
            if accelerator.is_main_process:
                writer.add_scalar("Epoch Loss", epoch_loss / (step + 1), global_steps)
                if dice_value > 0.:
                    writer.add_scalar("Dice", dice_values.mean().item(), global_steps)
                writer.add_scalar("Learning Rate", scheduler.get_lr()[0], global_steps)
                progress_bar.set_postfix({'loss': f'{epoch_loss / (step + 1):.4f}',
                                            'LR': f'{scheduler.get_lr()[0]:.4f}'})
                
                
        if accelerator.is_main_process:
            train_dice = np.concatenate(train_dice)
            train_dice = train_dice[train_dice != -1]     # -1 제거
            train_loss = np.stack(train_loss)
            
            # AUROC 계산
            writer.add_scalar("train/Dice", train_dice.mean(), global_steps)
            writer.add_scalar("Learning Rate", scheduler.get_lr()[0], global_steps)
            writer.flush()
            print('[train monitor] -->', 'loss', f'{train_loss.mean():.4f}',
                    'Dice:', f'{train_dice.mean():.4f}',
                    )
        
        if epoch % 20 == 0 and epoch != 0:
            ################### Training Monitor: sampling comparison ####################
            val_pred = []
            val_label = []
            val_dice = []
            val_loss = []
            val_input = []
            if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
                model.module.eval()
                # model.module.apply(misc.set_bn_eval)
            else:
                model.eval()
                # model.apply(misc.set_bn_eval)
            for batch in t2_val_loader:
                image, seg_mask = batch

                with torch.no_grad():
                    seg_pred = sliding_window_inference(inputs=image,
                                                        roi_size=roi_size,
                                                        sw_batch_size=1,
                                                        predictor=model,
                                                        mode='gaussian',
                                                        overlap=0.25)
                    seg_loss = segloss_function(seg_pred, seg_mask)
                    dice_value = 1. - dice_loss(seg_pred, seg_mask)
                    dice_value = dice_value.unsqueeze(0).unsqueeze(0)
                    seg_loss = seg_loss.unsqueeze(0).unsqueeze(0)
                    
                    seg_losses, dice_values, seg_masks, seg_preds, images = accelerator.gather_for_metrics((seg_loss, dice_value, seg_mask, seg_pred, image))
                    val_loss.append(seg_loss.detach().cpu())
                    val_dice.append(dice_values.detach().cpu())
                    val_label.append(seg_masks.detach().cpu())
                    val_pred.append(seg_preds.detach().cpu())
                    val_input.append(images.detach().cpu())

            if accelerator.is_main_process:
                val_pred = torch.concatenate(val_pred)
                val_label = torch.concatenate(val_label)
                val_input = torch.concatenate(val_input)
                val_dice = torch.concatenate(val_dice)
                val_loss = torch.stack(val_loss)
                
                val_pred = F.softmax(val_pred, dim=1)
                foreground_pred = val_pred.argmax(dim=1, keepdim=True)
                NSD = compute_average_surface_distance(foreground_pred, val_label, symmetric=False)
                NSD = NSD.mean().item()
                DICE = val_dice.mean().item()
                LOSS = val_loss.mean().item()
                writer.add_scalar("val/DICE", DICE, global_steps)
                writer.add_scalar("val/NSD", NSD, global_steps)
                writer.add_scalar("val/loss", LOSS, global_steps)
                print('[val monitor] -->', 'loss', f'{LOSS:.4f}',
                        'DICE:', f'{DICE:.4f}',
                        'NSD:', f'{NSD:.4f}',
                        )
                
                    
            
        # if accelerator.is_main_process and epoch % 5 == 0:
                val_path = f'{out_dir}/weight/{epoch}'
                os.makedirs(val_path, exist_ok=True)
                torch.save(model.state_dict(), f'{val_path}/model.pt')
                os.makedirs(f'{out_dir}/seg_monitor', exist_ok=True)
                for i in range(val_pred.size(0)):
                    saver(val_pred[i], filename=f'{out_dir}/seg_monitor/epc{epoch}_batchidx{i}_seg_pred')
                    saver(val_label[i], filename=f'{out_dir}/seg_monitor/epc{epoch}_batchidx{i}_seg_mask')
                    saver(val_input[i], filename=f'{out_dir}/seg_monitor/epc{epoch}_batchidx{i}_seg_imgs')
    
    val_pred = []
    val_label = []
    val_dice = []
    val_loss = []
    val_input = []   
    if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
        model.module.eval()
        # model.module.apply(misc.set_bn_eval)
    else:
        model.eval()
        # model.apply(misc.set_bn_eval)
    for batch in t2_val_loader:
        image, seg_mask = batch

        with torch.no_grad():
            seg_pred = sliding_window_inference(inputs=image,
                                                roi_size=roi_size,
                                                sw_batch_size=1,
                                                predictor=model,
                                                mode='gaussian',
                                                overlap=0.25)
            seg_loss = segloss_function(seg_pred, seg_mask)
            dice_value = 1. - dice_loss(seg_pred, seg_mask)
            dice_value = dice_value.unsqueeze(0).unsqueeze(0)
            seg_loss = seg_loss.unsqueeze(0).unsqueeze(0)
            
            seg_losses, dice_values, seg_masks, seg_preds, images = accelerator.gather_for_metrics((seg_loss, dice_value, seg_mask, seg_pred, image))
            val_loss.append(seg_loss.detach().cpu())
            val_dice.append(dice_values.detach().cpu())
            val_label.append(seg_masks.detach().cpu())
            val_pred.append(seg_preds.detach().cpu())
            val_input.append(images.detach().cpu())

    if accelerator.is_main_process:
        val_pred = torch.concatenate(val_pred)
        val_label = torch.concatenate(val_label)
        val_input = torch.concatenate(val_input)
        val_dice = torch.concatenate(val_dice)
        val_loss = torch.stack(val_loss)
        
        val_pred = F.softmax(val_pred, dim=1)
        foreground_pred = val_pred.argmax(dim=1, keepdim=True)
        NSD = compute_average_surface_distance(foreground_pred, val_label, symmetric=False)
        NSD = NSD.mean().item()
        DICE = val_dice.mean().item()
        LOSS = val_loss.mean().item()
        writer.add_scalar("val/DICE", DICE, global_steps)
        writer.add_scalar("val/NSD", NSD, global_steps)
        writer.add_scalar("val/loss", LOSS, global_steps)
        print('[val monitor] -->', 'loss', f'{LOSS:.4f}',
                'DICE:', f'{DICE:.4f}',
                'NSD:', f'{NSD:.4f}',
                )
        
            
    
# if accelerator.is_main_process and epoch % 5 == 0:
        val_path = f'{out_dir}/weight/{epoch}'
        os.makedirs(val_path, exist_ok=True)
        torch.save(model.state_dict(), f'{val_path}/model.pt')
        os.makedirs(f'{out_dir}/seg_monitor', exist_ok=True)
        for i in range(val_pred.size(0)):
            saver(val_pred[i], filename=f'{out_dir}/seg_monitor/epc{epoch}_batchidx{i}_seg_pred')
            saver(val_label[i], filename=f'{out_dir}/seg_monitor/epc{epoch}_batchidx{i}_seg_mask')
            saver(val_input[i], filename=f'{out_dir}/seg_monitor/epc{epoch}_batchidx{i}_seg_imgs')
    
    val_pred = []
    val_label = []
    val_dice = []
    val_loss = []
    val_input = []   
    for batch in t2_train_loader:
        image, seg_mask = batch

        with torch.no_grad():
            seg_pred = sliding_window_inference(inputs=image,
                                                roi_size=roi_size,
                                                sw_batch_size=1,
                                                predictor=model,
                                                mode='gaussian',
                                                overlap=0.25)
            seg_loss = segloss_function(seg_pred, seg_mask)
            dice_value = 1. - dice_loss(seg_pred, seg_mask)
            dice_value = dice_value.unsqueeze(0).unsqueeze(0)
            seg_loss = seg_loss.unsqueeze(0).unsqueeze(0)
            
            seg_losses, dice_values, seg_masks, seg_preds, images = accelerator.gather_for_metrics((seg_loss, dice_value, seg_mask, seg_pred, image))
            val_loss.append(seg_loss.detach().cpu())
            val_dice.append(dice_values.detach().cpu())
            val_label.append(seg_masks.detach().cpu())
            val_pred.append(seg_preds.detach().cpu())
            val_input.append(images.detach().cpu())

    if accelerator.is_main_process:
        val_pred = torch.concatenate(val_pred)
        val_label = torch.concatenate(val_label)
        val_input = torch.concatenate(val_input)
        val_dice = torch.concatenate(val_dice)
        val_loss = torch.stack(val_loss)
        
        val_pred = F.softmax(val_pred, dim=1)
        foreground_pred = val_pred.argmax(dim=1, keepdim=True)
        NSD = compute_average_surface_distance(foreground_pred, val_label, symmetric=False)
        NSD = NSD.mean().item()
        DICE = val_dice.mean().item()
        LOSS = val_loss.mean().item()
        writer.add_scalar("val/DICE", DICE, global_steps)
        writer.add_scalar("val/NSD", NSD, global_steps)
        writer.add_scalar("val/loss", LOSS, global_steps)
        print('[val monitor] -->', 'loss', f'{LOSS:.4f}',
                'DICE:', f'{DICE:.4f}',
                'NSD:', f'{NSD:.4f}',
                )
        
            
    
# if accelerator.is_main_process and epoch % 5 == 0:
        val_path = f'{out_dir}/weight/{epoch}'
        os.makedirs(val_path, exist_ok=True)
        os.makedirs(f'{out_dir}/seg_monitor', exist_ok=True)
        for i in range(val_pred.size(0)):
            saver(val_pred[i], filename=f'{out_dir}/seg_monitor/epc{epoch}_train_batchidx{i}_seg_pred')
            saver(val_label[i], filename=f'{out_dir}/seg_monitor/epc{epoch}_train_batchidx{i}_seg_mask')
            saver(val_input[i], filename=f'{out_dir}/seg_monitor/epc{epoch}_train_batchidx{i}_seg_imgs')
                    
    if accelerator.is_main_process:
        val_path = f'{out_dir}/weight/{n_epochs}'
        os.makedirs(val_path, exist_ok=True)
        torch.save(model.state_dict(), f'{val_path}/model.pt')