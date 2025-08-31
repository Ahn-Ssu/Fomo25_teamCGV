import os
os.environ['NCCL_P2P_LEVEL'] = 'NVL'
os.environ['NCCL_P2P_DISABLE'] = '1'
os.environ['NCCL_IB_DISABLE'] = '1'
import torch
import torch.nn.functional as F
from monai import transforms
from monai.data import DataLoader
from monai.utils import set_determinism
from tqdm import tqdm


from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs


from cosine_annealing_warmup import CosineAnnealingWarmupRestarts
from model.UNet import UNet_forMAE, Unet_encoder, Unet_decoder
from k_modal_MRI_dataset import MRI_dataset
from misc.augmentation_generator import spatial_augmentation, intensity_augmentation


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
subject_dir_list = glob.glob('/root/FOMO-MRI/fomo-prep3/sub*/ses*')
print(f'Number of scan cases: {len(subject_dir_list)}')


k1_keys = ['0']
k1_spatial = spatial_augmentation(patch_size=(128,128,128), keys=k1_keys)
k1_intensity = intensity_augmentation(keys=k1_keys)
k1_transforms = transforms.Compose(
                [
                    # basic loading functions
                    # transforms.EnsureChannelFirstd(keys=k1_keys, channel_dim="no_channel"),
                    transforms.LoadImaged(keys=k1_keys),
                    # transforms.Orientationd(keys=k1_keys, axcodes="RAS"), # torch.Size([240, 240, 155])
                    transforms.EnsureChannelFirstd(keys=k1_keys, channel_dim="no_channel"),
                    transforms.EnsureTyped(keys=k1_keys, dtype=torch.float32),
                    # transforms.Orientationd(keys=k1_keys, axcodes="RAS"), # torch.Size([240, 240, 155])
                    # transforms.ScaleIntensityRangePercentilesd(keys=k1_keys, lower=0.1, upper=99.9, b_min=0, b_max=1, clip=True),
                    transforms.CropForegroundd(keys=k1_keys, source_key="0", margin=10)]
                + k1_spatial 
                + k1_intensity 
                + [transforms.CopyItemsd(keys=k1_keys, times=2, names=['corrupted', 'origin']),
                   transforms.OneOf([transforms.RandCoarseDropoutd(keys='corrupted', 
                                                        prob=1., 
                                                        holes=1, 
                                                        spatial_size=(32, 32, 32),
                                                        max_holes=8,
                                                        max_spatial_size=(48, 48, 48)),
                       transforms.RandCoarseDropoutd(keys='corrupted', 
                                                        prob=1., 
                                                        holes=16, 
                                                        spatial_size=(8, 8, 8),
                                                        max_holes=64,
                                                        max_spatial_size=(16, 16, 16))]
                       
                   )
                ] 
                )

k1_dataset = MRI_dataset(subject_dir_list=subject_dir_list,
                                transform=k1_transforms,
                                k=1)

k1_train_loader = DataLoader(k1_dataset, batch_size=6, shuffle=True, num_workers=8, persistent_workers=False, drop_last=True)
print('\t datset, BZ, loader done')


print('model construction, load the weights')
model = UNet_forMAE(
    dimension=3,  # Only 3D supported for now
    input_nc=1,  # number of input channels
    output_nc=16,  # number of output channels
    num_downs=4,  # number of downsampling layers
    ngf=16,  # channel multiplier
    )

print('training stratagy - DDPM schduler, scale_factor, optimizer, scheduler')


n_epochs = 50
init_lr = 5e-4
scale = 1e-1


iteration_per_epc = len(k1_train_loader) // accelerator.num_processes
target_iter = n_epochs * iteration_per_epc # 62 is # number of train dataset // the size of BZ
warm_up = iteration_per_epc * 5


optimizer = torch.optim.AdamW(params=model.parameters(), lr=init_lr, weight_decay=0.05)
scheduler = CosineAnnealingWarmupRestarts(optimizer=optimizer, first_cycle_steps=target_iter//2, max_lr=init_lr, min_lr=init_lr*scale, warmup_steps=warm_up, gamma=0.8)
global_steps = 0
# global_steps = 1000 * 62 # run epoch number * iteration per epoch
print(f"\t training CFG done")


if accelerator.is_main_process:
    from torch.utils.tensorboard import SummaryWriter
    out_dir = f'/root/fomo25/experiments/stage2-prep3-evalBN-rework/{date.today()}'
    os.makedirs(out_dir, exist_ok=True)
    writer = SummaryWriter(out_dir)
    # with open(f'{out_dir}/cfg.yaml', 'w') as file:
    #     yaml.dump(d, file)


print(type(model))

model, k1_train_loader, optimizer, scheduler = accelerator.prepare(
    model, k1_train_loader, optimizer, scheduler
)

print(type(model))


# we can load the pre-trained weights if needed
model.load_state_dict(torch.load('/root/fomo25/experiments/100/model.pt')) # satge1 pretrained MAE 


if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
    model.module.train()
    model.module.apply(misc.set_bn_eval)
else:
    model.train()
    model.apply(misc.set_bn_eval)

for epoch in range(n_epochs):
    epoch_loss = 0
    if accelerator.is_main_process:
        progress_bar = tqdm(enumerate(k1_train_loader), total=len(k1_train_loader), ncols=120)
        progress_bar.set_description(f"Epoch {epoch}")
    else:
        progress_bar = enumerate(k1_train_loader)
    
    
    
    for step, batch in progress_bar:
        # if isinstance(model, torch.nn.parallel.distributed.DistributedDataParallel):
            # print('sanity check:', model.module.model[1].training, model.module.model[1].bias, model.module.model[1].running_mean) # BN no learning check
        # else:
            # print('sanity check:', model.model[1].training, model.model[1].bias, model.model[1].running_mean)
        corrupted, origin, mask = batch
        # k1_image, = batch
        optimizer.zero_grad(set_to_none=True)

        recon = model(corrupted)
        mask_loss = F.l1_loss(recon*mask, origin*mask) # L1 loss between the reconstructed and original images, masked by the mask tensor    
        entire_loss = F.l1_loss(recon, origin) # L1 loss between the reconstructed and original images
        loss = mask_loss + entire_loss * 0.001 # 0.001 is a scale factor to balance the two losses

        accelerator.backward(loss)
        optimizer.step()
        scheduler.step(global_steps)
        global_steps += 1 

        epoch_loss += loss.item()

        if accelerator.is_main_process:
            writer.add_scalar("Loss/mask_loss", mask_loss.item(), global_steps)
            writer.add_scalar("Loss/entire_loss", entire_loss.item(), global_steps)
            writer.add_scalar("Epoch Loss", epoch_loss / (step + 1), global_steps)
            writer.add_scalar("Learning Rate", scheduler.get_lr()[0], global_steps)
            progress_bar.set_postfix({'loss': f'{epoch_loss / (step + 1):.4f}',
                                      'LR': f'{scheduler.get_lr()[0]:.4f}'})
    
    ################### Training Monitor: sampling comparison ####################
    if (epoch) % 5 == 0 and accelerator.is_main_process:
        
        val_path = f'{out_dir}/weight/{epoch}'
        os.makedirs(val_path, exist_ok=True)
        torch.save(model.state_dict(), f'{val_path}/model.pt')
        
        grid_recon = tensor_to_grid_2d_k(recon, max_images=4, k=1)
        grid_origin = tensor_to_grid_2d_k(origin, max_images=4, k=1)
        grid_input = tensor_to_grid_2d_k(corrupted, max_images=4, k=1)
        grid_residual = tensor_to_grid_2d_k(torch.abs(recon - origin), max_images=4, k=1)
        writer.add_image("recon", grid_recon, global_steps)
        writer.add_image("origin", grid_origin, global_steps)
        writer.add_image("residual", grid_residual, global_steps)
        writer.add_image("input", grid_input, global_steps)
        
        del recon, origin, mask, grid_recon, grid_origin, grid_input, grid_residual
        torch.cuda.empty_cache()
    ################### Training Monitor: sampling comparison ####################
    
if accelerator.is_main_process:
    val_path = f'{out_dir}/weight/{n_epochs}'
    os.makedirs(val_path, exist_ok=True)
    torch.save(model.state_dict(), f'{val_path}/model.pt')