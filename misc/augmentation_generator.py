import numpy as np
from monai import transforms
import torch

def spatial_augmentation(patch_size, keys:dict):
    assert keys
    return [
        transforms.RandSpatialCropd(keys=keys, roi_size=patch_size),
        transforms.SpatialPadd(keys=keys, spatial_size=patch_size),
        # transforms.RandFlipd(keys=keys, prob=0.2, spatial_axis=0), 
        # transforms.RandFlipd(keys=keys, prob=0.2, spatial_axis=1),
        # transforms.RandFlipd(keys=keys, prob=0.2, spatial_axis=2),           
        # transforms.RandRotated(keys=keys, prob=0.2, 
        #                        range_x=0.2,
        #                        range_y=0.2, 
        #                        range_z=0.2),
        # transforms.Rand3DElasticd(keys=keys, prob=0.2,
        #                 sigma_range=(0, 10),
        #                 magnitude_range=(0, 100)),
        transforms.RandAffined(
                keys=keys,
                prob=0.4,
                mode="trilinear", # if "image" in keys else "nearest",
                rotate_range=(np.pi/12, np.pi/12, np.pi/12),
                scale_range=(0.2, 0.2, 0.2),
                shear_range=(0.2, 0.2, 0.2),
                spatial_size=patch_size,
                padding_mode='zeros',
            ),
    ]
    

def intensity_augmentation(keys:dict):
    assert keys
    return [
        # transforms.RandGaussianNoised(keys=keys, std=0.05),
        # transforms.RandGibbsNoised(keys=keys, alpha=0.6),
        # transforms.RandZoomd(keys=keys, prob=0.2, min_zoom=0.9, max_zoom=1.1), 
        # transforms.RandBiasFieldd(keys=keys, prob=0.2), 
        # transforms.RandAdjustContrastd(keys=keys, prob=0.2, gamma=(0.8, 1.2)), 
        transforms.RandGaussianNoised(keys=keys, prob=0.33),
        transforms.RandBiasFieldd(
            keys=keys, prob=0.33, coeff_range=(0.0, 0.05)
        ),
        transforms.RandGibbsNoised(keys=keys, prob=0.33, alpha=(0.0, 0.33)),
        transforms.RandAdjustContrastd(keys=keys, prob=0.33),
        transforms.RandGaussianSmoothd(
            keys=keys,
            prob=0.33,
            sigma_x=(0.0, 0.1), sigma_y=(0.0, 0.1), sigma_z=(0.0, 0.1),
        ),
        transforms.RandGaussianSharpend(keys=keys, prob=0.33),
        transforms.ScaleIntensityd(keys=keys)
    ]

def multi_modalMAE_augmentations(keys:dict, patch_size):
    assert keys 
    common_transforms = [
        transforms.LoadImaged(keys=keys),
        transforms.EnsureChannelFirstd(keys=keys, channel_dim="no_channel"),
        transforms.EnsureTyped(keys=keys, dtype=torch.float32),
        transforms.Orientationd(keys=keys, axcodes="RAS"), # torch.Size([240, 240, 155])
        transforms.Spacingd(keys=keys, pixdim=(0.7, 0.7, 1.0), mode="trilinear"),
        transforms.ScaleIntensityRangePercentilesd(keys=keys, lower=0.1, upper=99.9, b_min=0, b_max=1, clip=True),
        transforms.CropForegroundd(keys=keys, source_key=keys[0], margin=10),
        transforms.RandSpatialCropd(keys=keys, roi_size=patch_size),
        transforms.SpatialPadd(keys=keys, spatial_size=patch_size),
        transforms.RandAffined(
                keys=keys,
                prob=0.4,
                mode="trilinear", # if "image" in keys else "nearest",
                rotate_range=(np.pi/12, np.pi/12, np.pi/12),
                scale_range=(0.2, 0.2, 0.2),
                shear_range=(0.2, 0.2, 0.2),
                spatial_size=patch_size,
                padding_mode='zeros',
            )
        ] # common here 
    
    for one_key in keys:
        common_transforms += [
        transforms.RandGaussianNoised(keys=one_key, prob=0.33),
            transforms.RandBiasFieldd(
                keys=one_key, prob=0.5, coeff_range=(0.0, 0.05)
            ),
            transforms.RandGibbsNoised(keys=one_key, prob=0.5, alpha=(0.0, 0.33)),
            transforms.RandAdjustContrastd(keys=one_key, prob=0.5),
            transforms.RandGaussianSmoothd(
                keys=one_key,
                prob=0.5,
                sigma_x=(0.0, 0.1), sigma_y=(0.0, 0.1), sigma_z=(0.0, 0.1),
            ),
            transforms.RandGaussianSharpend(keys=one_key, prob=0.5),
            transforms.ScaleIntensityd(keys=one_key),
            transforms.CopyItemsd(keys=one_key, times=2, names=[f'{one_key}_corrupted', f'{one_key}_origin']),
                        transforms.OneOf([transforms.RandCoarseDropoutd(keys=f'{one_key}_corrupted', 
                                                            prob=1., 
                                                            holes=4, 
                                                            spatial_size=(24, 24, 24),
                                                            max_holes=16,
                                                            max_spatial_size=(48, 48, 48)),
                        transforms.RandCoarseDropoutd(keys=f'{one_key}_corrupted', 
                                                            prob=1., 
                                                            holes=16, 
                                                            spatial_size=(8, 8, 8),
                                                            max_holes=64,
                                                            max_spatial_size=(16, 16, 16))]
                                        )
        ]
        
    origin_keys = [f'{one_key}_origin' for one_key in keys]
    corrupted_keys = [f'{one_key}_corrupted' for one_key in keys]
    
    common_transforms += [
        transforms.ConcatItemsd(keys=origin_keys, name='origin'),
        transforms.ConcatItemsd(keys=corrupted_keys, name='corrupted')
    ]
        
    
    
    return common_transforms

def multi_modal_patch_augmentations(keys:dict, patch_size):
    assert keys 
    common_transforms = [
        transforms.LoadImaged(keys=keys+['seg']),
        transforms.EnsureChannelFirstd(keys=keys+['seg'], channel_dim="no_channel"),
        transforms.EnsureTyped(keys=keys, dtype=torch.float32),
        transforms.EnsureTyped(keys=['seg'], dtype=torch.uint8),
        transforms.Orientationd(keys=keys+['seg'], axcodes="RAS"), # torch.Size([240, 240, 155])
        transforms.Spacingd(keys=keys, pixdim=(0.7, 0.7, 1.0), mode="trilinear"),
        transforms.Spacingd(keys='seg', pixdim=(0.7, 0.7, 1.0), mode="trilinear"),
        transforms.ScaleIntensityRangePercentilesd(keys=keys, lower=0.1, upper=99.9, b_min=0, b_max=1, clip=True),
        transforms.CropForegroundd(keys=keys+['seg'], source_key=keys[0], margin=10),
        # transforms.OneOf([
            transforms.RandSpatialCropd(keys=keys+['seg'], roi_size=patch_size),
            # transforms.RandCropByPosNegLabeld(keys=keys+['seg'], label_key='seg', pos=1, spatial_size=patch_size)
        # ]),
        transforms.SpatialPadd(keys=keys+['seg'], spatial_size=patch_size),
        # transforms.AsDiscreted(keys='seg', to_onehot=2),
        # transforms.Identity
        transforms.RandAffined(
                keys=keys+['seg'],
                prob=0.4,
                mode=["trilinear","trilinear","trilinear","trilinear","nearest"], # if "image" in keys else "nearest",
                rotate_range=(np.pi/12, np.pi/12, np.pi/12),
                scale_range=(0.2, 0.2, 0.2),
                shear_range=(0.2, 0.2, 0.2),
                spatial_size=patch_size,
                padding_mode='zeros',
        ),
        transforms.RandBiasFieldd(
            keys=keys, prob=.33, coeff_range=(0.0, 0.05)
        ),
        transforms.RandGibbsNoised(keys=keys, prob=.33, alpha=(0.0, 0.33)),
        transforms.RandAdjustContrastd(keys=keys, prob=.33, gamma=(0.6, 2.0)),
        transforms.RandGaussianSmoothd(
            keys=keys,
            prob=.33,
            sigma_x=(0.0, 0.1), sigma_y=(0.0, 0.1), sigma_z=(0.0, 0.1),
        ),
        transforms.RandGaussianSharpend(keys=keys, prob=.33),
        transforms.ScaleIntensityd(keys=keys, channel_wise=True),
        ] # common here 

    
    for one_key in keys:
        common_transforms += [
            transforms.RandGaussianNoised(keys=one_key, prob=0.33),
            # transforms.RandGaussianNoised(keys=one_key, prob=0.33),
            #     transforms.RandBiasFieldd(
            #         keys=one_key, prob=0.5, coeff_range=(0.0, 0.05)
            #     ),
            #     transforms.RandGibbsNoised(keys=one_key, prob=0.5, alpha=(0.0, 0.33)),
            #     transforms.RandAdjustContrastd(keys=one_key, prob=0.5),
            #     transforms.RandGaussianSmoothd(
            #         keys=one_key,
            #         prob=0.5,
            #         sigma_x=(0.0, 0.1), sigma_y=(0.0, 0.1), sigma_z=(0.0, 0.1),
            #     ),
            #     transforms.RandGaussianSharpend(keys=one_key, prob=0.5),
            #     transforms.ScaleIntensityd(keys=one_key),
            transforms.CopyItemsd(keys=one_key, times=2, names=[f'{one_key}_corrupted', f'{one_key}_origin']),
                        transforms.OneOf([transforms.RandCoarseDropoutd(keys=f'{one_key}_corrupted', 
                                                            prob=1., 
                                                            holes=4, 
                                                            spatial_size=(24, 24, 24),
                                                            max_holes=16,
                                                            max_spatial_size=(48, 48, 48)),
                        transforms.RandCoarseDropoutd(keys=f'{one_key}_corrupted', 
                                                            prob=1., 
                                                            holes=16, 
                                                            spatial_size=(8, 8, 8),
                                                            max_holes=64,
                                                            max_spatial_size=(16, 16, 16))]
                                        )
        ]
    

    origin_keys = [f'{one_key}_origin' for one_key in keys]
    corrupted_keys = [f'{one_key}_corrupted' for one_key in keys]
    
    common_transforms += [
        transforms.ConcatItemsd(keys=origin_keys, name='origin'),
        transforms.ConcatItemsd(keys=corrupted_keys, name='corrupted')
    ]
    
    return common_transforms
    
    
def task1_augmentations(keys:dict, train=True):
    if train:
        return [
            transforms.LoadImaged(keys=keys),
            transforms.EnsureChannelFirstd(keys=keys, channel_dim="no_channel"),
            transforms.EnsureTyped(keys=keys, dtype=torch.float32),
            transforms.Orientationd(keys=keys, axcodes="RAS"), # torch.Size([240, 240, 155])
            transforms.Spacingd(keys=keys, pixdim=(0.7, 0.7, 1.0), mode="trilinear"),
            transforms.ScaleIntensityRangePercentilesd(keys=keys, lower=0.1, upper=99.9, b_min=0, b_max=1, clip=True),
            transforms.CropForegroundd(keys=keys, source_key=keys[0], margin=10),
            # transforms.SpatialPadd(keys=keys, spatial_size=(224, 288, 160)),
            transforms.Resized(keys=keys, spatial_size=(224, 288, 160), mode='trilinear'),
            transforms.ConcatItemsd(keys=keys, name='image')
        ]
    else:
        return [
            transforms.LoadImaged(keys=keys),
            transforms.EnsureChannelFirstd(keys=keys, channel_dim="no_channel"),
            transforms.EnsureTyped(keys=keys, dtype=torch.float32),
            transforms.Orientationd(keys=keys, axcodes="RAS"), # torch.Size([240, 240, 155])
            transforms.Spacingd(keys=keys, pixdim=(0.7, 0.7, 1.0), mode="trilinear"),
            transforms.ScaleIntensityRangePercentilesd(keys=keys, lower=0.1, upper=99.9, b_min=0, b_max=1, clip=True, channel_wise=True),
            transforms.CropForegroundd(keys=keys, source_key=keys[0], margin=10),
            transforms.SpatialPadd(keys=keys, spatial_size=(224, 288, 160)),
            transforms.Resized(keys=keys, spatial_size=(224, 288, 160), mode='trilinear'),
            transforms.ConcatItemsd(keys=keys, name='image')
        ]
        
def task2_augmentations(keys:dict, patch_size=(128,128,128), train=True, seg_resize_mode='trilinear'):
        if train:
            return [
                transforms.LoadImaged(keys=keys+['seg']),
                transforms.EnsureChannelFirstd(keys=keys+['seg'], channel_dim="no_channel"),
                transforms.EnsureTyped(keys=keys+['seg']),
                # transforms.EnsureTyped(keys=['seg'], dtype=torch.long),
                transforms.Orientationd(keys=keys+['seg'], axcodes="RAS"), # torch.Size([240, 240, 155])
                transforms.Spacingd(keys=keys, pixdim=(0.7, 0.7, 1.0), mode="trilinear"),
                transforms.Spacingd(keys='seg', pixdim=(0.7, 0.7, 1.0), mode=seg_resize_mode),
                transforms.ScaleIntensityRangePercentilesd(keys=keys, lower=0.1, upper=99.9, b_min=0, b_max=1, clip=True, channel_wise=True),
                transforms.CropForegroundd(keys=keys+['seg'], source_key='flair', margin=10),
                transforms.SpatialPadd(keys=keys+['seg'], spatial_size=patch_size),
                # transforms.RandSpatialCropd(keys=keys+['seg'], roi_size=patch_size),
                # transforms.RandCropByPosNegLabeld(keys=keys+['seg'], label_key='seg', pos=1, neg=0.2, spatial_size=patch_size),
                transforms.OneOf([
                    transforms.RandSpatialCropd(keys=keys+['seg'], roi_size=patch_size),
                    transforms.RandCropByPosNegLabeld(keys=keys+['seg'], label_key='seg', pos=1, neg=0.2, spatial_size=patch_size)
                ], weights=[0.2, 0.8]),
                transforms.SpatialPadd(keys=keys+['seg'], spatial_size=patch_size),
                transforms.Resized(keys=keys, spatial_size=(224, 288, 160), mode='trilinear'),
                transforms.ConcatItemsd(keys=keys, name='image')
            ]
        else:
            return [
                transforms.LoadImaged(keys=keys+['seg']),
                transforms.EnsureChannelFirstd(keys=keys+['seg'], channel_dim="no_channel"),
                transforms.EnsureTyped(keys=keys+['seg']),
                transforms.Orientationd(keys=keys+['seg'], axcodes="RAS"), # torch.Size([240, 240, 155])
                transforms.Spacingd(keys=keys, pixdim=(0.7, 0.7, 1.0), mode="trilinear"),
                transforms.Spacingd(keys='seg', pixdim=(0.7, 0.7, 1.0), mode=seg_resize_mode),
                transforms.ScaleIntensityRangePercentilesd(keys=keys, lower=0.1, upper=99.9, b_min=0, b_max=1, clip=True),
                transforms.CropForegroundd(keys=keys+['seg'], source_key='flair', margin=10),
                transforms.SpatialPadd(keys=keys+['seg'], spatial_size=(352, 352, 192)),
                transforms.Resized(keys=keys, spatial_size=(352, 352, 192), mode='trilinear'),
                transforms.Resized(keys='seg', spatial_size=(352, 352, 192), mode=seg_resize_mode),
                transforms.ConcatItemsd(keys=keys, name='image')
            ]

def task3_augmentations(keys:dict, train=True):
    if train:
        return [
            transforms.LoadImaged(keys=keys),
            transforms.EnsureChannelFirstd(keys=keys, channel_dim="no_channel"),
            transforms.EnsureTyped(keys=keys, dtype=torch.float32),
            transforms.Orientationd(keys=keys, axcodes="RAS"), # torch.Size([240, 240, 155])
            transforms.Spacingd(keys=keys, pixdim=(0.7, 0.7, 1.0), mode="trilinear"),
            transforms.ScaleIntensityRangePercentilesd(keys=keys, lower=0.1, upper=99.9, b_min=0, b_max=1, clip=True),
            transforms.CropForegroundd(keys=keys, source_key=keys[0], margin=10),
            transforms.SpatialPadd(keys=keys, spatial_size=(256, 320, 192)),
            transforms.Resized(keys=keys, spatial_size=(256, 320, 192), mode='trilinear'),
            transforms.ConcatItemsd(keys=keys, name='image')
        ]
    else:
        return [
            transforms.LoadImaged(keys=keys),
            transforms.EnsureChannelFirstd(keys=keys, channel_dim="no_channel"),
            transforms.EnsureTyped(keys=keys, dtype=torch.float32),
            transforms.Orientationd(keys=keys, axcodes="RAS"), # torch.Size([240, 240, 155])
            transforms.Spacingd(keys=keys, pixdim=(0.7, 0.7, 1.0), mode="trilinear"),
            transforms.ScaleIntensityRangePercentilesd(keys=keys, lower=0.1, upper=99.9, b_min=0, b_max=1, clip=True, channel_wise=True),
            transforms.CropForegroundd(keys=keys, source_key=keys[0], margin=10),
            transforms.SpatialPadd(keys=keys, spatial_size=(256, 320, 192)),
            transforms.Resized(keys=keys, spatial_size=(256, 320, 192), mode='trilinear'),
            transforms.ConcatItemsd(keys=keys, name='image')
        ]
