import glob
import numpy as np

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import torch
from monai import transforms

import traceback
import random
import os

class k_modal_MRI_dataset(Dataset):
    def __init__(self, subject_dir_list, transform=None, k=1):
        super().__init__()
        self.subject_dir_list = subject_dir_list
        self.transform = transform
        self.k = k

        # 미리 MRI 파일 경로를 저장해둠
        self.mri_map = {}
        for path in subject_dir_list:
            files = sorted(glob.glob(f'{path}/*.nii.gz'))
            self.mri_map[path] = files

    def __getitem__(self, index):
        path = self.subject_dir_list[index]
        MRI_list = self.mri_map[path][:]  # 복사

        if self.k > 1:
            rng = random.Random(index)  # rank/worker별로 deterministic shuffle
            rng.shuffle(MRI_list)

        MRI_list = MRI_list[:self.k]
        d = {f"{idx}": one for idx, one in enumerate(MRI_list)}

        try: 
            if self.transform:
                d = self.transform(d)
                image = d['image']
        except Exception as e:
            print(f"Error processing {path}: {e}")
            traceback.print_exc()

        return image

    def __len__(self):
        return len(self.subject_dir_list)
    
class MRI_dataset(Dataset):
    def __init__(self, subject_dir_list, transform=None, k=1):
        super().__init__()
        subject_dir_list
        self.transform = transform
        self.k = k
        
        # 미리 MRI 파일 경로를 저장해둠
        self.scan_list = []
        
        for path in subject_dir_list:
            files = sorted(glob.glob(f'{path}/*.nii.gz'))
            self.scan_list += files
            

    def __getitem__(self, index):
        path = self.scan_list[index]
        d = {f"0": path}

        try: 
            if self.transform:
                d = self.transform(d)
        except Exception as e:
            print(f"Error processing {path}: {e}")
            traceback.print_exc()
            
        
        return d['corrupted'], d['origin'], torch.where(d['origin'] != d['corrupted'], 1., 0.0)
        # return d['image'] # , d['origin'], torch.where(d['origin'] != d['corrupted'], 1., 0.0)

    def __len__(self):
        return len(self.scan_list)
    
class multi_modal_MRI_dataset(Dataset):
    def __init__(self, subject_dir_list, transform=None):
        super().__init__()
        self.subject_dir_list = subject_dir_list
        self.transform = transform

    def __getitem__(self, index):
        path = self.subject_dir_list[index]
        d = {'adc':f'{path}/adc.nii.gz',
             'dwi':f'{path}/dwi_b1000.nii.gz',
             'flair':f'{path}/flair.nii.gz',
             'additional':f'{path}/swi.nii.gz' if os.path.exists(f'{path}/swi.nii.gz') else f'{path}/t2s.nii.gz'}

        try: 
            if self.transform:
                d = self.transform(d)
        except Exception as e:
            print(f"Error processing {path}: {e}")
            traceback.print_exc()
            
        corrupted, origin = d['corrupted'], d['origin']
        if random.random() > 0.5:
            corrupted = corrupted.flip(dims=(1,))
            origin = origin.flip(dims=(1,))
        
        return corrupted, origin, torch.where(origin != corrupted, 1., 0.0)
        # return d['corrupted'], d['origin'], torch.where(d['origin'] != d['corrupted'], 1., 0.0)
        # return d['image'] # , d['origin'], torch.where(d['origin'] != d['corrupted'], 1., 0.0)

    def __len__(self):
        return len(self.subject_dir_list)
    
class multi_task_MRI_dataset(Dataset): 
    def __init__(self, subject_dir_list, transform=None):
        super().__init__()
        self.subject_dir_list = subject_dir_list
        self.transform = transform

        # label에 따라 pos/neg 분리
        self.pos_list = []
        self.neg_list = []
        for path in subject_dir_list:
            label_path = path.replace('preprocessed', 'labels')
            with open(f'{label_path}/label.txt', 'r') as f:
                label = int(f.readlines()[0])
            if label == 1:
                self.pos_list.append(path)
            else:
                self.neg_list.append(path)

    def load_image_dict(self, path):
        label_path = path.replace('preprocessed','labels')
        d = {
            'adc': f'{path}/adc.nii.gz',
            'dwi': f'{path}/dwi_b1000.nii.gz',
            'flair': f'{path}/flair.nii.gz',
            'additional': f'{path}/swi.nii.gz' if os.path.exists(f'{path}/swi.nii.gz') else f'{path}/t2s.nii.gz',
            'seg': f'{label_path}/seg.nii.gz' if os.path.exists(f'{label_path}/seg.nii.gz') else f'{label_path}/dummy_seg.nii.gz'
        }
        return d

    def get_label(self, path):
        label_path = path.replace('preprocessed', 'labels')
        with open(f'{label_path}/label.txt', 'r') as f:
            label = int(f.readlines()[0])
        return torch.tensor(label, dtype=torch.long)

    def __getitem__(self, index):
        target_path = self.subject_dir_list[index]
        # target_label = self.get_label(target_path)

        # view1: target 자체 (랜덤 augment)
        view1_dict = self.load_image_dict(target_path)
        if self.transform:
            view1_dict = self.transform(view1_dict)

        # view2: 같은 class에서 다른 샘플을 하나 더 뽑음 (positive)
        # if target_label == 1:
            # candidate_pool = [p for p in self.pos_list if p != target_path]
        # else:
        #     candidate_pool = [n for n in self.neg_list if n != target_path]
        candidate_pool = [p for p in self.pos_list if p != target_path]
        if len(candidate_pool) == 0:  # fallback
            candidate_pool = self.subject_dir_list
        view2_path = random.choice(candidate_pool)
        view2_dict = self.load_image_dict(view2_path)
        if self.transform:
            view2_dict = self.transform(view2_dict)

        # contrastive에 맞게 두 view 반환
        corrupted1, origin1, seg1 = view1_dict['corrupted'], view1_dict['origin'], view1_dict['seg']
        corrupted2, origin2, seg2 = view2_dict['corrupted'], view2_dict['origin'], view2_dict['seg']
        contrastive_label1 = torch.tensor(1, dtype=torch.long) if seg1.sum() > 0 else torch.tensor(0, dtype=torch.long)
        contrastive_label2 = torch.tensor(1, dtype=torch.long) if seg2.sum() > 0 else torch.tensor(0, dtype=torch.long)
        return (corrupted1, origin1, torch.where(origin1 != corrupted1, 1., 0.0), seg1, contrastive_label1), (corrupted2, origin2, torch.where(origin2 != corrupted2, 1., 0.0), seg2, contrastive_label2)

    def __len__(self):
        return len(self.subject_dir_list)

# class multi_task_MRI_dataset(Dataset):
#     def __init__(self, subject_dir_list, transform=None):
#         super().__init__()
#         self.subject_dir_list = subject_dir_list
#         self.transform = transform

#     def __getitem__(self, index):
#         path:str = self.subject_dir_list[index]
#         label_path = path.replace('preprocessed','labels')
#         d = {'adc':f'{path}/adc.nii.gz',
#              'dwi':f'{path}/dwi_b1000.nii.gz',
#              'flair':f'{path}/flair.nii.gz',
#              'additional':f'{path}/swi.nii.gz' if os.path.exists(f'{path}/swi.nii.gz') else f'{path}/t2s.nii.gz',
#              'seg': f'{label_path}/seg.nii.gz' if os.path.exists(f'{label_path}/seg.nii.gz') else f'{label_path}/dummy_seg.nii.gz'}

#         try: 
#             if self.transform:
#                 d = self.transform(d)
#         except Exception as e:
#             print(f"Error processing {path}: {e}")
#             traceback.print_exc()
            
#         image, corrupted, origin = d['corrupted'], d['origin']
#         if random.random() > 0.5:
#             image = image.flip(dims=(1,))
#             corrupted = corrupted.flip(dims=(1,))
#             origin = origin.flip(dims=(1,))
        
#         return corrupted, origin, torch.where(origin != corrupted, 1., 0.0)
#         # return d['corrupted'], d['origin'], torch.where(d['origin'] != d['corrupted'], 1., 0.0)
#         # return d['image'] # , d['origin'], torch.where(d['origin'] != d['corrupted'], 1., 0.0)

#     def __len__(self):
#         return len(self.subject_dir_list)
    

if __name__ == "__main__":
    # from utils.transform_generator import MONAI_transformerd
    
    from monai import transforms
    from misc.augmentation_generator import spatial_augmentation, intensity_augmentation
    from tqdm import tqdm
    subject_dir_list = glob.glob('/root/data/FOMO-MRI/fomo-prep/sub*/ses*')
    print(f'Number of scan cases: {len(subject_dir_list)}')


    mri_sq = [] 
    for scan_case in subject_dir_list:
        MRIs = glob.glob(f'{scan_case}/*.npy')
        mri_sq.append(len(MRIs))
        
    # 4. MRI 개수 기준으로 명단 분리
    scan_case_by_count = list(zip(subject_dir_list, mri_sq))


    # 길이가 2 이상인 경우
    two_or_more_mri_cases = [case for case, count in scan_case_by_count if count >= 2]


    # 길이가 4 이상인 경우
    four_or_more_mri_cases = [case for case, count in scan_case_by_count if count >= 4]

    k1_keys = ['0']
    k1_spatial = spatial_augmentation(patch_size=(128,128,128), keys=k1_keys)
    k1_intensity = intensity_augmentation(keys=k1_keys)
    k1_transforms = transforms.Compose(
                    [
                        # basic loading functions
                        # transforms.EnsureChannelFirstd(keys=k1_keys, channel_dim="no_channel"),
                        transforms.LoadImaged(keys=k1_keys),
                        transforms.Orientationd(keys=k1_keys, axcodes="RAS"), # torch.Size([240, 240, 155])
                        transforms.EnsureChannelFirstd(keys=k1_keys, channel_dim="no_channel"),
                        transforms.EnsureTyped(keys=k1_keys, dtype=torch.float32),
                        # transforms.Orientationd(keys=k1_keys, axcodes="RAS"), # torch.Size([240, 240, 155])
                        # transforms.ScaleIntensityRangePercentilesd(keys=k1_keys, lower=0.1, upper=99.9, b_min=0, b_max=1, clip=True),
                        transforms.CropForegroundd(keys=k1_keys, source_key="0", margin=10)]
                    + k1_spatial 
                    + k1_intensity 
                    + [transforms.CopyItemsd(keys=k1_keys, times=2, names=['corrupted', 'origin']),
                    transforms.OneOf([
                        transforms.RandCoarseDropoutd(keys='corrupted', 
                                                            prob=1., 
                                                            holes=1, 
                                                            spatial_size=(32, 32, 32),
                                                            max_holes=4,
                                                            max_spatial_size=(48, 48, 48)),
                        transforms.RandCoarseDropoutd(keys='corrupted', 
                                                            prob=1., 
                                                            holes=16, 
                                                            spatial_size=(8, 8, 8),
                                                            max_holes=16,
                                                            max_spatial_size=(16, 16, 16))
                    ]
                    ),
                    transforms.SaveImaged(
                        keys=['corrupted'],
                        output_dir='/root/fomo25/misc/augmented_mri',
                        resample=False,
                        output_dtype=None,
                        output_ext='corrupted.nii.gz',
                    ),
                    transforms.SaveImaged(
                        keys=['origin'],
                        output_dir='/root/fomo25/misc/augmented_mri',
                        resample=False,
                        output_dtype=None,
                        output_ext='origin.nii.gz',
                    )]
                    )

    k1_dataset = MRI_dataset(subject_dir_list=subject_dir_list,
                                    transform=k1_transforms,
                                    k=1)
    
    for one in tqdm(k1_dataset):
        corrupted, origin, mask = one
        print(corrupted.shape, origin.shape, mask.shape)
        
        saver = transforms.SaveImage(
                        output_dir='/root/fomo25/misc/augmented_mri',
                        resample=False,
                        output_dtype=None,
                        output_ext='residual.nii.gz',
                    )
        saver(corrupted, filename='corrupted')
        saver(origin, filename='origin') 
        saver(mask, filename='mask') 
        saver(corrupted*mask, filename='masked_corrupted') 
        saver(origin*mask, filename='masked_origin') 
        break
        