import glob
import numpy as np

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import torch
from monai import transforms

import traceback
import random
import os
import torch.nn.functional as F

class task1_MRI_dataset(Dataset):
    def __init__(self, subject_dir_list, transform=None, k=1):
        super().__init__()
        self.subject_dir_list = subject_dir_list
        self.transform = transform
        self.k = k
        
            

    def __getitem__(self, index):
        path:str = self.subject_dir_list[index]
        d = {'adc':f'{path}/adc.nii.gz',
             'dwi':f'{path}/dwi_b1000.nii.gz',
             'flair':f'{path}/flair.nii.gz',
             'additional':f'{path}/swi.nii.gz' if os.path.exists(f'{path}/swi.nii.gz') else f'{path}/t2s.nii.gz'}
        
        label_path = path.replace('preprocessed', 'labels')
        with open(f'{label_path}/label.txt', 'r') as f:
            lines = f.readlines()
        label = torch.tensor(int(lines[0]), dtype=torch.long)
        
        try: 
            if self.transform:
                d = self.transform(d)
        except Exception as e:
            print(f"Error processing {path}: {e}")
            traceback.print_exc()
        
        image = d['image']
        if random.random() > 0.5:
            image = image.flip(dims=(1,))
        # return d['corrupted'], d['origin'], torch.where(d['origin'] != d['corrupted'], 1., 0.0)
        return image, label # , d['origin'], torch.where(d['origin'] != d['corrupted'], 1., 0.0)

    def __len__(self):
        return len(self.subject_dir_list)
    
    
class task2_MRI_dataset(Dataset):
    def __init__(self, subject_dir_list, transform=None):
        super().__init__()
        self.subject_dir_list = subject_dir_list
        self.transform = transform
        

    def __getitem__(self, index):
        path:str = self.subject_dir_list[index]
        d = {'flair':f'{path}/flair.nii.gz',
                'dwi':f'{path}/dwi_b1000.nii.gz',
             'additional':f'{path}/swi.nii.gz' if os.path.exists(f'{path}/swi.nii.gz') else f'{path}/t2s.nii.gz'}
        
        label_path = path.replace('preprocessed', 'labels')
        d['seg'] = f'{label_path}/seg.nii.gz'
        
        try: 
            if self.transform:
                d = self.transform(d)
        except Exception as e:
            print(f"Error processing {path}: {e}")
            traceback.print_exc()
        
        
        if isinstance(d, list):
            # print(len(d), d)
            d = d[0]
            
            
        image = d['image']
        seg = d['seg']
        if random.random() > 0.5:
            image = image.flip(dims=(1,))
            seg = seg.flip(dims=(1,))
        return image, seg # , d['origin'], torch.where(d['origin'] != d['corrupted'], 1., 0.0)

    def __len__(self):
        return len(self.subject_dir_list)
    
class task1_MRI_supportdataset(Dataset):
    def __init__(self, subject_dir_list, transform=None, k=1):
        super().__init__()
        self.subject_dir_list = subject_dir_list
        self.transform = transform
        self.k = k  # support set 개수, 여기선 1로 고정
        
        # 모든 subjects를 label 기준으로 pos/neg 분리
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
        
        assert len(self.pos_list) > 0 and len(self.neg_list) > 0, "Both classes must have at least one sample"
    
    def load_image_dict(self, path):
        d = {'adc':f'{path}/adc.nii.gz',
             'dwi':f'{path}/dwi_b1000.nii.gz',
             'flair':f'{path}/flair.nii.gz',
             'additional':f'{path}/swi.nii.gz' if os.path.exists(f'{path}/swi.nii.gz') else f'{path}/t2s.nii.gz'}
        return d
    
    def get_label(self, path):
        label_path = path.replace('preprocessed', 'labels')
        with open(f'{label_path}/label.txt', 'r') as f:
            label = int(f.readlines()[0])
        return torch.tensor(label, dtype=torch.long)
    
    def __getitem__(self, index):
        target_path = self.subject_dir_list[index]
        target_image_dict = self.load_image_dict(target_path)
        target_label = self.get_label(target_path)
        
        # support set 구성: target 제외하고 class별로 하나씩 샘플링
        if target_label == 1:
            support_pos = random.choice([p for p in self.pos_list if p != target_path])
            support_neg = random.choice(self.neg_list)
        else:
            support_pos = random.choice(self.pos_list)
            support_neg = random.choice([n for n in self.neg_list if n != target_path])
        
        support_paths = [support_neg, support_pos]
        support_images = []
        support_labels = []
        for sp in support_paths:
            img_dict = self.load_image_dict(sp)
            lbl = self.get_label(sp)
            if self.transform:
                img_dict = self.transform(img_dict)
            support_images.append(img_dict['image'])
            support_labels.append(lbl)
        
        # transform for target image
        if self.transform:
            target_image_dict = self.transform(target_image_dict)
        
        # stack support set
        support_images = torch.stack(support_images, dim=0)  # [2, C, H, W, D]
        support_labels = torch.tensor(support_labels, dtype=torch.long)  # [2]
        support_labels_one_hot = F.one_hot(support_labels, num_classes=2).float()  # [2, num_classes]
        
        return support_images, support_labels_one_hot, target_image_dict['image'], target_label

    def __len__(self):
        return len(self.subject_dir_list)


class task1_MRI_supportdataset_val(Dataset):
    """
    Validation용 support dataset.
    val_subject_list의 target sample에 대해, 
    trained_subject_list 전체를 support set으로 사용.
    """
    def __init__(self, val_subject_list, trained_subject_list, transform=None):
        super().__init__()
        self.val_subject_list = val_subject_list
        self.trained_subject_list = trained_subject_list
        self.transform = transform
        
        # trained_subject_list의 label 미리 로드
        self.support_labels = []
        for path in trained_subject_list:
            label_path = path.replace('preprocessed', 'labels')
            with open(f'{label_path}/label.txt', 'r') as f:
                label = int(f.readlines()[0])
            self.support_labels.append(label)
    
    def load_image_dict(self, path):
        d = {'adc':f'{path}/adc.nii.gz',
             'dwi':f'{path}/dwi_b1000.nii.gz',
             'flair':f'{path}/flair.nii.gz',
             'additional':f'{path}/swi.nii.gz' if os.path.exists(f'{path}/swi.nii.gz') else f'{path}/t2s.nii.gz'}
        return d
    
    def get_label(self, path):
        label_path = path.replace('preprocessed', 'labels')
        with open(f'{label_path}/label.txt', 'r') as f:
            label = int(f.readlines()[0])
        return torch.tensor(label, dtype=torch.long)
    
    def __getitem__(self, index):
        # target sample
        target_path = self.val_subject_list[index]
        target_image_dict = self.load_image_dict(target_path)
        target_label = self.get_label(target_path)
        
        # support set 전체 로드
        support_images = []
        for sp in self.trained_subject_list:
            img_dict = self.load_image_dict(sp)
            if self.transform:
                img_dict = self.transform(img_dict)
            support_images.append(img_dict['image'])
        
        support_images = torch.stack(support_images, dim=0)  # [N_support, C, H, W, D]
        support_labels = torch.tensor(self.support_labels, dtype=torch.long)  # [N_support]
        support_labels_one_hot = F.one_hot(support_labels, num_classes=2).float()
        # transform for target image
        if self.transform:
            target_image_dict = self.transform(target_image_dict)
        
        return support_images, support_labels_one_hot, target_image_dict['image'], target_label
    
    def __len__(self):
        return len(self.val_subject_list)


class task3_MRI_dataset(Dataset):
    def __init__(self, subject_dir_list, transform=None):
        super().__init__()
        self.subject_dir_list = subject_dir_list
        self.transform = transform
            

    def __getitem__(self, index):
        path:str = self.subject_dir_list[index]
        d = {'t1':f'{path}/t1.nii.gz',
             't2':f'{path}/t2.nii.gz'}
        
        label_path = path.replace('preprocessed', 'labels')
        with open(f'{label_path}/label.txt', 'r') as f:
            lines = f.readlines()
        label = torch.tensor(int(lines[0]), dtype=torch.long)
        
        try: 
            if self.transform:
                d = self.transform(d)
        except Exception as e:
            print(f"Error processing {path}: {e}")
            traceback.print_exc()
        
        image = d['image']
        if random.random() > 0.5:
            image = image.flip(dims=(1,))
        # return d['corrupted'], d['origin'], torch.where(d['origin'] != d['corrupted'], 1., 0.0)
        return image, label # , d['origin'], torch.where(d['origin'] != d['corrupted'], 1., 0.0)

    def __len__(self):
        return len(self.subject_dir_list)
    
    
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
        