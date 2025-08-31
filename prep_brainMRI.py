import os
import glob
import numpy as np
import monai.transforms as transforms
import torch
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

# 경로 설정
pattern = '/root/FOMO-MRI/fomo-60k/sub*/ses*'
scan_cases = glob.glob(pattern)
print(f'Number of scan cases: {len(scan_cases)}')

# transform 정의
train_transforms = transforms.Compose([
    transforms.LoadImaged(keys=["image"]),
    transforms.EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
    transforms.EnsureTyped(keys=["image"]),
    transforms.Spacingd(keys='image', pixdim=(0.7, 0.7, 1.0), mode="trilinear"),
    transforms.Orientationd(keys=["image"], axcodes="RAS"),
    transforms.ScaleIntensityRangePercentilesd(
        keys=['image'], lower=0.1, upper=99.9, b_min=0, b_max=1, clip=True
    ),
])

# 병렬 처리 함수
def process_subject(subject_path):
    try:
        sub, ses = subject_path.split('/')[-2:]
        mri_list_for_one_subject = glob.glob(f'{subject_path}/*.nii.gz')
        output_path = f'/root/data/FOMO-MRI/fomo-prep3/{sub}/{ses}'
        os.makedirs(output_path, exist_ok=True)

        for mri_path in mri_list_for_one_subject:
            filename = os.path.basename(mri_path).split('.')[0]
            d = {'image': mri_path}
            d = train_transforms(d)
            transforms.SaveImaged(
                keys=["image"],
                output_dir=output_path,
                resample=False,
                separate_folder=False,
                print_log=False
            )(d)
        # return f"[OK] {subject_path}"
        return None
    except Exception as e:
        return f"[ERROR] {subject_path}: {e}"

if __name__ == "__main__":
    num_workers = os.cpu_count()  # 사용 가능한 코어 수
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(process_subject, subject_path) for subject_path in scan_cases]
        for f in tqdm(as_completed(futures), total=len(futures)):
            ret = f.result()
            if ret:
                print(ret)
