import os
import cv2
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from PIL import Image
import albumentations as A


class EthnicDataset(Dataset):
    def __init__(self, root_dir, labels_df, radiomics_csv_path='../data/normalized_radiomic_features_for_film.csv', augment=False, img_size=(256, 256)):

        self.root_dir = root_dir
        self.df = labels_df.reset_index(drop=True)

        # Build population label mapping from unique sources in the dataset
        unique_sources = sorted(self.df['source'].unique())
        self.population_mapping = {source: idx for idx, source in enumerate(unique_sources)}

        self.img_size = img_size

        if radiomics_csv_path:
            self.radiomics_df = pd.read_csv(radiomics_csv_path)
            self.radiomic_features = [col for col in self.radiomics_df.columns
                                  if col not in ['image_name', 'source']]
        else:
            self.radiomics_df = None
            self.radiomic_features = []

        if augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=10, border_mode=cv2.BORDER_REFLECT, p=0.3),
                #A.Affine(rotate=(-15, 15), p=0.5),
                #A.RandomBrightnessContrast(p=0.5),
            ])
        else:
            self.transform = None

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_name = row['image_name']
        mask_name = row['mask_name']

        image_path = os.path.join(self.root_dir, 'images', image_name)
        mask_path = os.path.join(self.root_dir, 'masks', mask_name)

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        image = cv2.resize(image, self.img_size)
        mask = cv2.resize(mask, self.img_size)

        mask = (mask > 127).astype(np.float32) 

        if self.transform:
            augment = self.transform(image=image, mask=mask)
            image = augment['image']
            mask = augment['mask']

        image = self._pre_process_ultrasound(image)

        # Convert to tensors and add channel dimension
        image = torch.from_numpy(image).unsqueeze(0)  # (1, H, W)
        mask = torch.from_numpy(mask).float().unsqueeze(0)  # (1, H, W), normalized to [0, 1]

        # Extract radiomics features
        if self.radiomics_df is not None:
            features = self.radiomics_df.loc[image_name, self.radiomic_features].values
            radiomics_tensor = torch.from_numpy(features.astype(np.float32))
        else:
            radiomics_tensor = torch.tensor([])

        # Population label mapping (dynamically based on sources present in dataset)
        population_label = self.population_mapping[row['source']]

        return image, mask, population_label, radiomics_tensor
    
    def _pre_process_ultrasound(self, image):
        #image = cv2.fastNlMeansDenoising(image, None, h=2, templateWindowSize=3, searchWindowSize=11)
        
        # 2. Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(2, 2))
        image = clahe.apply(image)

        image = image.astype(np.float32)
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)

        return image
    
def split_by_patient(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42, patient_id='patient_id', source_col='source'):
    # Create patient-source mapping (each patient belongs to one source)
    patient_source_df = df[[patient_id, source_col]].drop_duplicates()
    patients = patient_source_df[patient_id].values
    sources = patient_source_df[source_col].values

    # First split: train vs (val + test), stratified by source
    train_patients, temp_patients, train_sources, temp_sources = train_test_split(
        patients, sources,
        test_size=(1 - train_ratio),
        random_state=seed,
        stratify=sources
    )

    # Second split: val vs test, stratified by source
    val_patients, test_patients, val_sources, test_sources = train_test_split(
        temp_patients, temp_sources,
        test_size=(test_ratio / (val_ratio + test_ratio)),
        random_state=seed,
        stratify=temp_sources
    )

    # Create dataframes from patient splits
    train_df = df[df[patient_id].isin(train_patients)].reset_index(drop=True)
    val_df = df[df[patient_id].isin(val_patients)].reset_index(drop=True)
    test_df = df[df[patient_id].isin(test_patients)].reset_index(drop=True)

    # Print distribution statistics
    print(f"Train patients: {len(train_patients)}, Validation patients: {len(val_patients)}, Test patients: {len(test_patients)}")
    print(f"Train images: {len(train_df)}, Validation images: {len(val_df)}, Test images: {len(test_df)}")

    # Print source distribution
    print("\nSource distribution:")
    for split_name, split_df in [('Train', train_df), ('Val', val_df), ('Test', test_df)]:
        source_counts = split_df[source_col].value_counts()
        source_pcts = (source_counts / len(split_df) * 100).round(2)
        print(f"{split_name}: {dict(zip(source_counts.index, [f'{count} ({pct}%)' for count, pct in zip(source_counts.values, source_pcts.values)]))}")

    return train_df, val_df, test_df

def get_ethnic_dataloaders(root_dir, labels_df, radiomics_csv_path=None, augment=True,
                           train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
                           seed=42, batch_size=4, num_workers=4):
    train_df, val_df, test_df = split_by_patient(labels_df, seed=seed, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio)

    train_dataset = EthnicDataset(root_dir=root_dir, labels_df=train_df, radiomics_csv_path=radiomics_csv_path, augment=augment)
    val_dataset = EthnicDataset(root_dir=root_dir, labels_df=val_df, radiomics_csv_path=radiomics_csv_path, augment=False)
    test_dataset = EthnicDataset(root_dir=root_dir, labels_df=test_df, radiomics_csv_path=radiomics_csv_path, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader    