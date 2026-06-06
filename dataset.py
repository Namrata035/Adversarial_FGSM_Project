"""
dataset.py
----------
Chest X-ray dataset loader and utilities for FGSM/Adversarial project.

Includes:
 - ChestXrayDataset class
 - create_splits function
 - denormalize utility
 - fgsm_pixel_safe attack function
"""

import os
from typing import Optional, List
import pandas as pd
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ------------------------------------------
# 1️⃣ Dataset class
# ------------------------------------------
class ChestXrayDataset(Dataset):
    def __init__(
        self,
        csv_file: str,
        img_dir: str,
        transform: Optional[transforms.Compose] = None,
        multilabel: bool = False,
        selected_labels: Optional[List[str]] = None,
    ):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.multilabel = multilabel

        self.img_col = 'Image Index'
        self.label_col = 'Finding Labels'

        if self.img_col not in self.df.columns or self.label_col not in self.df.columns:
            raise ValueError(f"CSV must contain '{self.img_col}' and '{self.label_col}'")

        # Filter for selected labels (if provided)
        if selected_labels is not None:
            def keep_row(lbl):
                parts = [l.strip() for l in str(lbl).split('|')]
                return any(p in selected_labels for p in parts)
            self.df = self.df[self.df[self.label_col].apply(keep_row)].reset_index(drop=True)

        # Multi-label / single-label mode
        if self.multilabel:
            label_set = set()
            for v in self.df[self.label_col].astype(str):
                for lbl in v.split('|'):
                    lbl = lbl.strip()
                    if lbl:
                        label_set.add(lbl)
            self.classes = sorted(label_set)
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        else:
            single_mask = ~self.df[self.label_col].astype(str).str.contains(r'\|')
            if single_mask.sum() != len(self.df):
                print(f"Warning: {len(self.df) - single_mask.sum()} multi-label rows ignored.")
            self.df = self.df[single_mask].reset_index(drop=True)
            self.classes = sorted(self.df[self.label_col].unique().tolist())
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row[self.img_col])
        image = Image.open(img_path).convert('RGB')
        label_field = str(row[self.label_col])

        if self.multilabel:
            labels = [l.strip() for l in label_field.split('|') if l.strip()]
            target = torch.zeros(len(self.classes), dtype=torch.float32)
            for l in labels:
                if l in self.class_to_idx:
                    target[self.class_to_idx[l]] = 1.0
        else:
            target = self.class_to_idx[label_field]

        if self.transform:
            image = self.transform(image)

        return image, target

# ------------------------------------------
# 2️⃣ Create train/val/test split utility
# ------------------------------------------
def create_splits(csv_path: str, out_dir: str, img_dir: str,
                  test_size: float = 0.15, val_size: float = 0.15, random_state: int = 42):
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(csv_path)
    os.makedirs(out_dir, exist_ok=True)
    strat_col = 'stratify_label'
    df[strat_col] = df['Finding Labels'].astype(str).apply(lambda s: s.split('|')[0].strip())

    trainval, test = train_test_split(df, test_size=test_size, stratify=df[strat_col], random_state=random_state)
    train, val = train_test_split(trainval, test_size=val_size/(1-test_size),
                                  stratify=trainval[strat_col], random_state=random_state)

    train.to_csv(os.path.join(out_dir, 'train.csv'), index=False)
    val.to_csv(os.path.join(out_dir, 'val.csv'), index=False)
    test.to_csv(os.path.join(out_dir, 'test.csv'), index=False)
    print(f"Splits created: train={len(train)}, val={len(val)}, test={len(test)} -> saved to {out_dir}")

# ------------------------------------------
# 3️⃣ Denormalization helper
# ------------------------------------------
def denormalize(tensor_img):
    """
    Works for single image (C,H,W) or batch (B,C,H,W)
    Returns numpy array in [0,1] in shape (H,W,C) or (B,H,W,C)
    """
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    if tensor_img.dim() == 3:
        img = tensor_img.cpu().numpy()
        for c in range(3):
            img[c] = img[c] * std[c] + mean[c]
        img = np.transpose(img, (1,2,0))
        img = np.clip(img, 0,1)
    elif tensor_img.dim() == 4:
        img = tensor_img.detach().cpu().numpy()
        img = np.transpose(img, (0,2,3,1))
        for c in range(3):
            img[..., c] = img[..., c] * std[c] + mean[c]
        img = np.clip(img, 0,1)
    else:
        raise ValueError("tensor_img must be 3D or 4D tensor")
    return img

# ------------------------------------------
# 4️⃣ FGSM pixel-level attack (used in app.py)
# ------------------------------------------
def fgsm_pixel_safe(model, images, labels, epsilon, device):
    """
    Performs FGSM attack in pixel space (safe version).
    """
    images = images.clone().detach().to(device)
    images.requires_grad = True
    labels = labels.to(device)

    outputs = model(images)
    criterion = torch.nn.CrossEntropyLoss()
    loss = criterion(outputs, labels)
    model.zero_grad()
    loss.backward()

    grad = images.grad.detach().cpu().numpy()  # gradient in normalized space

    # convert to pixel space
    MEAN = np.array([0.485, 0.456, 0.406])[:, None, None]
    STD  = np.array([0.229, 0.224, 0.225])[:, None, None]
    img_pixels = images.detach().cpu().numpy()
    img_pixels = np.transpose(img_pixels, (0,2,3,1))
    for c in range(3):
        img_pixels[...,c] = img_pixels[...,c] * STD[c,0,0] + MEAN[c,0,0]

    grad_pixel = np.transpose(grad, (0,2,3,1))
    for c in range(3):
        grad_pixel[...,c] /= STD[c,0,0]

    perturbed_pixels = img_pixels + epsilon * np.sign(grad_pixel)
    perturbed_pixels = np.clip(perturbed_pixels, 0, 1)

    # renormalize
    perturbed_tensor = torch.tensor(np.transpose(perturbed_pixels, (0,3,1,2)), dtype=torch.float32)
    for c in range(3):
        perturbed_tensor[:,c,:,:] = (perturbed_tensor[:,c,:,:] - MEAN[c,0,0])/STD[c,0,0]

    return perturbed_tensor.to(device)

# ------------------------------------------
# 5️⃣ Quick test (optional)
# ------------------------------------------
if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    CSV = "data/sample_labels.csv"
    IMG_DIR = "data/images"

    ds = ChestXrayDataset(CSV, IMG_DIR, transform=transform, multilabel=False)
    loader = DataLoader(ds, batch_size=4, shuffle=True)

    images, labels = next(iter(loader))
    print("Batch shapes:", images.shape, labels.shape)
    import matplotlib.pyplot as plt
    plt.imshow(denormalize(images[0]))
    plt.title("Sample Image from Dataset")
    plt.show()
