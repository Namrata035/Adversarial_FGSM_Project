# train_model_cpu.py
"""
CPU-friendly training script for NIH Chest X-ray subset (balanced).
Features:
 - Limit to selected labels
 - Cap samples per class (undersample majority)
 - Two-stage transfer learning: train head, then fine-tune backbone
 - Weighted loss using class frequencies
 - Saves best model to models/best_model_cpu.pth
Usage:
    python train_model_cpu.py
"""

import os
import random
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models

# ------------- CONFIG -------------
DATA_CSV = "data/sample_labels.csv"
IMG_DIR = "data/images"

# <- Update these here (already set as you requested) ->
selected_labels = ['No Finding', 'Infiltration', 'Effusion', 'Mass']
max_samples_per_class = 200

IMG_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0   # must be 0 on Windows without main-guard; safe for CPU
HEAD_EPOCHS = 2   # train classifier head only first
FT_EPOCHS = 4     # then fine-tune full model
LR_HEAD = 1e-3
LR_FINE = 1e-4
WEIGHT_DECAY = 1e-4
MODEL_SAVE_PATH = "models/best_model_cpu.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

# ------------- reproducibility -------------
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ------------- Dataset class -------------
class ChestXrayDatasetSimple(Dataset):
    """
    Lightweight dataset loader that reads CSV rows and returns (img_tensor, label_idx)
    """
    def __init__(self, csv_file, img_dir, transform=None, multilabel=False, selected_labels=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.multilabel = multilabel

        self.img_col = 'Image Index'
        self.label_col = 'Finding Labels'

        if self.img_col not in self.df.columns or self.label_col not in self.df.columns:
            raise ValueError("CSV missing required columns")

        # single-label mode: ignore rows with '|'
        if not multilabel:
            self.df = self.df[~self.df[self.label_col].astype(str).str.contains(r'\|')].reset_index(drop=True)

        # optionally filter to selected labels
        if selected_labels is not None:
            self.df = self.df[self.df[self.label_col].isin(selected_labels)].reset_index(drop=True)

        # build classes
        if multilabel:
            label_set = set()
            for v in self.df[self.label_col].astype(str):
                for lbl in v.split('|'):
                    lbl = lbl.strip()
                    if lbl:
                        label_set.add(lbl)
            self.classes = sorted(label_set)
        else:
            self.classes = sorted(self.df[self.label_col].unique().tolist())

        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        # map label strings to indices in df for quick access
        if not multilabel:
            self.df['label_idx'] = self.df[self.label_col].apply(lambda s: self.class_to_idx[s])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row[self.img_col])
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = int(row['label_idx'])
        return img, label

# ------------- Utility: balance / subsample -------------
def create_balanced_subset_indices(df, label_col, max_per_class):
    """
    Return list of indices (rows of df) undersampled to at most max_per_class per class.
    """
    groups = defaultdict(list)
    for i, lbl in enumerate(df[label_col].astype(str)):
        groups[lbl].append(i)
    selected = []
    for lbl, idxs in groups.items():
        if max_per_class is None:
            selected.extend(idxs)
        else:
            random.shuffle(idxs)
            selected.extend(idxs[:max_per_class])
    random.shuffle(selected)
    return selected

# ------------- transforms -------------
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ------------- Prepare dataset, optionally subset & split -------------
print("Preparing dataset...")
full_df = pd.read_csv(DATA_CSV)

# filter to single-label rows
single_mask = ~full_df['Finding Labels'].astype(str).str.contains(r'\|')
full_df = full_df[single_mask].reset_index(drop=True)

# optionally filter to selected_labels
if selected_labels is not None:
    full_df = full_df[full_df['Finding Labels'].isin(selected_labels)].reset_index(drop=True)

# if undersampling requested, create a subset
if max_samples_per_class is not None:
    indices = create_balanced_subset_indices(full_df, 'Finding Labels', max_samples_per_class)
    df_used = full_df.iloc[indices].reset_index(drop=True)
else:
    df_used = full_df

print("Total rows used:", len(df_used))
# save a temporary CSV to feed dataset loader
os.makedirs("data", exist_ok=True)
temp_csv = "data/temp_used.csv"
df_used.to_csv(temp_csv, index=False)

dataset = ChestXrayDatasetSimple(temp_csv, IMG_DIR, transform=train_transform, multilabel=False, selected_labels=selected_labels)
num_classes = len(dataset.classes)
print("Classes used (count):", num_classes, dataset.classes)

# split indices for train/val/test (80/10/10)
n = len(dataset)
n_train = int(0.8*n)
n_val = int(0.1*n)
n_test = n - n_train - n_val
indices = list(range(n))
random.shuffle(indices)
train_idx = indices[:n_train]
val_idx = indices[n_train:n_train+n_val]
test_idx = indices[n_train+n_val:]

train_ds = Subset(dataset, train_idx)
val_ds = Subset(dataset, val_idx)
test_ds = Subset(dataset, test_idx)

# apply proper transforms for val/test
train_ds.dataset.transform = train_transform
val_ds.dataset.transform = val_transform
test_ds.dataset.transform = val_transform

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# ------------- Build model (ResNet18) -------------
print("Building model...")
model = models.resnet18(pretrained=True)
# replace final layer
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, num_classes)
model = model.to(DEVICE)

# ------------- compute class weights for loss -------------
label_counts = Counter(df_used['Finding Labels'].astype(str))
counts_idx = [label_counts.get(c, 0) for c in dataset.classes]
print("Per-class counts (used subset):", list(zip(dataset.classes, counts_idx)))
counts_np = np.array([c if c>0 else 1 for c in counts_idx], dtype=np.float32)
class_weights = torch.tensor(1.0 / counts_np, dtype=torch.float32)
class_weights = (class_weights / class_weights.sum()) * num_classes  # normalize scale
class_weights = class_weights.to(DEVICE)
print("Using class weights:", class_weights.cpu().numpy())

# ------------- optimizer / loss -------------
criterion = nn.CrossEntropyLoss(weight=class_weights)

# Stage 1: train head only
for name, param in model.named_parameters():
    param.requires_grad = False
for param in model.fc.parameters():
    param.requires_grad = True

optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR_HEAD, weight_decay=WEIGHT_DECAY)

# ------------- training helpers -------------
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0; correct = 0; total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device); labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
    return running_loss/total if total else 0.0, correct/total if total else 0.0

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0; correct = 0; total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device); labels = labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)
    return running_loss/total if total else 0.0, correct/total if total else 0.0

# ------------- Stage 1: train head -------------
os.makedirs("models", exist_ok=True)
best_val_acc = 0.0
print("Stage 1: training head for", HEAD_EPOCHS, "epochs")
for epoch in range(HEAD_EPOCHS):
    t0 = time.time()
    tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
    val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
    print(f"[Head] Epoch {epoch+1}/{HEAD_EPOCHS} - train_acc: {tr_acc:.4f}, val_acc: {val_acc:.4f}, time: {time.time()-t0:.1f}s")
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print("Saved head best model")

# ------------- Stage 2: unfreeze & fine-tune -------------
print("Stage 2: unfreeze backbone and fine-tune for", FT_EPOCHS, "epochs")
for param in model.parameters():
    param.requires_grad = True
optimizer = optim.Adam(model.parameters(), lr=LR_FINE, weight_decay=WEIGHT_DECAY)

for epoch in range(FT_EPOCHS):
    t0 = time.time()
    tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
    val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
    print(f"[FineT] Epoch {epoch+1}/{FT_EPOCHS} - train_acc: {tr_acc:.4f}, val_acc: {val_acc:.4f}, time: {time.time()-t0:.1f}s")
    # save best
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print("Saved best model (fine-tune)")

print("Training complete. Best val acc:", best_val_acc)
print("Loading best model for test/eval...")
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)
print("Test accuracy:", test_acc)

# ------------- Save class names mapping -------------
with open("models/classes_used.txt", "w") as f:
    for c in dataset.classes:
        f.write(c + "\n")

print("Model and classes saved. You can now run adversarial evaluation scripts.")
