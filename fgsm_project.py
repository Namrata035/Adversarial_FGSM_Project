# fgsm_project.py
"""
Train a ResNet18 on NIH Chest X-ray sample and run pixel-safe FGSM attacks.

Usage:
  1. Activate your venv from project folder:
       venv\Scripts\activate.bat
  2. Run:
       python fgsm_project.py

Outputs:
  - models/best_model.pth
  - adv_examples/ (images saved)
  - results/fgsm_results.csv
  - results/eps_vs_acc.png
  - printed clean vs adversarial accuracies
"""
import os
import time
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from torchvision import models, transforms, utils
from torch.utils.data import DataLoader, random_split
from dataset import ChestXrayDataset, denormalize  # uses your dataset.py
from PIL import Image
import matplotlib.pyplot as plt

# ----------------- Config -----------------
DATA_CSV = "data/sample_labels.csv"
IMG_DIR = "data/images"
BATCH_SIZE = 16
IMG_SIZE = 224
NUM_EPOCHS = 4          # increase for better accuracy
LR = 1e-4
NUM_WORKERS = 0         # set 4 if your machine supports it
SAVE_DIR = "models"
ADV_DIR = "adv_examples"
RESULTS_DIR = "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# ----------------- Transforms -----------------
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# ----------------- Prepare dataset & loaders -----------------
print("Loading dataset...")
full_ds = ChestXrayDataset(DATA_CSV, IMG_DIR, transform=train_transform, multilabel=False)
num_samples = len(full_ds)
if num_samples < 20:
    raise RuntimeError("Dataset seems small; check CSV and images path.")
# split: 80% train, 10% val, 10% test (by counts)
n_train = int(0.8 * num_samples)
n_val = int(0.1 * num_samples)
n_test = num_samples - n_train - n_val
train_ds, val_ds, test_ds = random_split(full_ds, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(42))

# ensure correct transforms for val/test (no augment)
train_ds.dataset.transform = train_transform
val_ds.dataset.transform = test_transform
test_ds.dataset.transform = test_transform

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

class_names = full_ds.classes
num_classes = len(class_names)
print(f"Num samples: {num_samples} | classes: {num_classes}")
print("Classes sample:", class_names[:10])

# ----------------- Model (ResNet18 fine-tune) -----------------
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=2)

# ----------------- Training & eval functions -----------------
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="Train"):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return running_loss/total, correct/total

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Eval"):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return running_loss/total, correct/total

# ----------------- Train loop -----------------
os.makedirs(SAVE_DIR, exist_ok=True)
best_val_acc = 0.0
best_model_path = os.path.join(SAVE_DIR, "best_model.pth")

for epoch in range(NUM_EPOCHS):
    t0 = time.time()
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
    val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
    scheduler.step(val_loss)
    print(f"Epoch {epoch+1}/{NUM_EPOCHS} - train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f} | val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f} | time: {time.time()-t0:.1f}s")
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), best_model_path)
        print("Saved best model.")

# load best model for testing
model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
model.eval()

# ----------------- Pixel-safe FGSM utilities -----------------
# normalization stats
MEAN = np.array([0.485, 0.456, 0.406])[:, None, None]
STD  = np.array([0.229, 0.224, 0.225])[:, None, None]

def denormalize_batch(tensor_batch):
    """tensor_batch: (B,C,H,W) in normalized space -> returns numpy (B,H,W,C) in [0,1]"""
    arr = tensor_batch.detach().cpu().numpy()
    arr = np.transpose(arr, (0,2,3,1))
    # undo normalization per channel
    for c in range(3):
        arr[..., c] = arr[..., c] * STD[c,0,0] + MEAN[c,0,0]
    arr = np.clip(arr, 0.0, 1.0)
    return arr

def renormalize_batch(np_batch):
    """np_batch: (B,H,W,C) in [0,1] -> returns torch tensor (B,C,H,W) normalized"""
    arr = np_batch.copy()
    for c in range(3):
        arr[..., c] = (arr[..., c] - MEAN[c,0,0]) / STD[c,0,0]
    arr = np.transpose(arr, (0,3,1,2))
    return torch.tensor(arr, dtype=torch.float32)

def fgsm_pixel_safe(model, images, labels, epsilon):
    """
    images: normalized tensor (B,C,H,W) on device
    epsilon: float (pixel-space, 0..1). We operate in pixel [0,1] space.
    returns perturbed_images (same normalized-space tensor on device)
    """
    images = images.clone().detach().to(DEVICE)
    images.requires_grad = True
    outputs = model(images)
    loss = criterion(outputs, labels.to(DEVICE))
    model.zero_grad()
    loss.backward()
    # get gradients wrt inputs (in normalized space)
    grad = images.grad.detach().cpu().numpy()  # shape (B,C,H,W)

    # convert images to pixel space [0,1]
    img_pixels = denormalize_batch(images)

    # compute sign of gradient in pixel space:
    # convert grad from normalized-space to pixel-space: grad_pixel = grad / std_channel
    grad_pixel = np.transpose(grad, (0,2,3,1))  # (B,H,W,C)
    for c in range(3):
        grad_pixel[..., c] = grad_pixel[..., c] / STD[c,0,0]

    sign = np.sign(grad_pixel)
    perturbed_pixels = img_pixels + epsilon * sign
    perturbed_pixels = np.clip(perturbed_pixels, 0.0, 1.0)

    # renormalize back to normalized tensor for model
    perturbed_tensor = renormalize_batch(perturbed_pixels).to(DEVICE)
    return perturbed_tensor

# ----------------- Generate adversarial examples and evaluate -----------------
os.makedirs(ADV_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

def eval_on_adversarial(model, loader, epsilons=[0.0, 0.01, 0.02, 0.05]):
    results = []
    for eps in epsilons:
        model.eval()
        correct_clean = 0
        correct_adv = 0
        total = 0
        saved = 0

        for images, labels in tqdm(loader, desc=f"Adv eval eps={eps}"):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # predictions on clean
            with torch.no_grad():
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                correct_clean += (preds == labels).sum().item()

            if eps == 0.0:
                # skip attack, just accumulate
                total += labels.size(0)
                continue

            # generate adversarial examples (pixel-safe)
            adv_images = fgsm_pixel_safe(model, images, labels, epsilon=eps)

            # classify adv
            with torch.no_grad():
                adv_out = model(adv_images)
                adv_preds = adv_out.argmax(dim=1)
                correct_adv += (adv_preds == labels).sum().item()
                total += labels.size(0)

            # save a few adversarial examples (first batch only, up to 20)
            if saved < 20:
                # get denormalized pixel images to save (numpy)
                adv_np = denormalize_batch(adv_images)
                clean_np = denormalize_batch(images)
                for i in range(min(len(adv_np), 20 - saved)):
                    adv_im = (adv_np[i] * 255).astype(np.uint8)
                    clean_im = (clean_np[i] * 255).astype(np.uint8)
                    pil_adv = Image.fromarray(adv_im)
                    pil_clean = Image.fromarray(clean_im)
                    fname = f"eps{eps}_idx{saved}_lbl{labels[i].item()}_pred{adv_preds[i].item()}.png"
                    pil_adv.save(os.path.join(ADV_DIR, fname))
                    saved += 1

        # if eps==0, set adv accuracy same as clean
        if eps == 0.0:
            acc_clean = correct_clean / total if total > 0 else 0.0
            results.append((eps, acc_clean, acc_clean))
        else:
            acc_clean = correct_clean / total if total > 0 else 0.0
            acc_adv = correct_adv / total if total > 0 else 0.0
            results.append((eps, acc_clean, acc_adv))
        print(f"Epsilon {eps}: Clean Acc {results[-1][1]:.4f} | Adversarial Acc {results[-1][2]:.4f}")
    return results

# Run evaluation on test set using several epsilons
epsilons = [0.0, 0.005, 0.01, 0.02, 0.05]
print("Evaluating on test set with FGSM...")
results = eval_on_adversarial(model, test_loader, epsilons=epsilons)

# print summary
print("\nSummary (eps, clean_acc, adv_acc):")
for r in results:
    print(r)

# ----------------- Save results to CSV and plot -----------------
csv_path = os.path.join(RESULTS_DIR, "fgsm_results.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epsilon", "clean_acc", "adv_acc"])
    for eps, clean_acc, adv_acc in results:
        writer.writerow([eps, clean_acc, adv_acc])
print(f"Saved FGSM results to {csv_path}")

# Plot epsilon vs accuracy
eps_vals = [r[0] for r in results]
clean_vals = [r[1] for r in results]
adv_vals = [r[2] for r in results]

plt.figure(figsize=(6,4))
plt.plot(eps_vals, clean_vals, marker='o', label='Clean accuracy')
plt.plot(eps_vals, adv_vals, marker='o', label='Adversarial accuracy')
plt.xlabel('Epsilon (pixel perturbation)')
plt.ylabel('Accuracy')
plt.title('FGSM: epsilon vs accuracy')
plt.grid(True)
plt.legend()
plot_path = os.path.join(RESULTS_DIR,"eps_vs_acc.png")
plt.savefig(plot_path, bbox_inches='tight', dpi=150)
print(f"Saved plot to {plot_path}")
plt.show()

print(f"Adversarial images saved to: {ADV_DIR}")
print("Done.")
