"""
evaluate_adversarial.py

Usage:
  1. Put your trained model (state_dict) at models/best_model_cpu.pth (or edit MODEL_PATH).
  2. Ensure data CSV and images paths are correct (DATA_CSV, IMG_DIR).
  3. Place optional external images under data/extra_samples/.
  4. Run: python evaluate_adversarial.py
Outputs:
  - results/fgsm_results.csv
  - results/eps_vs_acc.png
  - adv_examples/ (images saved)
"""
import os, csv, time
import numpy as np
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader

# import dataset utilities (expects dataset.py in same folder)
from dataset import ChestXrayDataset, denormalize, fgsm_pixel_safe  # denormalize & fgsm_pixel_safe available

# ---------------- CONFIG ----------------
DATA_CSV = "data/temp_used.csv"        # change to data/sample_labels.csv if you want full set
IMG_DIR = "data/images"
MODEL_PATH = "models/best_model_cpu.pth"   # ensure this exists (or change to your file)
BATCH_SIZE = 16
IMG_SIZE = 224
NUM_WORKERS = 0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ADV_DIR = "adv_examples"
RESULTS_DIR = "results"

# PGD evaluation params (stronger than FGSM)
EPSILONS = [0.0, 0.01, 0.02, 0.03, 0.05]
PGD_ITERS = 20        # reduce if CPU is slow (try 10-15)
# alpha will default to eps/4 if None
PGD_ALPHA = None

# External images to demo (optional)
EXTERNAL_IMAGES = [
    "data/extra_samples/chest_extra.jpg",
    "data/extra_samples/foot_xray.jpg"
]

# ---------------- transforms & dataset ----------------
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

print("Device:", DEVICE)
os.makedirs(ADV_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print("Loading dataset CSV:", DATA_CSV)
full_ds = ChestXrayDataset(DATA_CSV, IMG_DIR, transform=test_transform, multilabel=False)
num_samples = len(full_ds)
print("Num samples:", num_samples, "Num classes:", len(full_ds.classes))
class_names = full_ds.classes

test_loader = DataLoader(full_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# ---------------- build model & load weights ----------------
print("Building model and loading weights from:", MODEL_PATH)
model = models.resnet18(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model = model.to(DEVICE)
state = torch.load(MODEL_PATH, map_location=DEVICE)
# state may be either state_dict or full model; handle both
if isinstance(state, dict) and 'state_dict' in state:
    model.load_state_dict(state['state_dict'])
else:
    try:
        model.load_state_dict(state)
    except Exception as e:
        # try if state is saved with DataParallel prefix
        new_state = {k.replace('module.', ''): v for k, v in state.items()}
        model.load_state_dict(new_state)
model.eval()

# ---------------- pixel helpers (used by PGD below) ----------------
MEAN = np.array([0.485, 0.456, 0.406])[:, None, None]
STD  = np.array([0.229, 0.224, 0.225])[:, None, None]

def denormalize_batch(tensor_batch):
    arr = tensor_batch.detach().cpu().numpy()
    arr = np.transpose(arr, (0,2,3,1))
    for c in range(3):
        arr[..., c] = arr[..., c] * STD[c,0,0] + MEAN[c,0,0]
    return np.clip(arr, 0.0, 1.0)

def renormalize_batch(np_batch):
    arr = np_batch.copy()
    for c in range(3):
        arr[..., c] = (arr[..., c] - MEAN[c,0,0]) / STD[c,0,0]
    arr = np.transpose(arr, (0,3,1,2))
    return torch.tensor(arr, dtype=torch.float32)

# ---------------- PGD attacker (pixel-space) ----------------
def pgd_attack(model, images, labels, epsilon=0.03, alpha=0.0075, iters=20, device=DEVICE):
    model.eval()
    img_pixels = denormalize_batch(images)   # (B,H,W,C) in [0,1]
    adv_pixels = img_pixels.copy()
    for i in range(iters):
        adv_tensor = renormalize_batch(adv_pixels).to(device)
        adv_tensor.requires_grad = True
        outputs = model(adv_tensor)
        loss = nn.CrossEntropyLoss()(outputs, labels.to(device))
        model.zero_grad()
        loss.backward()
        grad = adv_tensor.grad.detach().cpu().numpy()  # (B,C,H,W)
        grad_pixel = np.transpose(grad, (0,2,3,1))
        for c in range(3):
            grad_pixel[..., c] = grad_pixel[..., c] / STD[c,0,0]
        adv_pixels = adv_pixels + alpha * np.sign(grad_pixel)
        adv_pixels = np.clip(adv_pixels, img_pixels - epsilon, img_pixels + epsilon)
        adv_pixels = np.clip(adv_pixels, 0.0, 1.0)
    adv_tensor_final = renormalize_batch(adv_pixels).to(device)
    return adv_tensor_final

# ---------------- evaluation on test set ----------------
def eval_on_adversarial(model, loader, epsilons=EPSILONS, pgd_alpha=PGD_ALPHA, pgd_iters=PGD_ITERS):
    results = []
    for eps in epsilons:
        correct_clean = 0
        correct_adv = 0
        total = 0
        saved = 0
        for images, labels in tqdm(loader, desc=f"Adv eval eps={eps}"):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            # clean preds
            with torch.no_grad():
                out = model(images)
                preds = out.argmax(dim=1)
                correct_clean += (preds == labels).sum().item()
            if eps == 0.0:
                total += labels.size(0)
                continue
            alpha = pgd_alpha if pgd_alpha is not None else max(1e-3, eps / 4.0)
            adv_images = pgd_attack(model, images, labels, epsilon=eps, alpha=alpha, iters=pgd_iters, device=DEVICE)
            with torch.no_grad():
                adv_out = model(adv_images)
                adv_preds = adv_out.argmax(dim=1)
                correct_adv += (adv_preds == labels).sum().item()
                total += labels.size(0)
            # save a few examples
            if saved < 12:
                adv_np = denormalize_batch(adv_images)
                clean_np = denormalize_batch(images)
                for i in range(min(len(adv_np), 12 - saved)):
                    clean_im = (clean_np[i] * 255).astype(np.uint8)
                    adv_im = (adv_np[i] * 255).astype(np.uint8)
                    Image.fromarray(clean_im).save(os.path.join(ADV_DIR, f"eps{eps}_idx{saved}_clean.png"))
                    Image.fromarray(adv_im).save(os.path.join(ADV_DIR, f"eps{eps}_idx{saved}_adv.png"))
                    saved += 1
        if total == 0:
            acc_clean = 0.0; acc_adv = 0.0
        else:
            if eps == 0.0:
                acc_clean = correct_clean / total if total>0 else 0.0
                acc_adv = acc_clean
            else:
                acc_clean = correct_clean / total if total>0 else 0.0
                acc_adv = correct_adv / total if total>0 else 0.0
        results.append((eps, acc_clean, acc_adv))
        print(f"Epsilon {eps}: Clean Acc {results[-1][1]:.4f} | Adversarial Acc {results[-1][2]:.4f}")
    return results

# Run evaluation
print("Running adversarial evaluation on test set...")
start = time.time()
results = eval_on_adversarial(model, test_loader, epsilons=EPSILONS, pgd_alpha=PGD_ALPHA, pgd_iters=PGD_ITERS)
print("Eval done in {:.1f}s".format(time.time()-start))

# Save results CSV
csv_path = os.path.join(RESULTS_DIR, "fgsm_results.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epsilon", "clean_acc", "adv_acc"])
    for eps, ca, aa in results:
        writer.writerow([eps, ca, aa])
print("Saved CSV:", csv_path)

# Plot results
eps_vals = [r[0] for r in results]
clean_vals = [r[1] for r in results]
adv_vals = [r[2] for r in results]
plt.figure(figsize=(6,4))
plt.plot(eps_vals, clean_vals, marker='o', label='Clean accuracy')
plt.plot(eps_vals, adv_vals, marker='o', label='Adversarial accuracy')
plt.xlabel('Epsilon')
plt.ylabel('Accuracy')
plt.title('Adversarial robustness (PGD)')
plt.grid(True)
plt.legend()
plot_path = os.path.join(RESULTS_DIR, "eps_vs_acc.png")
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
plt.close()
print("Saved plot:", plot_path)

# ---------------- Single-image demo ----------------
def predict_and_attack_single(model, img_path, attack_eps=0.03, alpha=None, iters=20):
    if not os.path.exists(img_path):
        print("Missing:", img_path); return
    model.eval()
    img = Image.open(img_path).convert("RGB")
    x = test_transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(x); probs = torch.softmax(out, dim=1)
        conf, pred = probs.max(1)
    print(f"\nImage: {img_path}")
    print(f"Clean Prediction: {class_names[pred.item()]} ({conf.item()*100:.2f}%)")
    label_for_attack = pred.clone().to(DEVICE)
    if alpha is None:
        alpha = max(1e-3, attack_eps / 4.0)
    adv = pgd_attack(model, x, label_for_attack, epsilon=attack_eps, alpha=alpha, iters=iters, device=DEVICE)
    with torch.no_grad():
        out_adv = model(adv); probs_adv = torch.softmax(out_adv, dim=1)
        
        conf_adv, pred_adv = probs_adv.max(1)
    print(f"Adversarial Prediction: {class_names[pred_adv.item()]} ({conf_adv.item()*100:.2f}%)")
    adv_np = denormalize_batch(adv); clean_np = denormalize_batch(x)
    Image.fromarray((clean_np[0]*255).astype('uint8')).save(os.path.join(ADV_DIR, "external_clean.png"))
    Image.fromarray((adv_np[0]*255).astype('uint8')).save(os.path.join(ADV_DIR, "external_adv.png"))
    print("Saved external images to", ADV_DIR)

for p in EXTERNAL_IMAGES:
    predict_and_attack_single(model, p, attack_eps=0.03, alpha=None, iters=PGD_ITERS)
