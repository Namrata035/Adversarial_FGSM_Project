# view_adv_examples.py
import os
from PIL import Image
import matplotlib.pyplot as plt

ADV_DIR = "adv_examples"
if not os.path.exists(ADV_DIR):
    raise SystemExit(f"No folder {ADV_DIR} found. Run fgsm_project.py first.")

files = sorted([f for f in os.listdir(ADV_DIR) if f.lower().endswith(('.png','.jpg','.jpeg'))])
print(f"Found {len(files)} images in {ADV_DIR}. Showing up to 12.")

show = files[:12]
n = len(show)
cols = 4
rows = (n + cols - 1)//cols
plt.figure(figsize=(cols*3, rows*3))
for i, fname in enumerate(show):
    img = Image.open(os.path.join(ADV_DIR, fname)).convert('RGB')
    plt.subplot(rows, cols, i+1)
    plt.imshow(img)
    plt.title(fname)
    plt.axis('off')
plt.tight_layout()
plt.show()
