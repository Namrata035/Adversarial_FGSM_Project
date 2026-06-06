import os
from PIL import Image
import matplotlib.pyplot as plt

# Folder containing your images
folder = "adv_examples"

# Define the exact filenames
clean_filename = "eps0.01_idx3_lbl10_pred4.png"
adv_filename = "clean_eps0.01_idx9_lbl10_pred4.png"

# Create full paths
clean_path = os.path.join(folder, clean_filename)
adv_path = os.path.join(folder, adv_filename)

# Check if files exist
if not os.path.exists(clean_path) or not os.path.exists(adv_path):
    raise FileNotFoundError("Clean or adversarial image not found in adv_examples folder.")

# Open the images
clean_img = Image.open(clean_path)
adv_img = Image.open(adv_path)

# Display side by side
plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.imshow(clean_img)
plt.title("Clean Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(adv_img)
plt.title("Adversarial Image")
plt.axis("off")

plt.suptitle(" Clean Image vs Adversarial Comparison", fontsize=14)
plt.tight_layout()
plt.show()

