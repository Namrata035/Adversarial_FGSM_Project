import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import torch

# Path setup
csv_path = "data/sample_labels.csv"
image_dir = "data/images/"   # make sure this folder exists
df = pd.read_csv(csv_path)

# Define preprocessing transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),                     # Resize to 224x224
    transforms.RandomHorizontalFlip(p=0.5),            # Random flip
    transforms.RandomRotation(10),                     # Small random rotations
    transforms.ToTensor(),                             # Convert to tensor
    transforms.Normalize(mean=[0.485], std=[0.229])    # Normalize grayscale values
])

# Display preprocessed samples
plt.figure(figsize=(12, 8))

for i in range(6):  # Show 6 preprocessed images
    img_name = df.iloc[i]['Image Index']
    img_path = os.path.join(image_dir, img_name)
    
    if os.path.exists(img_path):
        img = Image.open(img_path).convert('L')  # Convert to grayscale
        img_transformed = transform(img)
        
        # Convert tensor back to image for display
        img_show = img_transformed.squeeze().numpy()
        img_show = (img_show - img_show.min()) / (img_show.max() - img_show.min())  # rescale to [0,1]
        
        plt.subplot(2, 3, i + 1)
        plt.imshow(img_show, cmap='gray')
        plt.title(df.iloc[i]['Finding Labels'])
        plt.axis('off')

plt.suptitle("Preprocessed Chest X-ray Images", fontsize=16)
plt.tight_layout()
plt.show()
