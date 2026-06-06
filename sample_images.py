import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# Load dataset CSV (make sure it's in the same folder)
df = pd.read_csv("data/sample_labels.csv")

# Path to your images folder
image_dir = "data/images/"   # <-- Change if your folder name is different

# Get the unique disease labels
unique_labels = df['Finding Labels'].unique()

# Show one image for each label (skip if not found)
plt.figure(figsize=(15, 10))

count = 1
for label in unique_labels[:9]:  # Display first 9 for clarity
    # Get first image for that label
    img_name = df[df['Finding Labels'] == label]['Image Index'].values[0]
    img_path = os.path.join(image_dir, img_name)
    
    if os.path.exists(img_path):
        img = mpimg.imread(img_path)
        plt.subplot(3, 3, count)
        plt.imshow(img, cmap='gray')
        plt.title(label)
        plt.axis('off')
        count += 1

plt.suptitle("Sample Images from Each Label", fontsize=16)
plt.tight_layout()
plt.show()
