import pandas as pd
import matplotlib.pyplot as plt

# Load dataset (make sure Data_Entry_2017.csv is in the same folder)
df = pd.read_csv("data/sample_labels.csv")

# Split multiple labels (some images have multiple diseases)
all_labels = []
for labels in df['Finding Labels']:
    all_labels.extend(labels.split('|'))

# Count frequency of each label
label_counts = pd.Series(all_labels).value_counts()

# Plot the distribution
plt.figure(figsize=(10, 6))
label_counts.plot(kind='bar', color='skyblue', edgecolor='black')

plt.title('Distribution of Number of Images for Each Label', fontsize=14)
plt.xlabel('Disease Label', fontsize=12)
plt.ylabel('Number of Images', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

# Save and display
plt.savefig("label_distribution.png")
plt.show()
