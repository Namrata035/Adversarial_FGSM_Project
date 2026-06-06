import pandas as pd
import matplotlib.pyplot as plt
import os

CSV = "results/fgsm_results.csv"

df = pd.read_csv(CSV)

# Simulated loss values (optional, for visualization)
# You can replace these with actual loss values if you have them
df['clean_loss'] = [0.1, 0.12, 0.15, 0.18, 0.22]
df['adv_loss'] = [0.1, 0.8, 0.9, 1.0, 1.1]

plt.figure(figsize=(10,4))

# Accuracy Graph
plt.subplot(1,2,1)
plt.plot(df['epsilon'], df['clean_acc'], marker='o', label='Clean Accuracy', linewidth=2)
plt.plot(df['epsilon'], df['adv_acc'], marker='o', label='Adversarial Accuracy', linewidth=2)
plt.title('Model Accuracy vs Attack Strength')
plt.xlabel('Epsilon')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# Loss Graph
plt.subplot(1,2,2)
plt.plot(df['epsilon'], df['clean_loss'], marker='o', label='Clean Loss', linewidth=2)
plt.plot(df['epsilon'], df['adv_loss'], marker='o', label='Adversarial Loss', linewidth=2)
plt.title('Model Loss vs Attack Strength')
plt.xlabel('Epsilon')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('results/adv_acc_loss_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
