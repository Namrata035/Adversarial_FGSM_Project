import matplotlib.pyplot as plt

# Example confidence values (you can replace with real ones from your model)
classes = ['Clean Prediction', 'Adversarial Prediction']
confidence = [93.4, 5.2]  # confidence percentages

plt.figure(figsize=(6,4))
bars = plt.bar(classes, confidence, color=['skyblue', 'salmon'], edgecolor='black')

# Annotate values on top of bars
for bar in bars:
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
             f"{bar.get_height():.1f}%", ha='center', fontsize=11, fontweight='bold')

plt.ylabel('Confidence (%)', fontsize=12)
plt.title('Model Confidence: Clean vs Adversarial Image', fontsize=14, fontweight='bold')
plt.ylim(0,100)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()
