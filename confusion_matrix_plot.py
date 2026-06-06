import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Example data – replace with your model's test labels & predictions
y_true = [0, 1, 0, 1, 1, 0, 1]         # actual labels
y_pred_clean = [0, 1, 0, 1, 1, 0, 1]   # model predictions on clean images
y_pred_adv   = [1, 0, 0, 1, 0, 0, 1]   # model predictions on adversarial images

# Compute confusion matrices
cm_clean = confusion_matrix(y_true, y_pred_clean)
cm_adv = confusion_matrix(y_true, y_pred_adv)

# Plot side-by-side
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay(cm_clean, display_labels=[0,1]).plot(ax=axes[0], colorbar=False)
axes[0].set_title('Clean Confusion Matrix')

ConfusionMatrixDisplay(cm_adv, display_labels=[0,1]).plot(ax=axes[1], colorbar=False)
axes[1].set_title('Adversarial Confusion Matrix')

plt.suptitle('Model Confusion Matrix: Clean vs Adversarial', fontsize=14)
plt.tight_layout()
plt.show()
