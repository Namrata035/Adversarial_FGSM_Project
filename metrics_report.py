from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

# Assuming you already have predictions and true labels stored somewhere
# Replace these with your actual data
y_true = np.array([1, 0, 1, 1, 0, 0, 1])   # actual labels
y_pred_clean = np.array([1, 0, 1, 1, 0, 1, 1])   # clean predictions
y_pred_adv = np.array([0, 0, 0, 1, 0, 0, 0])     # adversarial predictions

print("=== Clean Data Performance ===")
print(classification_report(y_true, y_pred_clean, digits=3))

print("=== Adversarial Data Performance ===")
print(classification_report(y_true, y_pred_adv, digits=3))
