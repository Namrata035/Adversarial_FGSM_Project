# fgsm_attack.py
"""
In-memory FGSM adversarial evaluation on MNIST.
Does NOT overwrite original images.

Usage:
    python fgsm_attack.py

Config (inside file):
    - EPSILON: magnitude of perturbation (pixel space, 0..1). Start with 0.01
    - MAX_TEST: number of test images to evaluate (default 50)
    - SAVE_ADV: if True, saves adv images to outputs/adv_examples/
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist
from PIL import Image

# reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

MODEL_PATH = "model/mnist_cnn.h5"
EPSILON = 0.01      # perturbation magnitude in pixel-space [0..1]
MAX_TEST = 50
SAVE_ADV = False
ADV_DIR = "outputs/adv_examples"
os.makedirs(ADV_DIR, exist_ok=True)

def load_data():
    (_, _), (x_test, y_test) = mnist.load_data()
    x_test = x_test.astype("float32") / 255.0
    x_test = np.expand_dims(x_test, axis=-1)  # shape (N,28,28,1)
    return x_test, y_test

def fgsm(model, x, y_true, epsilon):
    """
    Compute FGSM adversarial example for a single input x (shape 1,28,28,1),
    with true/predicted label y_true (scalar or length-1 array).
    epsilon is in pixel-space [0..1].
    """
    x_var = tf.convert_to_tensor(x)
    x_var = tf.cast(x_var, tf.float32)
    # Use gradient tape
    with tf.GradientTape() as tape:
        tape.watch(x_var)
        logits = model(x_var, training=False)
        loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, logits)
    grad = tape.gradient(loss, x_var)  # same shape as x_var
    signed_grad = tf.sign(grad)
    adv = x_var + epsilon * signed_grad
    adv = tf.clip_by_value(adv, 0.0, 1.0)
    return adv.numpy()

def perturb_stats(x_orig, x_adv):
    delta = x_adv - x_orig
    mse = np.mean((delta)**2)
    linf = np.max(np.abs(delta))
    per_ch_max = np.max(np.abs(delta), axis=(1,2)) if delta.ndim==4 else np.max(np.abs(delta))
    return {'mse': float(mse), 'linf': float(linf), 'per_ch_max': per_ch_max.tolist() if hasattr(per_ch_max, 'tolist') else float(per_ch_max)}

def save_image(arr, path):
    # arr expected in pixel-space [0..1], shape (28,28,1) or (28,28)
    a = np.squeeze(arr)
    a = (a * 255.0).astype(np.uint8)
    im = Image.fromarray(a)
    im.save(path)

def main():
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model not found at {MODEL_PATH}. Run small_cnn_train.py first.")
    model = load_model(MODEL_PATH)
    x_test, y_test = load_data()
    n = min(MAX_TEST, x_test.shape[0])

    total = 0
    flips = 0
    print(f"Running FGSM with epsilon={EPSILON} on {n} test images...\n")
    for i in range(n):
        x = x_test[i:i+1]   # shape (1,28,28,1)
        y = np.array([y_test[i]])
        # original prediction
        orig_pred = np.argmax(model.predict(x), axis=1)[0]
        # craft adversarial example (untargeted against true/predicted label)
        # commonly use true label, but using predicted label is also possible.
        # we'll use the model's current predicted label as target so attack tries to change away from it.
        target_label = np.array([orig_pred])
        adv = fgsm(model, x, target_label, EPSILON)

        adv_pred = np.argmax(model.predict(adv), axis=1)[0]
        stats = perturb_stats(x, adv)
        flipped = (adv_pred != orig_pred)
        total += 1
        if flipped:
            flips += 1

        print(f"[{i+1}/{n}] idx={i} true={y[0]} orig_pred={orig_pred} adv_pred={adv_pred} flipped={flipped}")
        print(f"    perturb: mse={stats['mse']:.4e}, linf={stats['linf']:.4e}, per_ch_max={stats['per_ch_max']}")

        if SAVE_ADV:
            base = f"idx{i}_true{y[0]}_orig{orig_pred}_adv{adv_pred}"
            save_image(x, os.path.join(ADV_DIR, base + "_orig.png"))
            save_image(adv, os.path.join(ADV_DIR, base + f"_adv_eps{EPSILON:.4f}.png"))

    print(f"\nDone. Tested {total} images. Flipped predictions: {flips}. Flip rate: {flips/total:.3f}")

if __name__ == "__main__":
    main()
