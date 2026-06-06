# debug_one_batch.py
import torch, os, numpy as np
from dataset import ChestXrayDataset, denormalize
from fgsm_project import DEVICE, test_loader, model, fgsm_pixel_safe, class_names  # ensure fgsm_project has these names exposed

# If fgsm_project.py doesn't expose these, duplicate the loader + transforms setup here.

eps = 0.02  # try a value that looked odd
loader = test_loader  # uses test_loader created in fgsm_project.py
model.eval()
images, labels = next(iter(loader))
images = images.to(DEVICE); labels = labels.to(DEVICE)

with torch.no_grad():
    out = model(images)
    preds_clean = out.argmax(1).cpu().numpy()

adv_images = fgsm_pixel_safe(model, images, labels, epsilon=eps)
with torch.no_grad():
    out_adv = model(adv_images)
    preds_adv = out_adv.argmax(1).cpu().numpy()

images_np = denormalize(images.cpu())
adv_np = denormalize(adv_images.cpu())

for i in range(min(8, images_np.shape[0])):
    print(f"Idx {i}: Label: {labels[i].item()} ({class_names[labels[i].item()]}) | Clean pred: {preds_clean[i]} ({class_names[preds_clean[i]]}) | Adv pred: {preds_adv[i]} ({class_names[preds_adv[i]]})")
    # Optional: save side-by-side images
    import PIL.Image as Image
    orig = (images_np[i]*255).astype('uint8')
    adv = (adv_np[i]*255).astype('uint8')
    Image.fromarray(orig).save(f"debug_orig_{i}.png")
    Image.fromarray(adv).save(f"debug_adv_{i}.png")
print("Saved debug images debug_orig_*.png and debug_adv_*.png")
