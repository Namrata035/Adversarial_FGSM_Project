import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import numpy as np
import os

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Adversarial Attack Demo",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .main-header h1 { color: white; font-size: 2.5rem; margin: 0; }
    .main-header p { color: #f0f0f0; margin: 0.5rem 0 0 0; font-size: 1.1rem; }
    .metric-card {
        background: white; padding: 1.5rem; border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        border-left: 4px solid #667eea; margin: 1rem 0;
    }
    .success-box, .warning-box {
        color: white; padding: 1.5rem; border-radius: 10px; margin: 1rem 0;
        font-weight: 500; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .success-box { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .warning-box { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
    .info-box {
        background: #f8f9fa; padding: 1.5rem; border-radius: 8px;
        border-left: 4px solid #667eea; margin: 1rem 0;
    }
    .footer {
        text-align: center; padding: 2rem; color: #666;
        border-top: 1px solid #e0e0e0; margin-top: 3rem;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------
# CONFIG
# -------------------------------
MODEL_PATH = "models/best_model_cpu.pth"
CLASSES_PATH = "models/classes_used.txt"
DEVICE = torch.device("cpu")

# -------------------------------
# LOAD CLASS NAMES
# -------------------------------
if not os.path.exists(CLASSES_PATH):
    st.error("❌ Missing models/classes_used.txt — please ensure it's present.")
    st.stop()

with open(CLASSES_PATH, 'r') as f:
    class_names = [line.strip() for line in f.readlines() if line.strip()]

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.image("https://img.icons8.com/fluency/96/000000/artificial-intelligence.png", width=100)
st.sidebar.title("⚙ Attack Parameters")
st.sidebar.markdown("---")

EPSILON = st.sidebar.slider("🎯 Epsilon (pixel-space)", 0.001, 0.05, 0.02, 0.001)
PGD_ITERS = st.sidebar.slider("🔄 FGSM Iterations", 1, 50, 10, 1)
ALPHA = st.sidebar.slider("⏩ Step size (alpha) as fraction of epsilon", 0.05, 1.0, 0.2, 0.05)
ALPHA = float(ALPHA) * EPSILON

st.sidebar.info("""
*💡 How it works:*
1. FGSM iteratively adds small perturbations to fool the model.
2. Epsilon controls per-pixel change.
3. More iterations = stronger attack.
""")
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Model Info")
st.sidebar.markdown(f"*Architecture:* ResNet-18")
st.sidebar.markdown(f"*Device:* {DEVICE}")
st.sidebar.markdown(f"*Attack Type:* PGD")

# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model_cached():
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model

model = load_model_cached()

# -------------------------------
# TRANSFORMS
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

def denormalize(img_tensor):
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = (img * np.array([0.229, 0.224, 0.225])) + np.array([0.485, 0.456, 0.406])
    return np.clip(img, 0.0, 1.0)

# -------------------------------
# PGD ATTACK
# -------------------------------
def pgd_attack(model, images_norm, labels, epsilon_pixel, alpha_pixel, iters):
    ori_norm = images_norm.clone().detach().to(DEVICE)
    images = ori_norm.clone().detach()

    eps_norm = (epsilon_pixel / STD).to(DEVICE)
    alpha_norm = (alpha_pixel / STD).to(DEVICE)
    normalized_min = ((0.0 - MEAN) / STD).to(DEVICE)
    normalized_max = ((1.0 - MEAN) / STD).to(DEVICE)

    for _ in range(iters):
        images.requires_grad_(True)
        outputs = model(images)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        model.zero_grad()
        loss.backward()
        grad = images.grad.data
        images = images + alpha_norm * torch.sign(grad)
        delta = torch.clamp(images - ori_norm, -eps_norm, eps_norm)
        images = torch.clamp(ori_norm + delta, normalized_min, normalized_max).detach()

    return images.detach()

# -------------------------------
# MAIN UI
# -------------------------------
st.markdown("""
<div class="main-header">
    <h1> Adversarial Attack Demonstration</h1>
    <p>See how subtle perturbations can fool a medical AI model</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("📤 Upload X-ray Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    with st.spinner("⚙ Generating adversarial example..."):
        image = Image.open(uploaded_file).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            conf_clean, pred_clean = torch.max(probs, 1)
            pred_label_clean = class_names[pred_clean.item()]

        labels = pred_clean
        adv_tensor = pgd_attack(model, input_tensor, labels, EPSILON, ALPHA, PGD_ITERS)

        with torch.no_grad():
            outputs_adv = model(adv_tensor)
            probs_adv = torch.softmax(outputs_adv, dim=1)
            conf_adv, pred_adv = torch.max(probs_adv, 1)
            pred_label_adv = class_names[pred_adv.item()]

        clean_img = denormalize(input_tensor[0])
        adv_img = denormalize(adv_tensor[0])
        diff = np.clip((adv_img - clean_img) * 10 + 0.5, 0.0, 1.0)

    # Display
    st.markdown("##Results Comparison")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🩻 Original Image")
        st.image(clean_img, use_container_width=True)
        st.markdown(f"<div class='metric-card'><h4>Prediction</h4><h2>{pred_label_clean}</h2><p>Confidence: {conf_clean.item()*100:.2f}%</p></div>", unsafe_allow_html=True)

    with col2:
        st.markdown("### ⚠ Adversarial Image")
        st.image(adv_img, use_container_width=True)
        st.markdown(f"<div class='metric-card'><h4>Prediction</h4><h2>{pred_label_adv}</h2><p>Confidence: {conf_adv.item()*100:.2f}%</p></div>", unsafe_allow_html=True)

    with col3:
        st.markdown("### 🔍 Perturbation")
        st.image(diff, use_container_width=True)
        st.markdown(f"<div class='metric-card'><p>Amplified ×10 for visibility</p><p>ε = {EPSILON:.3f}</p><p>Iterations: {PGD_ITERS}</p></div>", unsafe_allow_html=True)

    st.markdown("---")
    if pred_label_clean != pred_label_adv:
        st.markdown(f"<div class='success-box'><h2>✅ Attack Successful!</h2><p>Changed from <strong>{pred_label_clean}</strong> → <strong>{pred_label_adv}</strong></p></div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='warning-box'><h2>⚠ Attack Failed</h2><p>Model retained: <strong>{pred_label_clean}</strong></p></div>", unsafe_allow_html=True)

else:
    st.info("👆 Upload an image to begin the attack demonstration.")

st.markdown("""
<div class="footer">
    <h4>🔬 Adversarial Attack Demo</h4>
    <p>Developed by <strong>Janhavi Teli, Riya Tengale and Namrata Biswas</strong></p>
    <p><em>For research and educational purposes only</em></p>
</div>
""", unsafe_allow_html=True)
