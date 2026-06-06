# Adversarial_FGSM_Project
# Pixel-Level FGSM for Chest X-rays Robustness Evaluation

A deep learning project that evaluates the robustness of CNN models against 
adversarial attacks (FGSM & PGD) on chest X-ray images, with an interactive 
Streamlit web interface.

## Overview

This project implements and visualizes adversarial attacks on a ResNet18-based 
chest X-ray classifier using the NIH Chest X-ray Dataset. It demonstrates how 
small, imperceptible pixel-level perturbations can cause the model to 
misclassify medical images with high confidence.

## Features

- FGSM and PGD adversarial attack implementation
- ResNet18 CNN trained on NIH Chest X-ray Dataset
- Clean vs adversarial accuracy and loss comparison
- Confidence drop visualization
- Confusion matrix analysis
- Interactive Streamlit web app for real-time prediction
- Pixel-safe FGSM implementation

## Tech Stack

Python, PyTorch, torchvision, Streamlit, NumPy, Matplotlib, Scikit-learn, PIL

## Dataset

This project uses the **NIH Chest X-ray Dataset**, available on Kaggle:  
[https://www.kaggle.com/datasets/nih-chest-xrays/data](https://www.kaggle.com/datasets/nih-chest-xrays/data)

Download and place images in the `data/images/` folder before running.

## How to Run

```bash
# Clone the repository
git clone https://github.com/Namrata035/Adversarial_FGSM_Project.git
cd Adversarial_FGSM_Project

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Train the model
python train_model_cpu.py

# Run the Streamlit app
streamlit run app.py
```

## Results

| Metric | Clean Data | Adversarial Data |
|--------|-----------|-----------------|
| Accuracy | 85.7% | 57.1% |
| Macro F1 | 0.844 | 0.533 |

Model confidence dropped from **93.4%** on clean images to **5.2%** under 
adversarial attack, demonstrating significant vulnerability to FGSM perturbations.

## Project Structure
