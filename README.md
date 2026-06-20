# Traffic Light Detection

## Problem
Detect traffic light colors (red, yellow, green) in images for autonomous‑driving safety.

## Dataset
Kaggle traffic‑light dataset (wjybuqi/…) – ~3k annotated images with class imbalance.

## Methodology
1. **Pre‑process** – crop, resize, normalize; apply SMOTE for the minority yellow class.
2. **Model A** – End‑to‑end ResNet‑18 classifier.
3. **Model B** – Extract ResNet‑18 features → train classical ML models (SVM, Random Forest) with/without PCA.
4. **Evaluation** – Precision, Recall, F1‑Score, inference time (IoU ≥ 0.5).

## Results
| Model | F1‑Score | Accuracy | Inference (s) |
|-------|----------|----------|---------------|
| ResNet‑18 (A) | 0.9627 | 96.27 % | 0.13 |
| SVM + SMOTE + PCA (B) | 0.8529 | 98 % | 0.0012 |
| Random Forest + SMOTE (B) | 0.7487 | 96 % | 0.0001 |

![Result Image](file:///C:/Users/kimpe/.gemini/antigravity-cli/brain/ddda8b31-f3ad-49f7-8d70-69cd4ace3d0b/traffic_light_result_1781944687630.jpg)

## Tech Stack
- Python 3.11
- PyTorch, torchvision
- OpenCV
- scikit‑learn, imbalanced‑learn (SMOTE)
- pandas, matplotlib, seaborn
- Git & GitHub Actions (optional CI)

## How to Run
```bash
# Clone the repo
git clone https://github.com/kimpeter7798-beep/Traffic-Light-Detection.git
cd Traffic-Light-Detection

# Create virtual environment
python -m venv venv && venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Pre‑process data
python 01_crop_images.py

# Train (choose method)
python 02_train_models.py   # ResNet‑18 end‑to‑end
# or
python 05_train_svm_rf.py   # Feature extraction + SVM/RF

# Evaluate
python 06_evaluate_models.py
```
