# Traffic Light Color Recognition

## Problem
Developing an efficient and accurate system for traffic light color recognition to support autonomous driving or traffic monitoring systems.

## Dataset
- **Source:** CCF BDCI 2016 - Traffic Sign dataset (Kaggle).
- **Size:** Approximately 3000 images, categorized by color (Red, Green, Yellow).

## Methodology
- **Approach A (End-to-End):** ResNet-18 model.
- **Approach B (Hybrid):** ResNet feature extraction followed by ML models (SVM, Random Forest).
- **Techniques:** Image cropping, normalization, SMOTE for class imbalance, and PCA for feature reduction.

## Results
- **End-to-End ResNet-18:** Highest accuracy (F1-score: 0.96).
- **Hybrid (SVM):** Best balance of accuracy and inference speed (especially with PCA).
- **Hybrid (Random Forest):** Fastest inference time.

## Tech Stack
- Python
- PyTorch (ResNet)
- scikit-learn (SVM, RF, PCA, SMOTE)
- OpenCV

## How to Run
1. Place images in the `Data set/` directory.
2. Preprocess images: `python "code set/Traffic_Light_Recognition/01_crop_images.py"`
3. Train models: `python "code set/Traffic_Light_Recognition/05a_train_and_save_models.py"`
4. Evaluate: `python "code set/Traffic_Light_Recognition/06_evaluate_models.py"`
