# Traffic Light Color Recognition: Optimizing for Real-Time Autonomous Vision Systems

## 📌 Project Overview
Accurate and real-time traffic light color recognition is a fundamental requirement for safe autonomous driving and intelligent traffic monitoring systems. This project develops and compares multiple computer vision approaches to achieve a balance between high recognition accuracy and low-latency inference, suitable for deployment on edge computing devices in vehicles.

## 🛠 Methodology

To find the optimal trade-off between computational efficiency and detection precision, I implemented and compared two distinct architectural approaches:

### 1. Approach A: End-to-End Deep Learning
- **Architecture:** ResNet-18 (Pre-trained)
- **Description:** A pure deep learning approach where the entire pipeline from raw image input to color classification is handled by a single neural network.
- **Strength:** Captures complex, non-linear hierarchical features automatically, yielding the highest classification accuracy.

### 2. Approach B: Hybrid Feature-Based Learning
- **Architecture:** ResNet Feature Extraction + Machine Learning Classifiers (SVM, Random Forest)
- **Description:** Uses a pre-trained ResNet as a fixed feature extractor to obtain high-dimensional embeddings, which are then fed into classical ML models.
- **Techniques:** 
    - **PCA (Principal Component Analysis):** Used to reduce feature dimensionality, significantly accelerating inference without substantial loss in accuracy.
    - **SMOTE:** Addressed class imbalance within the dataset to ensure robust performance across all colors.
- **Strength:** Highly efficient and customizable, providing much lower latency than the end-to-end approach.

## 📈 Experimental Results

The models were evaluated based on classification performance and inference speed (latency).

| Model | F1-Score | Accuracy | Inference Time (per image) | Deployment Suitability |
| :--- | :---: | :---: | :---: | :--- |
| **ResNet-18 (End-to-End)** | **0.9627** | **96.27%** | ~126ms | High-performance computing |
| **Hybrid (SVM + PCA)** | 0.8529 | 98.00% | **~1.2ms** | **Edge Devices (Optimal)** |
| **Hybrid (RF + Full)** | 0.7487 | 96.00% | ~0.09ms | Ultra-low power sensors |

### 💡 Engineering Insight: The Latency-Accuracy Trade-off
In autonomous driving, a detection delayed is a detection missed. 
- While the **End-to-End ResNet-18** offers superior F1-scores, its inference time (~126ms) might be too slow for high-speed driving scenarios requiring millisecond-level reactions.
- The **Hybrid (SVM + PCA)** approach provides a "sweet spot": it maintains high accuracy while achieving an incredible **100x speedup** in inference time. This makes it the most viable candidate for real-time deployment on vehicle-mounted edge hardware.

## 🖼 Visual Analysis (Planned)
- **Detection Pipeline:** Visualizing the transformation from `Raw Image` $ightarrow$ `Cropped/Normalized Image` $ightarrow$ `Predicted Color`.
- **Feature Space Visualization:** A 2D PCA scatter plot showing the clear separation of Red, Green, and Yellow clusters.
- **Inference Speed Comparison:** A bar chart comparing the latency of different models.

## 💻 Tech Stack
- **Language:** Python
- **Deep Learning:** PyTorch (ResNet)
- **Machine Learning:** scikit-learn (SVM, Random Forest, PCA, SMOTE)
- **Computer Vision:** OpenCV
- **Data Processing:** NumPy, Pandas
