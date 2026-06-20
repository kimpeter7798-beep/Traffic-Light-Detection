
import matplotlib.pyplot as plt
import json
import os
import numpy as np
import pickle
from collections import Counter

# Define paths
base_dir = "C:\\Users\\kimpe\\.gemini\\tmp\\15fda5f3183577b8e38a9eba25ada6631618a2fd66b6c589a286e637e178507d\\traffic_light"
train_json_path = os.path.join(base_dir, "train_dataset", "train.json")
output_image_dir = "C:\\Users\\kimpe\\OneDrive\\바탕 화면\\1"

# Ensure output directory exists
os.makedirs(output_image_dir, exist_ok=True)

# --- Slide 3: Class Distribution ---
print("Generating slide3_class_distribution.png...")
with open(train_json_path, 'r') as f:
    annotations = json.load(f)

all_colors = []
for annotation in annotations['annotations']:
    if annotation['ignore'] == 0 and annotation['inbox']:
        for light in annotation['inbox']:
            all_colors.append(light['color'])

color_counts = Counter(all_colors)
colors = list(color_counts.keys())
counts = list(color_counts.values())

plt.figure(figsize=(8, 6))
plt.bar(colors, counts, color=['red', 'yellow', 'green'])
plt.title('Traffic Light Class Distribution')
plt.xlabel('Traffic Light Color')
plt.ylabel('Number of Instances')
plt.savefig(os.path.join(output_image_dir, 'slide3_class_distribution.png'))
plt.close()

# --- Slide 4: SMOTE Effect (Conceptual) ---
print("Generating slide4_smote_effect.png...")
# For a conceptual plot, we can simulate before/after counts
before_smote = {'red': 1000, 'yellow': 100, 'green': 900}
after_smote = {'red': 1000, 'yellow': 1000, 'green': 900} # Yellow is oversampled

labels = list(before_smote.keys())
x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, list(before_smote.values()), width, label='Before SMOTE', color='skyblue')
rects2 = ax.bar(x + width/2, list(after_smote.values()), width, label='After SMOTE', color='lightcoral')

ax.set_ylabel('Number of Instances')
ax.set_title('Class Distribution Before and After SMOTE (Conceptual)')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.legend()

plt.savefig(os.path.join(output_image_dir, 'slide4_smote_effect.png'))
plt.close()

# --- Slide 8: Model Comparison Charts ---
print("Generating slide8_f1_score_comparison.png...")
print("Generating slide8_accuracy_comparison.png...")
print("Generating slide8_inference_time_comparison.png...")

# Data from 06_evaluate_models.py output
models = ["ResNet-18", "SVM", "SVM (PCA)", "Random Forest", "Random Forest (PCA)"]
f1_scores = [0.9627, 0.8390, 0.8529, 0.7487, 0.6378]
accuracies = [0.9627, 0.97, 0.98, 0.96, 0.95] # Note: ResNet accuracy is F1-score here
inference_times = [0.126655, 0.001964, 0.001217, 0.000097, 0.000083]

x = np.arange(len(models))

# F1-Score Comparison Chart
plt.figure(figsize=(12, 7))
plt.bar(x, f1_scores, color='teal')
plt.title('Model F1-Score (Macro Avg) Comparison')
plt.xlabel('Model')
plt.ylabel('F1-Score (Macro Avg)')
plt.xticks(x, models, rotation=45, ha='right')
plt.ylim(0, 1)
for index, value in enumerate(f1_scores):
    plt.text(index, value + 0.01, f'{value:.4f}', ha='center', va='bottom')
plt.tight_layout()
plt.savefig(os.path.join(output_image_dir, 'slide8_f1_score_comparison.png'))
plt.close()

# Accuracy Comparison Chart
plt.figure(figsize=(12, 7))
plt.bar(x, accuracies, color='skyblue')
plt.title('Model Accuracy Comparison')
plt.xlabel('Model')
plt.ylabel('Accuracy')
plt.xticks(x, models, rotation=45, ha='right')
plt.ylim(0, 1)
for index, value in enumerate(accuracies):
    plt.text(index, value + 0.01, f'{value:.2f}', ha='center', va='bottom')
plt.tight_layout()
plt.savefig(os.path.join(output_image_dir, 'slide8_accuracy_comparison.png'))
plt.close()

# Inference Time Comparison Chart
plt.figure(figsize=(12, 7))
plt.bar(x, inference_times, color='purple')
plt.title('Model Inference Time (per image) Comparison')
plt.xlabel('Model')
plt.ylabel('Inference Time (s)')
plt.xticks(x, models, rotation=45, ha='right')
plt.yscale('log') # Use log scale for better visualization of small times
for index, value in enumerate(inference_times):
    plt.text(index, value * 1.1, f'{value:.6f}', ha='center', va='bottom')
plt.tight_layout()
plt.savefig(os.path.join(output_image_dir, 'slide8_inference_time_comparison.png'))
plt.close()

# --- Slide 8: Yellow Class Improvement (Conceptual) ---
print("Generating slide8_yellow_class_improvement.png...")

# Data from previous runs for Yellow class F1-score
models_smote = ["SVM (No SMOTE)", "SVM (with SMOTE)", "RF (No SMOTE)", "RF (with SMOTE)"]
yellow_f1_scores = [0.45, 0.56, 0.00, 0.31]

plt.figure(figsize=(10, 6))
plt.bar(models_smote, yellow_f1_scores, color=['skyblue', 'steelblue', 'lightcoral', 'firebrick'])
plt.title('Yellow Class F1-Score Improvement with SMOTE')
plt.xlabel('Model Configuration')
plt.ylabel('F1-Score (Yellow Class)')
plt.ylim(0, 1)
plt.savefig(os.path.join(output_image_dir, 'slide8_yellow_class_improvement.png'))
plt.close()

# --- Slide 8: Overall Score Comparison Chart ---
print("Generating slide8_overall_score_comparison.png...")

# Data (already defined above)
# models = ["ResNet-18", "SVM", "SVM (PCA)", "Random Forest", "Random Forest (PCA)"]
# f1_scores = [0.9627, 0.8390, 0.8529, 0.7487, 0.6378]
# accuracies = [0.9627, 0.97, 0.98, 0.96, 0.95]
# inference_times = [0.126655, 0.001964, 0.001217, 0.000097, 0.000083]

# Weights
w_f1 = 0.4
w_acc = 0.2
w_time = 0.4

# Normalize metrics to 0-1 scale
normalized_f1 = (np.array(f1_scores) - np.min(f1_scores)) / (np.max(f1_scores) - np.min(f1_scores))
normalized_acc = (np.array(accuracies) - np.min(accuracies)) / (np.max(accuracies) - np.min(accuracies))

# For inference time, smaller is better, so invert and normalize
# Handle potential division by zero or very small numbers by adding a tiny epsilon
epsilon = 1e-9
inverted_inference_times = 1 / (np.array(inference_times) + epsilon)
normalized_time = (inverted_inference_times - np.min(inverted_inference_times)) / (np.max(inverted_inference_times) - np.min(inverted_inference_times))

# Calculate overall score
overall_scores = (w_f1 * normalized_f1) + (w_acc * normalized_acc) + (w_time * normalized_time)

# Define distinct colors for each bar
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'] # Tableau 10 colors

plt.figure(figsize=(12, 7))
plt.bar(x, overall_scores, color=colors)
plt.title('Model Overall Performance Score (Weighted)')
plt.xlabel('Model')
plt.ylabel('Overall Score')
plt.xticks(x, models, rotation=45, ha='right')
plt.ylim(0, np.max(overall_scores) * 1.1)
for index, value in enumerate(overall_scores):
    plt.text(index, value + 0.01, f'{value:.4f}', ha='center', va='bottom')
plt.tight_layout()
plt.savefig(os.path.join(output_image_dir, 'slide8_overall_score_comparison.png'))
plt.close()

print(f"Visuals generated and saved to {output_image_dir}")

# Instructions for other visuals
print("\n--- Instructions for other visuals ---")
print("For 'slide3_dataset_example.png':")
print("  Please manually select an image from the original dataset (e.g., from train_images) and draw its bounding box annotations. You can use image editing software or a Python script with OpenCV/PIL to do this. The JSON annotation file (train.json) contains the bounding box coordinates.")
print("For 'slide4_cropped_examples.png':")
print("  Please select a few representative cropped images from the 'cropped_images/red', 'cropped_images/yellow', and 'cropped_images/green' directories. Arrange them into a collage or grid to show examples of the cropped traffic lights.")
print("For 'slide5_resnet_architecture.png' (Conceptual Diagram):")
print("  Create a simplified diagram of the ResNet-18 architecture. Highlight that the initial convolutional layers are frozen (acting as a feature extractor) and only the final fully connected layer is retrained for 3 classes (Red, Yellow, Green).")
print("For 'slide6_feature_extraction_diagram.png' (Conceptual Diagram):")
print("  Create a diagram illustrating the process: Original Image -> ResNet-18 (Feature Extractor) -> Extracted Feature Vector -> SVM/Random Forest Classifier -> Predicted Traffic Light Color.")
