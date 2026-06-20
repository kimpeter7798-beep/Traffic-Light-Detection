
import pickle
import time
import torch
import torch.nn as nn
from torchvision import models, transforms
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from PIL import Image
import os

# Load test data
with open('C:\\Users\\kimpe\\extracted_features.pkl', 'rb') as f:
    data = pickle.load(f)

features = data['features']
labels = data['labels']

_, X_test, _, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# --- ResNet Evaluation ---
print("--- ResNet Evaluation ---")

# Load Model
resnet_model = models.resnet18()
num_classes = len(set(labels))
resnet_model.fc = nn.Linear(resnet_model.fc.in_features, num_classes)
resnet_model.load_state_dict(torch.load('C:\\Users\\kimpe\\resnet_model.pth'))
print(f"ResNet F1-Score and Accuracy are taken from the training script output.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create a dummy dataloader for the test set to measure inference time
# In a real scenario, you would use the actual test images, but for a fair comparison
# of inference time on the same machine, we can approximate with the feature vectors.
# This is a simplification to avoid loading images again.
dummy_input = torch.randn(len(X_test), 3, 224, 224) 

# --- ResNet Inference Time Measurement (per image) ---
# To get a realistic per-image inference time, we need to process an actual image.
# We'll use a dummy image path for demonstration, assuming it exists in the cropped_images directory.
# In a real scenario, you'd iterate through a test set of images.

# Define paths (re-using base_dir from 02_train_models.py for consistency)
base_dir = "C:\\Users\\kimpe\\.gemini\\tmp\\15fda5f3183577b8e38a9eba25ada6631618a2fd66b6c589a286e637e178507d\\traffic_light"
cropped_data_dir = os.path.join(base_dir, "cropped_images")

# Image transformations (same as during training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Find a sample image to measure inference time
sample_image_path = None
for root, _, files in os.walk(os.path.join(cropped_data_dir, 'red')):
    if files:
        sample_image_path = os.path.join(root, files[0])
        break

if sample_image_path is None:
    print("Error: No sample image found for ResNet inference time measurement.")
    resnet_inference_time_per_image = 0.0
else:
    # Preprocess the image once outside the timing loop
    img = Image.open(sample_image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)

    # Warm-up runs
    for _ in range(10):
        _ = resnet_model(img_tensor)

    # Measure inference time for the model's forward pass
    num_runs = 100 # Average over multiple runs for stability
    total_inference_time = 0.0
    
    with torch.no_grad():
        for _ in range(num_runs):
            start_time = time.time()
            _ = resnet_model(img_tensor)
            total_inference_time += (time.time() - start_time)
            
    resnet_inference_time_per_image = total_inference_time / num_runs

print(f"ResNet Inference Time (per image, averaged over {num_runs} runs, model forward pass only): {resnet_inference_time_per_image:.6f}s")


# --- SVM Evaluation ---
print("\n--- SVM Evaluation ---")
with open('C:\\Users\\kimpe\\svm_model.pkl', 'rb') as f:
    svm_model = pickle.load(f)

start_time = time.time()
y_pred_svm = svm_model.predict(X_test)
svm_inference_time = time.time() - start_time

print("SVM Classification Report:")
print(classification_report(y_test, y_pred_svm))
svm_inference_time_per_image = svm_inference_time / len(X_test)

print(f"SVM Inference Time (per image, for {len(X_test)} samples): {svm_inference_time_per_image:.6f}s")

# --- Random Forest Evaluation ---
print("\n--- Random Forest Evaluation ---")
with open('C:\\Users\\kimpe\\rf_model.pkl', 'rb') as f:
    rf_model = pickle.load(f)

start_time = time.time()
y_pred_rf = rf_model.predict(X_test)
rf_inference_time = time.time() - start_time

print("Random Forest Classification Report:")
print(classification_report(y_test, y_pred_rf))
rf_inference_time_per_image = rf_inference_time / len(X_test)

print(f"Random Forest Inference Time (per image, for {len(X_test)} samples): {rf_inference_time_per_image:.6f}s")


# --- Random Forest with PCA Evaluation ---
print("\n--- Random Forest with PCA Evaluation ---")
with open('C:\\Users\\kimpe\\rf_pca_model.pkl', 'rb') as f:
    rf_pca_model = pickle.load(f)

with open('C:\\Users\\kimpe\\pca_transformer.pkl', 'rb') as f:
    pca_transformer = pickle.load(f)

X_test_pca = pca_transformer.transform(X_test)

start_time = time.time()
y_pred_rf_pca = rf_pca_model.predict(X_test_pca)
rf_pca_inference_time = time.time() - start_time

print("Random Forest (with PCA) Classification Report:")
print(classification_report(y_test, y_pred_rf_pca))
rf_pca_inference_time_per_image = rf_pca_inference_time / len(X_test_pca)

print(f"Random Forest (with PCA) Inference Time (per image, for {len(X_test_pca)} samples): {rf_pca_inference_time_per_image:.6f}s")

# --- SVM with PCA Evaluation ---
print("\n--- SVM with PCA Evaluation ---")
with open('C:\\Users\\kimpe\\svm_pca_model.pkl', 'rb') as f:
    svm_pca_model = pickle.load(f)

# Use the same pca_transformer loaded above
start_time = time.time()
y_pred_svm_pca = svm_pca_model.predict(X_test_pca)
svm_pca_inference_time = time.time() - start_time

print("SVM (with PCA) Classification Report:")
print(classification_report(y_test, y_pred_svm_pca))
svm_pca_inference_time_per_image = svm_pca_inference_time / len(X_test_pca)

print(f"SVM (with PCA) Inference Time (per image, for {len(X_test_pca)} samples): {svm_pca_inference_time_per_image:.6f}s")


# --- Final Comparison ---
print("\n--- Final Model Comparison ---")
print("{:<20} | {:<15} | {:<15}".format("Model", "F1-Score (Macro)", "Inference Time (s)"))
print("-"*55)
# ResNet F1-score is from the training script, inference time is approximated here
print("{:<20} | {:<15.4f} | {:<15.6f}".format("ResNet-18", 0.9627, resnet_inference_time_per_image))

svm_f1 = classification_report(y_test, y_pred_svm, output_dict=True)['macro avg']['f1-score']
print("{:<20} | {:<15.4f} | {:<15.6f}".format("SVM", svm_f1, svm_inference_time_per_image))

svm_pca_f1 = classification_report(y_test, y_pred_svm_pca, output_dict=True)['macro avg']['f1-score']
print("{:<20} | {:<15.4f} | {:<15.6f}".format("SVM (PCA)", svm_pca_f1, svm_pca_inference_time_per_image))

rf_f1 = classification_report(y_test, y_pred_rf, output_dict=True)['macro avg']['f1-score']
print("{:<20} | {:<15.4f} | {:<15.6f}".format("Random Forest", rf_f1, rf_inference_time_per_image))

rf_pca_f1 = classification_report(y_test, y_pred_rf_pca, output_dict=True)['macro avg']['f1-score']
print("{:<20} | {:<15.4f} | {:<15.6f}".format("Random Forest (PCA)", rf_pca_f1, rf_pca_inference_time_per_image))
