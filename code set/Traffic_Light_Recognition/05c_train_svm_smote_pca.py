
import pickle
import time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA

# Load features
with open('C:\\Users\\kimpe\\extracted_features.pkl', 'rb') as f:
    data = pickle.load(f)

features = np.array(data['features'])
labels = np.array(data['labels'])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# Apply SMOTE to the training data
print("Applying SMOTE to the training data...")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Load the fitted PCA transformer
with open('C:\\Users\\kimpe\\pca_transformer.pkl', 'rb') as f:
    pca = pickle.load(f)

# Apply PCA to the resampled training data and test data
print("Applying PCA to the resampled training data and test data...")
X_train_pca = pca.transform(X_train_resampled)
X_test_pca = pca.transform(X_test)
print(f"Original feature dimension: {X_train_resampled.shape[1]}")
print(f"Reduced feature dimension after PCA: {X_train_pca.shape[1]}")

# Train and save SVM on PCA-reduced data
print("\nTraining SVM on PCA-reduced data...")
svm_pca_model = SVC(random_state=42)
start_time = time.time()
svm_pca_model.fit(X_train_pca, y_train_resampled)
svm_pca_train_time = time.time() - start_time

with open('C:\\Users\\kimpe\\svm_pca_model.pkl', 'wb') as f:
    pickle.dump(svm_pca_model, f)
print("SVM (with PCA) model saved to C:\\Users\\kimpe\\svm_pca_model.pkl")

print("Evaluating SVM (with PCA)...")
start_time = time.time()
y_pred_svm_pca = svm_pca_model.predict(X_test_pca)
svm_pca_inference_time = time.time() - start_time

print("SVM Classification Report (with SMOTE and PCA):")
print(classification_report(y_test, y_pred_svm_pca))
print(f"SVM (with PCA) Training Time: {svm_pca_train_time:.4f}s")
print(f"SVM (with PCA) Inference Time (for {len(X_test_pca)} samples): {svm_pca_inference_time:.4f}s")
