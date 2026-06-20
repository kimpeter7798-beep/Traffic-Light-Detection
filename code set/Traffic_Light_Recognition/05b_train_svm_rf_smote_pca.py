import pickle
import time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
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

# Apply PCA
print("Applying PCA to the resampled training data...")
pca = PCA(n_components=0.95, random_state=42) # Retain 95% of variance
X_train_pca = pca.fit_transform(X_train_resampled)
X_test_pca = pca.transform(X_test)
print(f"Original feature dimension: {X_train_resampled.shape[1]}")
print(f"Reduced feature dimension after PCA: {X_train_pca.shape[1]}")
with open('C:\\Users\\kimpe\\pca_transformer.pkl', 'wb') as f:
    pickle.dump(pca, f)
print("PCA transformer saved to C:\\Users\\kimpe\\pca_transformer.pkl")

# Train and save Random Forest on PCA-reduced data
print("\nTraining Random Forest on PCA-reduced data...")
rf_pca_model = RandomForestClassifier(random_state=42)
start_time = time.time()
rf_pca_model.fit(X_train_pca, y_train_resampled)
rf_pca_train_time = time.time() - start_time

with open('C:\\Users\\kimpe\\rf_pca_model.pkl', 'wb') as f:
    pickle.dump(rf_pca_model, f)
print("Random Forest (with PCA) model saved to C:\\Users\\kimpe\\rf_pca_model.pkl")

print("Evaluating Random Forest (with PCA)...")
start_time = time.time()
y_pred_rf_pca = rf_pca_model.predict(X_test_pca)
rf_pca_inference_time = time.time() - start_time

print("Random Forest Classification Report (with SMOTE and PCA):")
print(classification_report(y_test, y_pred_rf_pca))
print(f"Random Forest (with PCA) Training Time: {rf_pca_train_time:.4f}s")
print(f"Random Forest (with PCA) Inference Time (for {len(X_test_pca)} samples): {rf_pca_inference_time:.4f}s")
