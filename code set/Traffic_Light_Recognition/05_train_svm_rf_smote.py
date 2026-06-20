import pickle
import time
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE

# Load features
with open('C:\\Users\\kimpe\\extracted_features.pkl', 'rb') as f:
    data = pickle.load(f)

features = data['features']
labels = data['labels']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# Apply SMOTE to the training data
print("Applying SMOTE to the training data...")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

# Train and evaluate SVM on the resampled data
print("\nTraining SVM on resampled data...")
svm_model = SVC(random_state=42)
start_time = time.time()
svm_model.fit(X_train_resampled, y_train_resampled)
svm_train_time = time.time() - start_time

print("Evaluating SVM...")
start_time = time.time()
y_pred_svm = svm_model.predict(X_test)
svm_inference_time = time.time() - start_time

print("SVM Classification Report (with SMOTE):")
print(classification_report(y_test, y_pred_svm))
print(f"SVM Training Time: {svm_train_time:.4f}s")
print(f"SVM Inference Time (for {len(X_test)} samples): {svm_inference_time:.4f}s")

# Train and evaluate Random Forest on the resampled data
print("\nTraining Random Forest on resampled data...")
rf_model = RandomForestClassifier(random_state=42)
start_time = time.time()
rf_model.fit(X_train_resampled, y_train_resampled)
rf_train_time = time.time() - start_time

print("Evaluating Random Forest...")
start_time = time.time()
y_pred_rf = rf_model.predict(X_test)
rf_inference_time = time.time() - start_time

print("Random Forest Classification Report (with SMOTE):")
print(classification_report(y_test, y_pred_rf))
print(f"Random Forest Training Time: {rf_train_time:.4f}s")
print(f"Random Forest Inference Time (for {len(X_test)} samples): {rf_inference_time:.4f}s")
