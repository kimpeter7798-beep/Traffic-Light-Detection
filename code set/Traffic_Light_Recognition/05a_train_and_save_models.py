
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

# Train and save SVM
print("\nTraining SVM on resampled data...")
svm_model = SVC(random_state=42)
svm_model.fit(X_train_resampled, y_train_resampled)
with open('C:\\Users\\kimpe\\svm_model.pkl', 'wb') as f:
    pickle.dump(svm_model, f)
print("SVM model saved to C:\\Users\\kimpe\\svm_model.pkl")

# Train and save Random Forest
print("\nTraining Random Forest on resampled data...")
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_resampled, y_train_resampled)
with open('C:\\Users\\kimpe\\rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
print("Random Forest model saved to C:\\Users\\kimpe\\rf_model.pkl")
