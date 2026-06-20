
import pandas as pd
import numpy as np
import json
import warnings
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Import samplers
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

# Import models
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings('ignore')

# 1. Load data
try:
    df = pd.read_csv('final_data.csv')
except FileNotFoundError:
    print("Error: 'final_data.csv' not found.")
    exit()

# 2. Preprocess data
if 'Unnamed: 0' in df.columns:
    df = df.drop('Unnamed: 0', axis=1)
df['Pass_Fail'] = df['Pass_Fail'].replace({1: 1, 2: 0})
X = df.drop('Pass_Fail', axis=1)
y = df['Pass_Fail']

# 3. Define models and samplers
models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Support Vector Machine": SVC(random_state=42, probability=True),
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Naive Bayes": GaussianNB(),
    "Multilayer Perceptron": MLPClassifier(random_state=42, max_iter=1000)
}

samplers = {
    "Under-sampling": RandomUnderSampler(random_state=42),
    "Over-sampling": RandomOverSampler(random_state=42),
    "SMOTE": SMOTE(random_state=42)
}

all_results = {}

# 4. Run evaluations
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for model_name, model in models.items():
    print(f"Processing Model: {model_name}...")
    all_results[model_name] = {}
    for sampler_name, sampler in samplers.items():
        print(f"  - Sampler: {sampler_name}")
        
        fold_metrics = {'Accuracy': [], 'Precision': [], 'Recall': [], 'F1-score': []}
        total_cm = np.zeros((2, 2), dtype=int)

        for train_index, test_index in skf.split(X, y):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            X_resampled, y_resampled = sampler.fit_resample(X_train_scaled, y_train)

            model.fit(X_resampled, y_resampled)
            y_pred = model.predict(X_test_scaled)
            
            # Add to total confusion matrix
            total_cm += confusion_matrix(y_test, y_pred, labels=[0, 1])

            fold_metrics['Accuracy'].append(accuracy_score(y_test, y_pred))
            fold_metrics['Precision'].append(precision_score(y_test, y_pred, zero_division=0))
            fold_metrics['Recall'].append(recall_score(y_test, y_pred, zero_division=0))
            fold_metrics['F1-score'].append(f1_score(y_test, y_pred, zero_division=0))

        sampler_results = {'folds': fold_metrics}
        stats = {}
        for metric, scores in fold_metrics.items():
            stats[metric] = {'mean': np.mean(scores), 'std': np.std(scores)}
        sampler_results['stats'] = stats
        sampler_results['confusion_matrix'] = total_cm.tolist()
        all_results[model_name][sampler_name] = sampler_results

# 5. Save results to JSON
with open('all_models_results.json', 'w') as f:
    json.dump(all_results, f, indent=4)

print("\nAll model evaluations completed and saved to 'all_models_results.json'")
