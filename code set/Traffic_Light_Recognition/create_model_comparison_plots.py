
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

import matplotlib.pyplot as plt
import seaborn as sns

# 1. 데이터 로드
# Scikit-learn 1.2부터 load_boston이 제거되어, 공개된 데이터셋 URL을 사용합니다.
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]
feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
X = pd.DataFrame(data, columns=feature_names)
y = pd.Series(target, name='PRICE')


# 2. 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. 모델 정의
models = {
    'RandomForest': RandomForestRegressor(random_state=42),
    'XGBoost': XGBRegressor(random_state=42),
    'LightGBM': LGBMRegressor(random_state=42),
    'CatBoost': CatBoostRegressor(random_state=42, verbose=0)
}

# 4. 모델 학습 및 평가
results = {}
for name, model in models.items():
    print(f"{name} model training...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    results[name] = {
        'MAE': mean_absolute_error(y_test, y_pred),
        'MSE': mean_squared_error(y_test, y_pred),
        'R²': r2_score(y_test, y_pred)
    }

results_df = pd.DataFrame(results).T
print("\n--- Model Performance Evaluation Results ---")
print(results_df)

# 5. 시각화
plt.style.use('seaborn-v0_8-whitegrid')

# MAE Comparison Plot
plt.figure(figsize=(10, 6))
sns.barplot(x=results_df.index, y=results_df['MAE'], palette='viridis')
plt.title('Model Comparison - MAE (Lower is Better)', fontsize=16)
plt.xlabel('Model', fontsize=12)
plt.ylabel('MAE', fontsize=12)
plt.savefig('mae_comparison.png')
print("\n'mae_comparison.png' saved.")

# MSE Comparison Plot
plt.figure(figsize=(10, 6))
sns.barplot(x=results_df.index, y=results_df['MSE'], palette='viridis')
plt.title('Model Comparison - MSE (Lower is Better)', fontsize=16)
plt.xlabel('Model', fontsize=12)
plt.ylabel('MSE', fontsize=12)
plt.savefig('mse_comparison.png')
print("'mse_comparison.png' saved.")

# R² Comparison Plot
plt.figure(figsize=(10, 6))
sns.barplot(x=results_df.index, y=results_df['R²'], palette='viridis')
plt.title('Model Comparison - R² (Higher is Better)', fontsize=16)
plt.xlabel('Model', fontsize=12)
plt.ylabel('R²', fontsize=12)
# Adjust y-axis range for R-squared to better show differences
min_r2 = results_df['R²'].min()
max_r2 = results_df['R²'].max()
plt.ylim([min_r2 * 0.98, max_r2 * 1.02])
plt.savefig('r2_comparison.png')
print("'r2_comparison.png' saved.")

plt.show()
