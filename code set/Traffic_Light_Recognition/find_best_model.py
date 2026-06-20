
import json
import pandas as pd
import matplotlib.pyplot as plt
import os

# --- Setup ---
INPUT_FILE = 'all_models_results.json'
OUTPUT_PATH = os.path.join(os.path.expanduser("~"), "OneDrive", "바탕 화면", "best_model_summary.jpg")

# --- Font Setup ---
try:
    plt.rcParams['font.family'] = 'Malgun Gothic'
except:
    plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

# 1. Load Data
try:
    with open(INPUT_FILE, 'r') as f:
        all_results = json.load(f)
except FileNotFoundError:
    print(f"Error: {INPUT_FILE} not found.")
    exit()

# 2. Find Best Performers
best_recall = {'value': -1, 'model': '', 'sampler': ''}
best_f1 = {'value': -1, 'model': '', 'sampler': ''}

for model_name, model_data in all_results.items():
    for sampler_name, results in model_data.items():
        # Check for best Recall
        current_recall = results['stats']['Recall']['mean']
        if current_recall > best_recall['value']:
            best_recall['value'] = current_recall
            best_recall['model'] = model_name
            best_recall['sampler'] = sampler_name

        # Check for best F1-score
        current_f1 = results['stats']['F1-score']['mean']
        if current_f1 > best_f1['value']:
            best_f1['value'] = current_f1
            best_f1['model'] = model_name
            best_f1['sampler'] = sampler_name

# 3. Format Results
sampler_map = {"Under-sampling": "언더샘플링", "Over-sampling": "오버샘플링", "SMOTE": "SMOTE"}

best_recall_combo_str = f"{sampler_map[best_recall['sampler']]} 기법 적용 {best_recall['model']}"
best_f1_combo_str = f"{sampler_map[best_f1['sampler']]} 기법 적용 {best_f1['model']}"

# 4. Print to Console
print("--- 전체 모델 중 최고 성능 조합 ---")
print(f"Recall 기준 최적 조합: {best_recall_combo_str} (값: {best_recall['value']:.4f})")
print(f"F1-Score 기준 최적 조합: {best_f1_combo_str} (값: {best_f1['value']:.4f})")

# 5. Create DataFrame for Table Image
summary_data = {
    '평가 지표': ['Recall (재현율)', 'F1-Score'],
    '최적 조합': [best_recall_combo_str, best_f1_combo_str],
    '성능 값': [f"{best_recall['value']:.4f}", f"{best_f1['value']:.4f}"]
}
df_summary = pd.DataFrame(summary_data)

# 6. Generate and Save Table Image
fig, ax = plt.subplots(figsize=(10, 3))
ax.axis('off')

table = ax.table(
    cellText=df_summary.values,
    colLabels=df_summary.columns,
    cellLoc='center',
    loc='center',
    colWidths=[0.2, 0.6, 0.2]
)

table.auto_set_font_size(False)
table.set_fontsize(14)
table.scale(1, 2)

for (i, j), cell in table.get_celld().items():
    if i == 0:
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#007bff')
    if i > 0 and j == 0:
        cell.set_text_props(weight='bold')

plt.title('최고 성능 모델 요약', fontsize=18, fontweight='bold', pad=20)
plt.savefig(OUTPUT_PATH, bbox_inches='tight', dpi=200)

print(f"\n요약 표 이미지가 다음 경로에 저장되었습니다: {OUTPUT_PATH}")
