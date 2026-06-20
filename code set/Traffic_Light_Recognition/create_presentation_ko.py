import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import numpy as np

# --- Configuration ---
INPUT_FILE = 'all_models_results.json'
OUTPUT_DIR = os.path.join(os.path.expanduser("~"), "OneDrive", "바탕 화면", "Model_Results_with_CM")
METRICS = ['Accuracy', 'Precision', 'Recall', 'F1-score']

# --- Font and Directory Setup ---
try:
    plt.rcParams['font.family'] = 'Malgun Gothic'
except:
    plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# --- Load Data ---
try:
    with open(INPUT_FILE, 'r') as f:
        all_results = json.load(f)
except FileNotFoundError:
    print(f"Error: {INPUT_FILE} not found.")
    exit()

# --- Main Loop for Plotting ---
for model_name, model_data in all_results.items():
    for sampler_name, results in model_data.items():
        print(f"Generating image for {model_name} with {sampler_name}...")

        # 1. Prepare DataFrame for the table
        table_data = []
        for i in range(5):
            row = [f"Fold {i+1}"] + [results['folds'][metric][i] for metric in METRICS]
            table_data.append(row)
        mean_row = ["Mean"] + [results['stats'][metric]['mean'] for metric in METRICS]
        table_data.append(mean_row)
        std_row = ["Std. Dev."] + [results['stats'][metric]['std'] for metric in METRICS]
        table_data.append(std_row)

        df = pd.DataFrame(table_data, columns=["Fold"] + METRICS)
        for metric in METRICS:
            df[metric] = df[metric].apply(lambda x: f"{x:.4f}")

        # 2. Create Plot with 2 subplots (1 row, 2 columns)
        fig, axes = plt.subplots(1, 2, figsize=(20, 7), gridspec_kw={'width_ratios': [1.5, 1]})
        fig.tight_layout(pad=6.0)

        # --- Left Subplot: Table ---
        axes[0].axis('off')
        table = axes[0].table(
            cellText=df.values,
            colLabels=df.columns,
            cellLoc='center',
            loc='center',
            colWidths=[0.15] + [0.2] * len(METRICS)
        )
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1, 1.4)

        for (i, j), cell in table.get_celld().items():
            if i == 0: # Header
                cell.set_text_props(weight='bold', color='white')
                cell.set_facecolor('#2c3e50')
            if j == 0: # First column
                cell.set_text_props(weight='bold')
            if i >= 6: # Mean/Std rows
                 cell.set_facecolor('#ecf0f1')
                 if j > 0: cell.set_text_props(weight='bold')

        # --- Right Subplot: Confusion Matrix ---
        cm_data = np.array(results['confusion_matrix'])
        sns.heatmap(cm_data, annot=True, fmt='d', cmap='Blues', ax=axes[1], 
                    cbar=False, annot_kws={"size": 16}, square=True)
        
        axes[1].set_title('혼동 행렬 (Confusion Matrix)', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Predicted Labels', fontsize=12)
        axes[1].set_ylabel('True Labels', fontsize=12)
        axes[1].xaxis.set_ticklabels(['Normal', 'Failure'], rotation=0)
        axes[1].yaxis.set_ticklabels(['Normal', 'Failure'], rotation=90, va='center')

        # 4. Super Title and Save
        sampler_map = {"Under-sampling": "언더샘플링", "Over-sampling": "오버샘플링", "SMOTE": "SMOTE"}
        title = f"{model_name} 모델 성능 - {sampler_map.get(sampler_name, sampler_name)} 적용"
        fig.suptitle(title, fontsize=20, fontweight='bold')
        
        clean_model_name = model_name.replace(' ', '_')
        clean_sampler_name = sampler_name.replace('-', '_')
        filename = f"{clean_model_name}_{clean_sampler_name}_with_CM.jpg"
        output_path = os.path.join(OUTPUT_DIR, filename)
        
        plt.savefig(output_path, bbox_inches='tight', dpi=200, pad_inches=0.4)
        plt.close(fig)

print(f"\nAll images with confusion matrices have been saved to: {OUTPUT_DIR}")