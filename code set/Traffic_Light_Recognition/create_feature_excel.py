import pickle
import pandas as pd
import numpy as np

# Load features and labels
with open('C:\\Users\\kimpe\\extracted_features.pkl', 'rb') as f:
    data = pickle.load(f)

features = np.array(data['features'])
labels = np.array(data['labels'])

# Create a DataFrame from features
# Each row is an image, each column is a feature
feature_df = pd.DataFrame(features)

# Add labels as a new column
# Assuming labels correspond to the order of features
feature_df['label'] = labels

# Map numerical labels to meaningful names (Red, Yellow, Green)
# This requires knowing the mapping from the ImageFolder dataset
# For now, we'll use a placeholder mapping. User can adjust if needed.
label_mapping = {0: 'Red', 1: 'Green', 2: 'Yellow'} # Assuming this order from ImageFolder
feature_df['label_name'] = feature_df['label'].map(label_mapping)

# Reorder columns to have label_name first for better readability
feature_df = feature_df[['label_name'] + [col for col in feature_df.columns if col != 'label_name' and col != 'label'] + ['label']]

# Save to Excel
excel_output_path = 'C:\\Users\\kimpe\\resnet_image_features.xlsx'
feature_df.to_excel(excel_output_path, index=False)

print(f"Features saved to {excel_output_path}")
