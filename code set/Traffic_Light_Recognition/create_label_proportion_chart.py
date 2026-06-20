import pandas as pd
import matplotlib.pyplot as plt
import os
import pickle
from collections import Counter
import numpy as np

# Define paths
extracted_features_path = 'C:\\Users\\kimpe\\extracted_features.pkl'
output_chart_path = 'C:\\Users\\kimpe\\Desktop\\label_proportion_chart.png'

# Load features and labels
try:
    with open(extracted_features_path, 'rb') as f:
        data = pickle.load(f)
    labels = np.array(data['labels'])
except FileNotFoundError:
    print(f"Error: Extracted features file not found at {extracted_features_path}")
    exit()

# Map numerical labels to meaningful names (Red, Yellow, Green)
# This requires knowing the mapping from the ImageFolder dataset
# Assuming labels correspond to the order of features
label_mapping = {0: 'Red', 1: 'Green', 2: 'Yellow'} # Assuming this order from ImageFolder
label_names = np.vectorize(label_mapping.get)(labels)

# Count the proportion of each label
label_counts = Counter(label_names)
total_labels = len(label_names)
label_proportions = {name: (count / total_labels) * 100 for name, count in label_counts.items()}

# Sort labels for consistent plotting order
sorted_labels = ['Red', 'Green', 'Yellow']
sorted_proportions = [label_proportions.get(label, 0) for label in sorted_labels]

# Create the bar chart
plt.figure(figsize=(8, 6))
plt.bar(sorted_labels, sorted_proportions, color=['red', 'green', 'yellow'])
plt.title('Proportion of Traffic Light Labels')
plt.xlabel('Traffic Light Color')
plt.ylabel('Proportion (%)')
plt.xticks(rotation=0) # Keep labels horizontal
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add percentage labels on top of bars
for index, value in enumerate(sorted_proportions):
    plt.text(index, value + 0.5, f'{value:.1f}%', ha='center', va='bottom')

plt.tight_layout()
plt.savefig(output_chart_path)
plt.close()

print(f"Bar chart saved to {output_chart_path}")