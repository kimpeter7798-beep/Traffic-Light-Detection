
import torch
import torch.nn as nn
from torchvision import transforms, models
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import os
import pickle

# Define paths
base_dir = "C:\\Users\\kimpe\\.gemini\\tmp\\15fda5f3183577b8e38a9eba25ada6631618a2fd66b6c589a286e637e178507d\\traffic_light"
cropped_data_dir = os.path.join(base_dir, "cropped_images")
model_path = "C:\\Users\\kimpe\\resnet_model.pth"
feature_save_path = "C:\\Users\\kimpe\\extracted_features.pkl"

# Image transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load dataset
dataset = ImageFolder(cropped_data_dir, transform=transform)

# Create data loader
data_loader = DataLoader(dataset, batch_size=32, shuffle=False)

# Load pre-trained ResNet18 model and modify it for feature extraction
model = models.resnet18()
num_classes = len(dataset.classes)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load(model_path))

# Remove the last fully connected layer
feature_extractor = nn.Sequential(*list(model.children())[:-1])

# Set model to evaluation mode
feature_extractor.eval()

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
feature_extractor.to(device)

# Extract features
features = []
labels = []

with torch.no_grad():
    for images, batch_labels in data_loader:
        images = images.to(device)
        
        # Get features
        batch_features = feature_extractor(images)
        batch_features = batch_features.view(batch_features.size(0), -1) # Flatten
        
        features.extend(batch_features.cpu().numpy())
        labels.extend(batch_labels.cpu().numpy())

# Save features and labels
with open(feature_save_path, 'wb') as f:
    pickle.dump({'features': features, 'labels': labels}, f)

print(f"Features extracted and saved to {feature_save_path}")
