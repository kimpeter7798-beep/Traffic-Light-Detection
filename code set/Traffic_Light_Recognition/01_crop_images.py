
import json
import os
from PIL import Image

# Define paths
base_dir = "C:\\Users\\kimpe\\.gemini\\tmp\\15fda5f3183577b8e38a9eba25ada6631618a2fd66b6c589a286e637e178507d\\traffic_light"
train_json_path = os.path.join(base_dir, "train_dataset", "train.json")
image_base_dir = os.path.join(base_dir, "train_dataset")
output_dir = os.path.join(base_dir, "cropped_images")

# Create output directories
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

colors = ["red", "yellow", "green"]
for color in colors:
    color_dir = os.path.join(output_dir, color)
    if not os.path.exists(color_dir):
        os.makedirs(color_dir)

# Load annotations
with open(train_json_path, 'r') as f:
    annotations = json.load(f)

# Process images
for i, annotation in enumerate(annotations['annotations']):
    if annotation['ignore'] == 0 and annotation['inbox']:
        image_path = os.path.join(image_base_dir, annotation['filename'])
        try:
            with Image.open(image_path) as img:
                for light in annotation['inbox']:
                    color = light['color']
                    if color in colors:
                        bndbox = light['bndbox']
                        # The coordinates are floats, so we need to convert them to integers
                        box = (int(bndbox['xmin']), int(bndbox['ymin']), int(bndbox['xmax']), int(bndbox['ymax']))
                        cropped_img = img.crop(box)
                        
                        # Save the cropped image
                        # Sanitize filename
                        base_filename = os.path.basename(annotation['filename'])
                        name, ext = os.path.splitext(base_filename)
                        
                        # To avoid overwriting files with the same name, we add an index
                        cropped_filename = f"{name}_light_{i}_{colors.index(color)}.png"
                        
                        save_path = os.path.join(output_dir, color, cropped_filename)
                        cropped_img.save(save_path)
        except FileNotFoundError:
            print(f"Image not found: {image_path}")
        except Exception as e:
            print(f"An error occurred with image {image_path}: {e}")

print("Cropping complete.")
