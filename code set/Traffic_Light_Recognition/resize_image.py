from PIL import Image
import os

def resize_image(input_path, output_path, size):
    with Image.open(input_path) as img:
        img = img.resize(size)
        img.save(output_path)

input_image_path = "C:\\Users\\kimpe\\OneDrive\\바탕 화면\\yoon private\\증명사진\\김태윤.JPG"
output_image_path = "C:\\Users\\kimpe\\OneDrive\\바탕 화면\\yoon private\\증명사진\\김태윤_resized.JPG"
target_size = (130, 150) # width, height

try:
    resize_image(input_image_path, output_image_path, target_size)
    print(f"Image resized successfully and saved to {output_image_path}")
except FileNotFoundError:
    print(f"Error: The file {input_image_path} was not found.")
except Exception as e:
    print(f"An error occurred: {e}")