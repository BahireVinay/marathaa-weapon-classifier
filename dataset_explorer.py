import os
from PIL import Image
import numpy as np

dataset_path = "weapons_dataset"

# 1. List all weapon classes directly under the main folder
class_names = sorted(os.listdir(dataset_path))
print(f"Found {len(class_names)} classes: {class_names}")

# 2. Pick the first image from the first class
sample_class = class_names[0]
class_path = os.path.join(dataset_path, sample_class)

# Make sure we don't accidentally pick up hidden system files
image_files = [f for f in os.listdir(class_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
sample_image_name = image_files[0]
sample_image_path = os.path.join(class_path, sample_image_name)

# 3. Open the image and convert it to a mathematical array
img = Image.open(sample_image_path)
img_array = np.array(img)

print(f"Image dimensions (Height, Width, Channels): {img_array.shape}")
img.show()