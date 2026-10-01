import os
import shutil
import random
import math

# 1. Setup paths
original_dataset_path = "weapons_dataset"
new_dataset_path = "yolo_dataset" # Creating a new folder to keep originals safe

# The split ratios from your original project: 70% train, 15% validation, 15% test
split_ratios = {"train": 0.70, "val": 0.15, "test": 0.15}

# 2. Create the YOLO folder structure
for split in split_ratios.keys():
    os.makedirs(os.path.join(new_dataset_path, split), exist_ok=True)

# 3. Process each weapon class
# This gets a list of your 15 weapon folders
classes = [d for d in os.listdir(original_dataset_path) if os.path.isdir(os.path.join(original_dataset_path, d))]

for weapon_class in classes:
    print(f"Processing {weapon_class}...")
    
    # Create the weapon class folders inside train, val, and test
    for split in split_ratios.keys():
        os.makedirs(os.path.join(new_dataset_path, split, weapon_class), exist_ok=True)

    # Get all images in the current weapon class
    class_path = os.path.join(original_dataset_path, weapon_class)
    images = [f for f in os.listdir(class_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    # Shuffle images to ensure a random, fair test
    random.shuffle(images)
    
    # Calculate exact indices to slice the list into three parts
    total_images = len(images)
    train_end = math.floor(total_images * split_ratios["train"])
    val_end = train_end + math.floor(total_images * split_ratios["val"])
    
    # Slice the list of images
    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]
    
    # 4. Copy the files to their new destinations
    splits = {
        "train": train_images,
        "val": val_images,
        "test": test_images
    }
    
    for split_name, split_images in splits.items():
        for img in split_images:
            src = os.path.join(class_path, img)
            dst = os.path.join(new_dataset_path, split_name, weapon_class, img)
            shutil.copy2(src, dst) # copy2 preserves the original file metadata

print("\nSuccess! Your dataset is now split into train, val, and test folders.")