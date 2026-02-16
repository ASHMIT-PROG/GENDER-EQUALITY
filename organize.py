import os
import shutil
import random

# Source folders
male_source = "data/Male Faces"
female_source = "data/Female Faces"

# Destination folders
train_male = "data/train/male"
train_female = "data/train/female"
val_male = "data/val/male"
val_female = "data/val/female"

# Create folders if not exist
for folder in [train_male, train_female, val_male, val_female]:
    os.makedirs(folder, exist_ok=True)

# Only allow image extensions
valid_extensions = (".jpg", ".jpeg", ".png")

# Filter only image files
male_files = [f for f in os.listdir(male_source)
              if f.lower().endswith(valid_extensions)]

female_files = [f for f in os.listdir(female_source)
                if f.lower().endswith(valid_extensions)]

# Shuffle for randomness
random.shuffle(male_files)
random.shuffle(female_files)

# 80-20 split
split_male = int(0.8 * len(male_files))
split_female = int(0.8 * len(female_files))

def copy_files(files, source, destination):
    for file in files:
        src_path = os.path.join(source, file)
        dst_path = os.path.join(destination, file)
        shutil.copy2(src_path, dst_path)

# Copy files
copy_files(male_files[:split_male], male_source, train_male)
copy_files(male_files[split_male:], male_source, val_male)

copy_files(female_files[:split_female], female_source, train_female)
copy_files(female_files[split_female:], female_source, val_female)

print("Dataset organized successfully!")
print(f"Male images: {len(male_files)}")
print(f"Female images: {len(female_files)}")
