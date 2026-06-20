import pandas as pd
import os
import shutil
from sklearn.model_selection import train_test_split

# HAM10000 Dataset Path
DATASET_PATH = r"C:\Users\Ganesh\Downloads\dataset"

# Read Metadata
metadata = pd.read_csv(
    os.path.join(DATASET_PATH, "HAM10000_metadata.csv")
)

# Convert 7 Classes -> 2 Classes
metadata["label"] = metadata["dx"].apply(
    lambda x: "Melanoma" if x == "mel" else "Benign"
)

# Train/Test Split
train_df, test_df = train_test_split(
    metadata,
    test_size=0.2,
    random_state=42,
    stratify=metadata["label"]
)

# Create Folders
folders = [
    "dataset/train/Benign",
    "dataset/train/Melanoma",
    "dataset/test/Benign",
    "dataset/test/Melanoma"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

# Find Image Location
def get_image_path(image_name):

    path1 = os.path.join(
        DATASET_PATH,
        "HAM10000_images_part_1",
        image_name
    )

    path2 = os.path.join(
        DATASET_PATH,
        "HAM10000_images_part_2",
        image_name
    )

    if os.path.exists(path1):
        return path1

    return path2


# Copy Train Images
for _, row in train_df.iterrows():

    image_name = row["image_id"] + ".jpg"

    src = get_image_path(image_name)

    dst = os.path.join(
        "dataset",
        "train",
        row["label"],
        image_name
    )

    shutil.copy2(src, dst)

# Copy Test Images
for _, row in test_df.iterrows():

    image_name = row["image_id"] + ".jpg"

    src = get_image_path(image_name)

    dst = os.path.join(
        "dataset",
        "test",
        row["label"],
        image_name
    )

    shutil.copy2(src, dst)

print("\nDataset Created Successfully!\n")

# Print Counts
for split in ["train", "test"]:
    for cls in ["Benign", "Melanoma"]:

        count = len(
            os.listdir(
                os.path.join(
                    "dataset",
                    split,
                    cls
                )
            )
        )

        print(f"{split}/{cls}: {count}")