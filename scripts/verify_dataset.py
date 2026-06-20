import os

train_path = "dataset/train"
test_path = "dataset/test"

print("\nTRAIN DATASET")

for folder in os.listdir(train_path):
    path = os.path.join(train_path, folder)

    if os.path.isdir(path):
        count = len(os.listdir(path))
        print(f"{folder}: {count} images")

print("\nTEST DATASET")

for folder in os.listdir(test_path):
    path = os.path.join(test_path, folder)

    if os.path.isdir(path):
        count = len(os.listdir(path))
        print(f"{folder}: {count} images")