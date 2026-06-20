import os

classes = ["Benign", "Melanoma"]

for cls in classes:

    train_count = len(
        os.listdir(
            os.path.join("dataset/train", cls)
        )
    )

    test_count = len(
        os.listdir(
            os.path.join("dataset/test", cls)
        )
    )

    total = train_count + test_count

    print("\nClass:", cls)
    print("Train:", train_count)
    print("Test:", test_count)
    print("Total:", total)