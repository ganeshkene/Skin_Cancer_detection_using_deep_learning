import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# =====================================================
# Dataset Paths
# =====================================================

TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"

# =====================================================
# Image Parameters
# =====================================================

IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32

# =====================================================
# Data Augmentation
# =====================================================

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.20,
    width_shift_range=0.20,
    height_shift_range=0.20,
    shear_range=0.20,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.20
)

# =====================================================
# Validation Data
# =====================================================

validation_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.20
)

# =====================================================
# Train Generator
# =====================================================

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training',
    shuffle=True
)

# =====================================================
# Validation Generator
# =====================================================

validation_generator = validation_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    shuffle=True
)

# =====================================================
# Test Generator
# =====================================================

test_generator = ImageDataGenerator(
    rescale=1./255
).flow_from_directory(
    TEST_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# =====================================================
# Display Class Mapping
# =====================================================

print("\nClass Indices:")
print(train_generator.class_indices)

# =====================================================
# Visualize Augmented Images
# =====================================================

images, labels = next(train_generator)

plt.figure(figsize=(12, 8))

for i in range(9):
    plt.subplot(3, 3, i + 1)

    plt.imshow(images[i])

    plt.axis("off")

plt.suptitle("Augmented Training Images")

plt.tight_layout()

plt.show()