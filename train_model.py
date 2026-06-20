import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input
)
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.optimizers import Adam

# ==================================================
# SETTINGS
# ==================================================

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 30

TRAIN_DIR = "dataset/train"
TEST_DIR = "dataset/test"

os.makedirs("models", exist_ok=True)

# ==================================================
# DATA AUGMENTATION
# ==================================================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    zoom_range=0.3,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

# ==================================================
# LOAD DATASET
# ==================================================

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=True
)

val_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

print("\n==============================")
print("CLASS MAPPING")
print(train_gen.class_indices)
print("==============================")

# ==================================================
# CLASS WEIGHTS
# ==================================================

classes = train_gen.classes

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(classes),
    y=classes
)

class_weights = dict(enumerate(class_weights))

print("\nCLASS WEIGHTS")
print(class_weights)
print()

# ==================================================
# MOBILENETV2 BASE MODEL
# ==================================================

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

# ==================================================
# CUSTOM HEAD
# ==================================================

inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))

x = base_model(inputs, training=False)

x = GlobalAveragePooling2D()(x)

x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)

x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)

outputs = Dense(1, activation="sigmoid")(x)

model = Model(inputs, outputs)

# ==================================================
# COMPILE STAGE 1
# ==================================================

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nMODEL SUMMARY\n")
model.summary()

# ==================================================
# CALLBACKS
# ==================================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "models/best_skin_cancer_model.h5",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

lr_reduce = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.3,
    patience=2,
    verbose=1,
    min_lr=1e-7
)

# ==================================================
# STAGE 1 TRAINING
# ==================================================

print("\n🚀 STAGE 1 : TRAINING CLASSIFIER HEAD\n")

history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10,
    callbacks=[
        early_stop,
        checkpoint,
        lr_reduce
    ],
    class_weight=class_weights
)

# ==================================================
# STAGE 2 FINE TUNING
# ==================================================

print("\n🔥 STAGE 2 : FINE TUNING MOBILENETV2\n")

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=[
        early_stop,
        checkpoint,
        lr_reduce
    ],
    class_weight=class_weights
)

# ==================================================
# SAVE MODEL
# ==================================================

model.save("models/best_skin_cancer_model.h5")

print("\n====================================")
print("TRAINING COMPLETED SUCCESSFULLY")
print("MODEL SAVED:")
print("models/best_skin_cancer_model.h5")
print("====================================")

# ==================================================
# ACCURACY GRAPH
# ==================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history2.history["accuracy"],
    label="Train Accuracy"
)

plt.plot(
    history2.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.show()

# ==================================================
# LOSS GRAPH
# ==================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history2.history["loss"],
    label="Train Loss"
)

plt.plot(
    history2.history["val_loss"],
    label="Validation Loss"
)

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.show()