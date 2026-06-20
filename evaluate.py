import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    ConfusionMatrixDisplay
)

# =====================================================
# PARAMETERS
# =====================================================

IMG_HEIGHT = 224
IMG_WIDTH = 224

BATCH_SIZE = 32

TEST_DIR = "dataset/test"

# =====================================================
# LOAD MODEL
# =====================================================

MODEL_PATH = "models/best_skin_cancer_model.h5"

model = load_model(MODEL_PATH)

print("\n================================")
print("MODEL LOADED SUCCESSFULLY")
print("================================")

# =====================================================
# TEST GENERATOR
# =====================================================

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

print("\nClass Mapping:")
print(test_generator.class_indices)

# =====================================================
# PREDICTIONS
# =====================================================

pred_probabilities = model.predict(
    test_generator,
    verbose=1
)

pred_probabilities = pred_probabilities.flatten()

y_pred = (
    pred_probabilities >= 0.5
).astype(int)

y_true = test_generator.classes

# =====================================================
# METRICS
# =====================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred
)

recall = recall_score(
    y_true,
    y_pred
)

f1 = f1_score(
    y_true,
    y_pred
)

# =====================================================
# RESULTS
# =====================================================

print("\n================================")
print("MODEL EVALUATION")
print("================================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

# =====================================================
# CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\nConfusion Matrix:\n")
print(cm)

# =====================================================
# CLASSIFICATION REPORT
# =====================================================

print("\nClassification Report:\n")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "Benign",
            "Melanoma"
        ]
    )
)

# =====================================================
# DISPLAY CONFUSION MATRIX
# =====================================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Benign",
        "Melanoma"
    ]
)

disp.plot()

plt.title("Confusion Matrix")

plt.show()

# =====================================================
# ROC CURVE
# =====================================================

fpr, tpr, thresholds = roc_curve(
    y_true,
    pred_probabilities
)

roc_auc = auc(
    fpr,
    tpr
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"AUC = {roc_auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid()

plt.show()

# =====================================================
# AUC SCORE
# =====================================================

print(f"\nAUC Score : {roc_auc:.4f}")

print("\n================================")
print("EVALUATION COMPLETED")
print("================================")