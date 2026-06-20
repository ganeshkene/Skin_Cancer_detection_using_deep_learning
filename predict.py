import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# =====================================================
# LOAD MODEL
# =====================================================

MODEL_PATH = "models/skin_cancer_cnn.h5"

model = load_model(MODEL_PATH)

print("Model Loaded Successfully")

# =====================================================
# IMAGE PATH
# =====================================================

IMAGE_PATH = input(
    "\nEnter Image Path: "
)

# =====================================================
# LOAD IMAGE
# =====================================================

img = image.load_img(
    IMAGE_PATH,
    target_size=(224,224)
)

# =====================================================
# DISPLAY IMAGE
# =====================================================

plt.imshow(img)
plt.axis("off")

# =====================================================
# IMAGE TO ARRAY
# =====================================================

img_array = image.img_to_array(img)

# =====================================================
# NORMALIZATION
# =====================================================

img_array = img_array / 255.0

# =====================================================
# ADD BATCH DIMENSION
# =====================================================

img_array = np.expand_dims(
    img_array,
    axis=0
)

# =====================================================
# PREDICTION
# =====================================================
pred = model.predict(img_array)[0][0]

# confidence logic
confidence = float(pred)
label_conf = max(confidence, 1 - confidence)

# ✅ NEW RULE: detect non-skin / unknown
THRESHOLD = 0.75   # you can adjust 0.7–0.85

if label_conf < THRESHOLD:
    result = "Invalid Image (Not a skin lesion)"
    confidence_percent = round(label_conf * 100, 2)

else:
    if confidence > 0.5:
        result = "Melanoma"
        confidence_percent = round(confidence * 100, 2)
    else:
        result = "Benign"
        confidence_percent = round((1 - confidence) * 100, 2)

# =====================================================
# CLASSIFICATION
# =====================================================

if probability > 0.5:

    predicted_class = "Melanoma"

    confidence = probability * 100

else:

    predicted_class = "Benign"

    confidence = (1 - probability) * 100

# =====================================================
# OUTPUT
# =====================================================

print("\nPrediction :", predicted_class)

print(
    f"Confidence : {confidence:.2f}%"
)

# =====================================================
# SHOW RESULT ON IMAGE
# =====================================================

plt.title(
    f"{predicted_class}\nConfidence: {confidence:.2f}%"
)

plt.show()