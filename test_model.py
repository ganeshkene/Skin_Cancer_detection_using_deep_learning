from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load model
model = load_model("models/best_skin_cancer_model.h5")

# Image path
img_path = "test.jpg"   # change this

img = image.load_img(img_path, target_size=(224, 224))
img = image.img_to_array(img)
img = img / 255.0
img = np.expand_dims(img, axis=0)

pred = model.predict(img)[0][0]

print("Prediction Value:", pred)

if pred > 0.5:
    print("Predicted Class: Melanoma")
else:
    print("Predicted Class: Benign")