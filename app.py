from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from werkzeug.utils import secure_filename

import numpy as np
import os
import threading
import webbrowser

# ==================================================
# FLASK APP
# ==================================================

app = Flask(__name__)

# ==================================================
# MODEL
# ==================================================

MODEL_PATH = "models/best_skin_cancer_model.h5"

print(f"\nLoading Model: {MODEL_PATH}")

model = load_model(MODEL_PATH)

print("\n================================")
print("MODEL LOADED SUCCESSFULLY")
print("================================")

# ==================================================
# UPLOAD FOLDER
# ==================================================

UPLOAD_FOLDER = "static/uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ==================================================
# HOME PAGE
# ==================================================

@app.route("/")
def home():
    return render_template("index.html")


# ==================================================
# PREDICTION
# ==================================================

@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return render_template(
            "index.html",
            prediction="No file uploaded"
        )

    file = request.files["file"]

    if file.filename == "":
        return render_template(
            "index.html",
            prediction="No file selected"
        )

    try:

        # ----------------------------------
        # SAVE IMAGE
        # ----------------------------------

        filename = secure_filename(file.filename)

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        file.save(filepath)

        # ----------------------------------
        # LOAD IMAGE
        # ----------------------------------

        img = image.load_img(
            filepath,
            target_size=(224, 224)
        )

        img_array = image.img_to_array(img)

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        # MobileNetV2 preprocessing
        img_array = preprocess_input(
            img_array
        )

        # ----------------------------------
        # MODEL PREDICTION
        # ----------------------------------

        prediction = model.predict(
            img_array,
            verbose=0
        )

        print("\n" + "=" * 60)
        print("RAW PREDICTION:", prediction)
        print("=" * 60)

        pred_value = float(
            prediction[0][0]
        )

        print("PRED VALUE:", pred_value)

        # ----------------------------------
        # CLASSIFICATION
        # ----------------------------------

        if pred_value >= 0.5:

            result = "Melanoma"

            confidence = pred_value * 100

        else:

            result = "Benign"

            confidence = (1 - pred_value) * 100

        confidence = round(
            confidence,
            2
        )

        print(
            f"Prediction: {result}"
        )

        print(
            f"Confidence: {confidence}%"
        )

        image_path = "/" + filepath.replace(
            "\\",
            "/"
        )

        return render_template(
            "index.html",
            prediction=result,
            confidence=confidence,
            image_path=image_path
        )

    except Exception as e:

        print("\nERROR:", str(e))

        return render_template(
            "index.html",
            prediction=f"Error: {str(e)}"
        )


# ==================================================
# AUTO OPEN BROWSER
# ==================================================

def open_browser():

    webbrowser.open_new(
        "http://127.0.0.1:5000/"
    )


# ==================================================
# RUN APP
# ==================================================

if __name__ == "__main__":

    threading.Timer(
        1.5,
        open_browser
    ).start()

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True,
        use_reloader=False
    )