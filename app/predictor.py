import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


MODEL_PATH = "models/deepfake_model.h5"
CLASS_NAMES_PATH = "models/class_names.json"
IMG_SIZE = (224, 224)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

model = None
class_names = ["fake", "real"]


def load_class_names():
    global class_names

    if os.path.exists(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            class_names = json.load(f)

    return class_names


def load_prediction_model():
    global model

    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Modèle introuvable. Lance training/train.py d'abord."
            )

        model = tf.keras.models.load_model(MODEL_PATH)

    return model


def is_allowed_image(filename):
    extension = os.path.splitext(filename)[1].lower()
    return extension in ALLOWED_EXTENSIONS


def preprocess_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image introuvable : {image_path}")

    if not is_allowed_image(image_path):
        raise ValueError("Format non supporté.")

    try:
        img = Image.open(image_path)
        img = img.convert("RGB")
        img = img.resize(IMG_SIZE)

        img_array = np.array(img).astype("float32")
        img_array = np.expand_dims(img_array, axis=0)

        return img_array

    except UnidentifiedImageError:
        raise ValueError("Le fichier uploadé n'est pas une image valide.")


def predict_image(image_path):
    current_model = load_prediction_model()
    current_class_names = load_class_names()

    img_array = preprocess_image(image_path)

    predictions = current_model.predict(img_array)

    predicted_index = int(np.argmax(predictions))
    probability = float(np.max(predictions))
    label = current_class_names[predicted_index]

    return {
        "label": label,
        "probability": probability,
        "probability_percent": round(probability * 100, 2)
    }