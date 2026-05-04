import json
import sys
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "models/deepfake_model.h5"
CLASS_NAMES_PATH = "models/class_names.json"
IMG_SIZE = (224, 224)

if len(sys.argv) < 2:
    print("Utilisation : python test_image.py chemin_image")
    sys.exit()

image_path = sys.argv[1]

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

model = tf.keras.models.load_model(MODEL_PATH)

img = Image.open(image_path).convert("RGB")
img = img.resize(IMG_SIZE)

img_array = np.array(img).astype("float32")
img_array = np.expand_dims(img_array, axis=0)

pred = model.predict(img_array)

index = int(np.argmax(pred))
label = class_names[index]
probability = float(np.max(pred)) * 100

print("Image :", image_path)
print("Prediction :", label)
print("Confiance :", round(probability, 2), "%")
print("Scores bruts :", pred)