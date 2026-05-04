import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix


MODEL_PATH = "models/deepfake_model.h5"
DATA_DIR = "dataset/real-vs-fake"
CLASS_NAMES = ["fake", "real"]

IMG_SIZE = (224, 224)
BATCH_SIZE = 32


def load_test_data():
    test_dir = os.path.join(DATA_DIR, "test")

    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Dossier test introuvable : {test_dir}")

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASS_NAMES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return test_ds


def evaluate():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Modèle introuvable. Lance training/train.py d'abord."
        )

    model = tf.keras.models.load_model(MODEL_PATH)
    test_ds = load_test_data()

    loss, accuracy = model.evaluate(test_ds)

    print(f"\nTest loss : {loss:.4f}")
    print(f"Test accuracy : {accuracy:.4f}")

    y_true = []
    y_pred = []

    for images, labels in test_ds:
        predictions = model.predict(images)

        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(predictions, axis=1))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    evaluate()