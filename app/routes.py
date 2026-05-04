import os
import uuid

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for

from app.predictor import is_allowed_image, predict_image


main = Blueprint("main", __name__)


@main.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@main.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        flash("Aucun fichier envoyé.")
        return redirect(url_for("main.index"))

    file = request.files["file"]

    if file.filename == "":
        flash("Aucune image sélectionnée.")
        return redirect(url_for("main.index"))

    if not is_allowed_image(file.filename):
        flash("Format non supporté. Utilise jpg, jpeg, png, bmp ou webp.")
        return redirect(url_for("main.index"))

    upload_folder = current_app.config["UPLOAD_FOLDER"]
    os.makedirs(upload_folder, exist_ok=True)

    filename = f"{uuid.uuid4().hex}_{file.filename}"
    file_path = os.path.join(upload_folder, filename)

    file.save(file_path)

    try:
        result = predict_image(file_path)

        display_label = "Réelle" if result["label"] == "real" else "DeepFake"

        return render_template(
            "result.html",
            label=display_label,
            raw_label=result["label"],
            probability=result["probability_percent"],
            image_path=f"uploads/{filename}"
        )

    except Exception as e:
        flash(f"Erreur pendant la prédiction : {e}")
        return redirect(url_for("main.index"))