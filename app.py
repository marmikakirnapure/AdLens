from pathlib import Path
from uuid import uuid4

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from adlens.predictor import predict_ad


BASE = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

PERSONAS = [
    "Students",
    "Parents",
    "Working professionals",
    "Fitness enthusiasts",
    "Fashion shoppers",
    "Technology buyers",
    "Travel enthusiasts",
    "General audience"
]


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = None

    if request.method == "POST":
        file = request.files.get("ad_image")
        persona = request.form.get("persona", "General audience")

        if not file or not file.filename:
            error = "Please upload an advertisement."
        elif file.filename.rsplit(".", 1)[-1].lower() not in {
            "png", "jpg", "jpeg", "webp"
        }:
            error = "Upload a PNG, JPG, JPEG or WEBP image."
        elif persona not in PERSONAS:
            error = "Please select a valid audience."
        else:
            filename = secure_filename(file.filename)
            path = UPLOAD_FOLDER / f"{uuid4().hex}_{filename}"
            file.save(path)
            try:
                result = predict_ad(path, persona)
            except Exception as exc:
                error = str(exc)

    return render_template(
        "index.html", personas=PERSONAS, result=result, error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
