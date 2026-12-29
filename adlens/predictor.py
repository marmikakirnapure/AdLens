from pathlib import Path
import re

import joblib
import numpy as np

from adlens.image_processing import process_image
from adlens.feature_extraction import FeatureExtractor
from adlens.text_extraction import extract_text
from adlens.feedback import ADFeedback


BASE = Path(__file__).resolve().parents[1]
MODEL_FOLDER = BASE / "models"
extractor = None
feedback_model = None


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9]", "_", str(value))


def predict_ad(image_path, persona):
    global extractor, feedback_model

    overall_path = MODEL_FOLDER / "overall_model.pkl"
    if not overall_path.exists():
        raise FileNotFoundError("Run python train_model.py first.")

    if extractor is None:
        extractor = FeatureExtractor()

    features = extractor.extract(process_image(image_path))
    X = np.asarray(features).reshape(1, -1)

    overall_model = joblib.load(overall_path)
    overall_score = float(overall_model.predict(X)[0])
    overall_score = max(1.0, min(5.0, overall_score))

    persona_path = MODEL_FOLDER / f"persona_{safe_name(persona)}.pkl"
    persona_score = None
    if persona_path.exists():
        persona_model = joblib.load(persona_path)
        persona_score = float(persona_model.predict(X)[0])
        persona_score = max(1.0, min(5.0, persona_score))

    ad_text = extract_text(image_path)

    if feedback_model is None:
        feedback_model = ADFeedback()

    feedback = feedback_model.analyze(image_path, ad_text, persona)

    return {
        "overall_score": round(overall_score, 2),
        "persona_score": round(persona_score, 2) if persona_score is not None else None,
        "persona": persona,
        "ad_text": ad_text or "No readable text detected.",
        "visual_description": feedback["visual_description"],
        "feedback": feedback["feedback"]
    }
