
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
import torch

from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from adlens.image_processing import process_image


BASE = Path(__file__).resolve().parent
EXCEL = BASE / "AdLens_Complete_Formatted_Workbook.xlsx"
IMAGE_FOLDER = BASE / "DATASET FINAL"
MODEL_FOLDER = BASE / "models"

MODEL_FOLDER.mkdir(exist_ok=True)

RATING_COLUMN = "Overall Rating (1–5)"
PERSONA_COLUMN = "Persona"


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9]", "_", str(value))


def main():
    if not EXCEL.exists():
        raise FileNotFoundError(
            f"Workbook not found: {EXCEL}"
        )

    if not IMAGE_FOLDER.exists():
        raise FileNotFoundError(
            f"Image folder not found: {IMAGE_FOLDER}"
        )

    inventory = pd.read_excel(
        EXCEL, sheet_name="Image Inventory"
    )
    ratings = pd.read_excel(
        EXCEL, sheet_name="Human Ratings"
    )

    for column in ["Image ID", "Image File Name"]:
        if column not in inventory.columns:
            raise ValueError(
                f"Image Inventory needs column: {column}"
            )

    for column in ["Image ID", RATING_COLUMN]:
        if column not in ratings.columns:
            raise ValueError(
                f"Human Ratings needs column: {column}"
            )

    ratings[RATING_COLUMN] = pd.to_numeric(
        ratings[RATING_COLUMN], errors="coerce"
    )
    ratings = ratings.dropna(
        subset=[RATING_COLUMN, "Image ID"]
    )

    processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32"
    )

    clip = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32"
    )
    clip.eval()

    image_features = {}

    for _, row in inventory.iterrows():
        image_id = row["Image ID"]
        filename = str(row["Image File Name"])
        matches = list(IMAGE_FOLDER.rglob(filename))

        if not matches:
            print("Image not found:", filename)
            continue

        try:
            rgb_image = process_image(matches[0])
            image = Image.fromarray(rgb_image).convert("RGB")

            inputs = processor(
                images=image,
                return_tensors="pt"
            )

            with torch.no_grad():
                output = clip.get_image_features(**inputs)

            # Handle different Transformers output formats.
            if hasattr(output, "pooler_output"):
                vector = output.pooler_output
            elif hasattr(output, "image_embeds"):
                vector = output.image_embeds
            else:
                vector = output

            vector = vector / vector.norm(
                dim=-1, keepdim=True
            )

            image_features[image_id] = (
                vector.squeeze(0).cpu().numpy()
            )

            print("Processed:", filename)

        except Exception as error:
            print("Skipped:", filename, "-", error)

    def train_one_model(frame, filename):
        X = []
        y = []

        for _, rating in frame.iterrows():
            image_id = rating["Image ID"]

            if image_id in image_features:
                X.append(image_features[image_id])
                y.append(float(rating[RATING_COLUMN]))

        if len(X) < 10:
            print(
                f"Not enough matched ratings for {filename}. "
                f"Found {len(X)}; need at least 10."
            )
            return False

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        error = mean_absolute_error(
            y_test, predictions
        )

        print(
            f"{filename} - Mean Absolute Error: "
            f"{error:.2f}"
        )

        joblib.dump(
            model, MODEL_FOLDER / filename
        )

        print("Saved model:", filename)
        return True

    train_one_model(
        ratings, "overall_model.pkl"
    )

    if PERSONA_COLUMN in ratings.columns:
        persona_ratings = ratings.dropna(
            subset=[PERSONA_COLUMN]
        )

        if persona_ratings.empty:
            print("No persona-specific ratings found.")

        for persona, group in persona_ratings.groupby(
            PERSONA_COLUMN
        ):
            train_one_model(
                group,
                f"persona_{safe_name(persona)}.pkl"
            )
    else:
        print(
            "No Persona column found in Human Ratings. "
            "Only the overall model can be trained."
        )


if __name__ == "__main__":
    main()
