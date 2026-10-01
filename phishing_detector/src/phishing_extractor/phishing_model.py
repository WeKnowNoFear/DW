"""Модель фишинга: вероятность того, что письмо фишинговое.

    model = load_model()
    probability = predict_proba(model, extract_features(email))   # число от 0 до 1
"""
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "phishing_model.joblib"


def load_model(path=MODEL_PATH) -> dict:
    """{"model": классификатор sklearn, "features": имена признаков в порядке обучения}"""
    return joblib.load(path)


def predict_proba(model: dict, features: dict[str, float]) -> float:
    row = [[features[name] for name in model["features"]]]
    return float(model["model"].predict_proba(row)[0][1])
