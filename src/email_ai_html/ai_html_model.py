from pathlib import Path

import joblib
import numpy as np
from catboost import Pool

from .feature_descriptions import FEATURE_DESCRIPTIONS
from .html_features import extract_html_features, html_tokens

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_PATH = MODELS_DIR / "ai_html_full.joblib"


def load_model(path=MODEL_PATH) -> dict:
    """Модель — словарь: catboost (признаки html_features), vectorizer + logreg (словарь вёрстки), features, threshold."""
    return joblib.load(path)


def predict_parts(model: dict, email) -> tuple[float, float] | None:
    """Вероятности двух частей модели: по признакам (CatBoost) и по словарю вёрстки (логистическая регрессия)."""
    if not email.html.strip():
        return None  # в письме нет HTML — судить не о чем
    features = extract_html_features(email)
    row = np.array([[features[name] for name in model["features"]]])
    by_features = float(model["catboost"].predict_proba(row)[0][1])
    by_tokens = float(model["logreg"].predict_proba(model["vectorizer"].transform([html_tokens(email.html)]))[0][1])
    return by_features, by_tokens


def predict_proba(model: dict, email) -> float | None:
    """Вероятность того, что HTML написал ИИ: среднее двух частей. None — в письме нет HTML."""
    parts = predict_parts(model, email)
    return None if parts is None else sum(parts) / 2


def explain(model: dict, email, top: int = 5) -> list[dict]:
    """Главные признаки по SHAP части CatBoost: доля вклада (все признаки вместе — 100%), к кому тянет, что значит."""
    if not email.html.strip():
        return []
    features = extract_html_features(email)
    row = [[features[name] for name in model["features"]]]
    contributions = model["catboost"].get_feature_importance(Pool(row), type="ShapValues")[0][:-1]
    total = np.abs(contributions).sum()
    ranked = sorted(zip(model["features"], contributions), key=lambda item: -abs(item[1]))[:top]
    return [{"feature": name, "value": features[name], "share": 100 * abs(c) / total,
             "toward": "ИИ" if c > 0 else "человек", "meaning": FEATURE_DESCRIPTIONS[name]} for name, c in ranked]


def evidence(model: dict, email, top: int = 5, toward: str = "ИИ") -> list[dict]:
    """Улики из кода письма по словарю вёрстки: токены, которые сильнее всего тянут к ответу toward («ИИ» или «человек»)."""
    if not email.html.strip():
        return []
    x = model["vectorizer"].transform([html_tokens(email.html)])
    names = model["vectorizer"].get_feature_names_out()
    coef = model["logreg"].coef_[0]
    found = [(names[j], coef[j] * value) for j, value in zip(x.indices, x.data)]
    ranked = sorted(found, key=lambda item: -item[1] if toward == "ИИ" else item[1])[:top]
    return [{"token": token, "what": describe_token(token), "weight": float(w), "toward": "ИИ" if w > 0 else "человек"}
            for token, w in ranked]


def describe_token(token: str) -> str:
    kind, _, rest = token.partition(":")
    key, _, value = rest.partition(":")
    value = value.replace("_", " ")  # пробелы в значениях стилей заменены на _ (html_tokens)
    return {"t": f"тег <{rest}>", "p": f"свойство {rest} в атрибуте style", "pv": f"style: {key}: {value}",
            "tp": f"<{key}> со свойством {value}", "a": f"<{key}> с атрибутом {value}",
            "av": "атрибут " + rest.replace("_", " ").replace("=", '="', 1) + '"', "c": f"класс .{rest}",
            "sp": f"в блоке <style> есть свойство {rest}", "spv": f"в блоке <style>: {key}: {value}"}.get(kind, token)


def explain_text(model: dict, email, top: int = 5) -> str:
    parts = predict_parts(model, email)
    if parts is None:
        return "В письме нет HTML — судить не о чем."
    p = sum(parts) / 2
    verdict = "похоже на ИИ" if p >= model["threshold"] else "похоже на человека"
    lines = [f"Вероятность, что HTML написал ИИ: {p:.2f} — {verdict} (порог {model['threshold']:.2f})",
             f"  по признакам вёрстки: {parts[0]:.2f}, по словарю вёрстки: {parts[1]:.2f}",
             f"{top} главных признаков (% — доля от вклада всех признаков, вместе 100%):"]
    for place, r in enumerate(explain(model, email, top), 1):
        lines.append("-" * 60)
        lines.append(f"{place}. {r['feature']} = {r['value']:.2f} — {r['share']:.1f}%, тянет к ответу «{r['toward']}»")
        lines.append(f"   {r['meaning']}")
    lines.append("-" * 60)
    toward = "ИИ" if p >= model["threshold"] else "человек"
    lines.append(f"Улики в коде письма в пользу ответа «{toward}» (словарь вёрстки):")
    for r in evidence(model, email, top, toward):
        lines.append(f"  {r['what']} — тянет к ответу «{r['toward']}» ({r['weight']:+.2f})")
    return "\n".join(lines)
