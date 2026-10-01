"""Обучает CatBoost на признаках писем, проверяет и сохраняет модель.

    python scripts/train_model.py

Данные — таблица data/features/features.csv (её делает build_features.py). Старых нормальных писем
CEAS и SpamAssassin берём по 600: их тысячи, и иначе они заглушают современные нормальные письма (Apache).
1. Проверка: модель учится на 70% писем и проверяется на остальных 30%. Деление по кампаниям: письма одной
   кампании или переписки целиком попадают в одну часть, иначе модель запоминает конкретные рассылки.
2. Итоговая модель учится на всех письмах, проверяется на внешних наборах (data/external_test) и на письмах
   из data/My_emls, если эти папки есть, и сохраняется в models/phishing_model.joblib.
"""
from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from phishing_extractor import FEATURE_NAMES, extract_features, parse_eml_file

ROOT = Path(__file__).parent.parent
TABLE = ROOT / "data" / "features" / "features.csv"
EXTERNAL = ROOT / "data" / "external_test"
MY_EMAILS = ROOT / "data" / "My_emls"
MODEL_PATH = ROOT / "models" / "phishing_model.joblib"
PER_SOURCE = {"CEAS_08_0": 600, "SpamAssasin_0": 600}  # сколько писем брать из источника; остальные — все
SEED = 42
EXTERNAL_SETS = {  # папка: правильный ответ
    "phishing_pot_holdout": 1,
    "legit_python_announce_2026": 0,
    "legit_hard_ham_2002": 0,
}


def main():
    df = load_table()
    print(f"Писем {len(df)}: " + ", ".join(f"{s} {n}" for s, n in df["sub_source"].value_counts().items()))

    train_idx, test_idx = next(GroupShuffleSplit(test_size=0.3, random_state=SEED).split(df, groups=df["group"]))
    test = df.iloc[test_idx]
    model = fit(df.iloc[train_idx])
    y = test["label"].values
    proba = model.predict_proba(test[FEATURE_NAMES].values)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, proba >= 0.5).ravel()
    print(f"\nТест (30% писем): AUC {roc_auc_score(y, proba):.3f}, точность {(tp + tn) / len(y):.1%}, "
          f"ложные тревоги {fp} из {tn + fp}, пропущено {fn} из {fn + tp}")

    model = fit(df)
    # проверочные наборы и личные письма в репозиторий не входят — если папок нет, проверка пропускается
    print("\nИтоговая модель (обучена на всех письмах), внешние наборы:")
    for name, label in EXTERNAL_SETS.items():
        paths = sorted((EXTERNAL / name).glob("*.eml"))
        if paths:
            p = predict(model, paths)
            print(f"   {name:28s} писем {len(p):3d}, верно {((p >= 0.5) == label).mean():.0%}")

    paths = sorted(MY_EMAILS.glob("*.eml"))
    if paths:
        p = predict(model, paths)
        print(f"\nМои письма (все нормальные): ниже 0.5 — {(p < 0.5).sum()} из {len(p)}")
        for path, value in sorted(zip(paths, p), key=lambda t: -t[1]):
            print(f"   {value:.2f}  {path.stem[:70]}")

    importance = sorted(zip(model.get_feature_importance(), FEATURE_NAMES), reverse=True)
    print("\nВажность признаков:", ", ".join(f"{name} {value:.0f}" for value, name in importance[:8]))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURE_NAMES}, MODEL_PATH)
    print(f"\nМодель сохранена: {MODEL_PATH}")


def load_table() -> pd.DataFrame:
    df = pd.read_csv(TABLE)
    parts = []
    for source, part in df.groupby("sub_source"):
        n = PER_SOURCE.get(source, len(part))
        parts.append(part.sample(n=min(n, len(part)), random_state=SEED))
    return pd.concat(parts)


def fit(part: pd.DataFrame) -> CatBoostClassifier:
    model = CatBoostClassifier(
        iterations=300, learning_rate=0.05, depth=4, auto_class_weights="Balanced",
        random_seed=SEED, verbose=0, allow_writing_files=False,
    )
    return model.fit(part[FEATURE_NAMES].values, part["label"].values)


def predict(model, paths):
    rows = pd.DataFrame([extract_features(parse_eml_file(p)) for p in paths])
    return model.predict_proba(rows[FEATURE_NAMES].values)[:, 1]


if __name__ == "__main__":
    main()
