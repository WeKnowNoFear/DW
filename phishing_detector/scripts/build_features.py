"""Считает признаки всех писем для обучения и сохраняет таблицу.

    python scripts/build_features.py

Письма:
  норма  — CEAS и SpamAssassin (data/raw/phishmmf), рассылки Apache (data/new_emails);
  фишинг — сырые .eml phishing_pot (data/raw/phishing_pot, скачать: scripts/download_phishing_pot.py).
Письма phishing_pot из проверочного набора data/external_test/phishing_pot_holdout и все письма
тех же кампаний в таблицу не попадают. Одинаковые письма записываются один раз.
Столбцы: id, sub_source, group (кампания, для деления выборки), признаки, label (1 — фишинг).
"""
import csv
import hashlib
import re
from pathlib import Path

from phishing_extractor import FEATURE_NAMES, extract_features, parse_eml
from phishing_extractor.phishmmf import load_phishmmf

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
HOLDOUT = DATA / "external_test" / "phishing_pot_holdout"
OUT = DATA / "features" / "features.csv"


def all_emails():
    yield from load_phishmmf(DATA / "raw" / "phishmmf")
    for path in sorted((DATA / "new_emails").glob("*.eml")):
        yield {"id": path.stem, "sub_source": "apache_lists", "label": 0, "eml": path.read_bytes()}
    holdout = {path.name for path in HOLDOUT.glob("*.eml")}
    for path in sorted((DATA / "raw" / "phishing_pot").glob("*.eml")):
        if path.name not in holdout:
            yield {"id": path.stem, "sub_source": "phishing_pot", "label": 1, "eml": path.read_bytes()}


def campaign(email) -> str:
    """Тема без Re:/Fwd:, чисел и регистра; письма одной кампании или переписки получают один ключ."""
    subject = re.sub(r"^((re|fwd?|aw|wg|tr)\s*:\s*)+", "", email.subject.lower())
    key = " ".join(re.sub(r"\d+", "#", subject).split())
    return key or "from:" + (email.sender.domain if email.sender else "")


def body_hash(email) -> str:
    text = " ".join(re.sub(r"\d+", "#", email.body_text.lower()).split())
    return hashlib.md5(f"{campaign(email)}|{text}".encode()).hexdigest()


def main():
    holdout_campaigns = {campaign(parse_eml(path.read_bytes())) for path in HOLDOUT.glob("*.eml")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    seen, count, skipped = set(), 0, 0
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "sub_source", "group", *FEATURE_NAMES, "label"])
        writer.writeheader()
        for row in all_emails():
            email = parse_eml(row["eml"])
            group, digest = campaign(email), body_hash(email)
            if digest in seen or (row["label"] == 1 and group in holdout_campaigns):
                skipped += 1
                continue
            seen.add(digest)
            features = extract_features(email)
            writer.writerow({"id": row["id"], "sub_source": row["sub_source"], "group": group, **features, "label": row["label"]})
            count += 1
    print(f"{OUT}: {count} писем, {len(FEATURE_NAMES)} признаков; пропущено дубликатов и писем проверочных кампаний: {skipped}")


if __name__ == "__main__":
    main()
