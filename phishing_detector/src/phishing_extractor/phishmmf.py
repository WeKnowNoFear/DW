"""Загрузчик нормальных писем PhishMMF (CEAS и SpamAssassin): записи JSON → .eml.

    for row in load_phishmmf("data/raw/phishmmf"):
        email = parse_eml(row["eml"])

Письма собираются обратно в .eml, чтобы пройти через тот же parse_eml, что и письма пользователя.
В записях есть только отправитель, получатель, тема, дата и текст — HTML и вложений нет.
"""
import json
from pathlib import Path

FILES = ["CEAS_08_0", "SpamAssasin_0"]


def load_phishmmf(raw_dir):
    """Отдаёт по одному письму: {"id", "sub_source", "label", "eml"}."""
    for name in FILES:
        with open(Path(raw_dir) / f"{name}.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f):
                record = json.loads(line)
                yield {"id": f"{name}_{i}", "sub_source": name, "label": record["label"], "eml": record_to_eml(record)}


def record_to_eml(record: dict) -> bytes:
    headers = {
        "From": record.get("sender"),
        "To": record.get("receiver"),
        "Subject": record.get("subject"),
        "Date": record.get("date"),
    }
    lines = []
    for key, value in headers.items():
        if isinstance(value, str) and value.strip():  # в датасете бывает NaN вместо пустого заголовка
            lines.append(f"{key}: {' '.join(value.split())}")  # переносы строк сломали бы письмо
    lines += ["MIME-Version: 1.0", "Content-Type: text/plain; charset=utf-8", "Content-Transfer-Encoding: 8bit", ""]
    lines.append(record.get("body") or "")
    return "\n".join(lines).encode("utf-8")
