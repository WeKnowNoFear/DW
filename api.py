"""
python -m uvicorn api:app                                       # запуск сервера (из папки проекта)
curl.exe -F "file=@письмо.eml" http://127.0.0.1:8000/analyze    # проверка письма из командной строки
"""
from fastapi import FastAPI, HTTPException, UploadFile

from email_ai_html import Email, parse_eml
from email_ai_html.ai_html_model import load_model, predict_proba

app = FastAPI(title="Анализ происхождения писем")
html_model = load_model() 


def analyze_html(email):
    """Модель HTML"""
    p = predict_proba(html_model, email)
    if p is None:  # в письме нет HTML
        return None
    return {"ai_probability": round(p, 3), "is_ai": p >= html_model["threshold"],
            "threshold": round(html_model["threshold"], 3)}


def analyze_text(email):
    """Модель текста - подключается здесь."""
    return None


def analyze_images(email):
    """Модель картинок - подключается здесь. Картинки: email.images (у внешних только url, они не скачиваются)."""
    return None


def combine(parts: dict) -> dict | None:
    """Общий вывод по частям, которые ответили: средняя вероятность и большинство голосов ИИ."""
    answered = {name: part for name, part in parts.items() if part is not None}
    if not answered:
        return None
    votes = [part["is_ai"] for part in answered.values()]
    return {"ai_probability": round(sum(part["ai_probability"] for part in answered.values()) / len(answered), 3),
            "is_ai": sum(votes) > len(votes) / 2, "based_on": list(answered)}


@app.post("/analyze")
async def analyze(file: UploadFile) -> dict:
    data = await file.read()
    try:
        email = parse_eml(data)
    except Exception as error:
        raise HTTPException(400, f"Не удалось разобрать письмо: {error}")
    parts = {"html": analyze_html(email), "text": analyze_text(email), "images": analyze_images(email)}
    return {
        "file": file.filename,
        "email": {"subject": email.subject, "from": email.sender.address if email.sender else None,
                  "date": email.date.isoformat() if email.date else None, "has_html": bool(email.html.strip()),
                  "text_length": len(email.body_text), "links": len(email.urls), "images": len(email.images),
                  "attachments": len(email.attachments)},
        **parts,
        "result": combine(parts),
    }
