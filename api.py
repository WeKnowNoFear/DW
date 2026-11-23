"""FastAPI для анализа .eml.

Запуск из корня проекта:
    python -m uvicorn api:app --reload

Проверка из PowerShell:
    curl.exe -F "file=@письмо.eml" http://127.0.0.1:8000/analyze
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from email_ai_html import Email, parse_eml
from email_ai_html.ai_html_model import load_model, predict_proba

logger = logging.getLogger(__name__)
ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"
TEXT_MODEL_DIR = (
    ROOT_DIR / "models" / "DANNDeberta_BiGRU_CRF_SentenceAux_20261103_041351"
)
IMAGE_MODEL_DIR = ROOT_DIR / "models" / "vit_ai_detector"

html_model = load_model()
text_model = None
text_model_error = None
image_model = None
image_model_error = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загружаем все тяжёлые модели один раз при старте API."""
    global text_model, text_model_error, image_model, image_model_error

    if (TEXT_MODEL_DIR / "best_model" / "model.safetensors").is_file():
        try:
            from email_ai_text_detector import load_detector

            text_model = load_detector(TEXT_MODEL_DIR)
            text_model_error = None
            logger.info(
                "Text detector loaded: device=%s, threshold=%.2f",
                text_model.device,
                text_model.threshold,
            )
        except Exception as error:
            text_model = None
            text_model_error = str(error)
            logger.exception("Could not load text detector")
    else:
        text_model = None
        text_model_error = (
            "Checkpoint не найден. Скопируйте папку best_model и "
            "best_postprocessing.json в каталог models текстового детектора."
        )
        logger.warning("Text detector is disabled: %s", text_model_error)

    if (IMAGE_MODEL_DIR / "best_model" / "config.json").is_file():
        try:
            from email_ai_image_detector import load_detector

            image_model = load_detector(IMAGE_MODEL_DIR)
            image_model_error = None
            logger.info(
                "Image detector loaded: device=%s, threshold=%.2f",
                image_model.device,
                image_model.threshold,
            )
        except Exception as error:
            image_model = None
            image_model_error = str(error)
            logger.exception("Could not load image detector")
    else:
        image_model = None
        image_model_error = (
            "Модель изображений не найдена. Ожидается "
            "models/vit_ai_detector/best_model/ с файлами ViT."
        )
        logger.warning("Image detector is disabled: %s", image_model_error)

    yield

    text_model = None
    image_model = None


app = FastAPI(title="Анализ происхождения писем", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "html_detector_loaded": html_model is not None,
        "text_detector_loaded": text_model is not None,
        "text_detector_error": text_model_error,
        "image_detector_loaded": image_model is not None,
        "image_detector_error": image_model_error,
    }


def analyze_html(email: Email):
    """Модель HTML."""
    p = predict_proba(html_model, email)
    if p is None:  # в письме нет HTML
        return None
    return {
        "ai_probability": round(p, 3),
        "is_ai": p >= html_model["threshold"],
        "threshold": round(html_model["threshold"], 3),
    }


def analyze_text(email: Email) -> dict:
    """Токеновый анализ текста с выделением AI-фрагментов."""
    if text_model is None:
        return {
            "available": False,
            "reason": text_model_error or "Текстовая модель не загружена.",
        }

    # Если письмо содержит HTML, берём извлечённый из него текст: так модель
    # увидит и текстовые блоки, которые могли отсутствовать в text/plain.
    if email.html.strip() and email.html_text.strip():
        text = email.html_text
        text_source = "html_text"
    else:
        text = email.body_text
        text_source = "text/plain" if email.text.strip() else "html_text"

    if not text.strip():
        return {"available": False, "reason": "В письме нет текста для анализа."}

    try:
        result = text_model.analyze(text)
        result["source"] = text_source
        return result
    except ValueError as error:
        return {"available": False, "reason": str(error)}


def analyze_images(email: Email) -> dict | None:
    """Анализирует вложенные и встроенные картинки из email.images.

    Внешние изображения представлены только URL. Мы не скачиваем их:
    это защищает API от SSRF и не обращается к сторонним серверам.
    """
    if not email.images:
        return None

    if image_model is None:
        return {
            "available": False,
            "reason": image_model_error or "Модель изображений не загружена.",
            "images_total": len(email.images),
            "images_analyzed": 0,
            "items": [],
        }

    analyzed = []
    skipped = []

    for index, image in enumerate(email.images, start=1):
        name = image.filename or image.content_id or f"image_{index}"

        if not image.data:
            skipped.append({
                "name": name,
                "kind": image.kind,
                "reason": "Нет байтов изображения. Для внешнего URL анализ не выполняется.",
            })
            continue

        try:
            probability = image_model.predict_proba(image.data)
        except ValueError as error:
            skipped.append({
                "name": name,
                "kind": image.kind,
                "reason": str(error),
            })
            continue
        except Exception:
            logger.exception("Image inference failed for %s", name)
            skipped.append({
                "name": name,
                "kind": image.kind,
                "reason": "Не удалось выполнить анализ этого изображения.",
            })
            continue

        analyzed.append({
            "name": name,
            "kind": image.kind,
            "content_type": image.content_type or None,
            "ai_probability": round(probability, 4),
            "real_probability": round(1.0 - probability, 4),
            "is_ai": probability >= image_model.threshold,
        })

    if not analyzed:
        return {
            "available": False,
            "reason": "Не найдено изображений с доступными байтами для анализа.",
            "images_total": len(email.images),
            "images_analyzed": 0,
            "items": [],
            "skipped": skipped,
        }

    # Для письма с несколькими изображениями выдаём среднюю P(AI),
    # сохраняя отдельный результат для каждой картинки.
    mean_probability = sum(item["ai_probability"] for item in analyzed) / len(analyzed)
    return {
        "available": True,
        "images_total": len(email.images),
        "images_analyzed": len(analyzed),
        "ai_probability": round(mean_probability, 4),
        "is_ai": mean_probability >= image_model.threshold,
        "threshold": round(image_model.threshold, 4),
        "aggregation": "mean_of_image_probabilities",
        "items": analyzed,
        "skipped": skipped,
    }


def combine(parts: dict) -> dict | None:
    """Усредняет вероятности тех классификаторов, которые реально дали ответ."""
    answered = {
        name: part
        for name, part in parts.items()
        if part is not None
        and part.get("available", True)
        and "ai_probability" in part
        and "is_ai" in part
    }
    if not answered:
        return None

    votes = [part["is_ai"] for part in answered.values()]
    return {
        "ai_probability": round(
            sum(part["ai_probability"] for part in answered.values()) / len(answered), 3
        ),
        "is_ai": sum(votes) > len(votes) / 2,
        "based_on": list(answered),
    }


@app.post("/analyze")
async def analyze(file: UploadFile) -> dict:
    data = await file.read()
    try:
        email = parse_eml(data)
    except Exception as error:
        raise HTTPException(400, f"Не удалось разобрать письмо: {error}")

    html_result = analyze_html(email)
    text_result = await run_in_threadpool(analyze_text, email)
    image_result = await run_in_threadpool(analyze_images, email)

    parts = {
        "html": html_result,
        "text": text_result,
        "images": image_result,
    }

    # Текстовая модель возвращает токеновые/фрагментные вероятности.
    # В это среднее сейчас входят только детекторы HTML и изображений.
    overall_result = combine({"html": html_result, "images": image_result})

    return {
        "file": file.filename,
        "email": {
            "subject": email.subject,
            "from": email.sender.address if email.sender else None,
            "date": email.date.isoformat() if email.date else None,
            "has_html": bool(email.html.strip()),
            "text_length": len(email.body_text),
            "links": len(email.urls),
            "images": len(email.images),
            "attachments": len(email.attachments),
        },
        **parts,
        # Поля с короткими названиями для общего feature vector проекта.
        "image_features": (
            image_result.get("items", []) if image_result and image_result.get("available") else []
        ),
        "image_ai_probability": (
            image_result.get("ai_probability") if image_result and image_result.get("available") else None
        ),
        "result": overall_result,
    }


class TextRequest(BaseModel):
    text: str = Field(min_length=1, description="Текст для анализа AI-фрагментов")


@app.post("/analyze-text")
async def analyze_text_endpoint(request: TextRequest) -> dict:
    """Дополнительный endpoint для проверки модели без загрузки .eml."""
    if text_model is None:
        raise HTTPException(503, text_model_error or "Текстовая модель не загружена.")
    try:
        return await run_in_threadpool(text_model.analyze, request.text)
    except ValueError as error:
        raise HTTPException(422, str(error))
