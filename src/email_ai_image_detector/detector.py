"""Загрузка ViT и инференс для изображений из .eml."""

from __future__ import annotations

import json
import os
import threading
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModelForImageClassification


class ImageAIDetector:
    """Один раз загруженная модель, которую переиспользует FastAPI."""

    def __init__(
        self,
        *,
        processor: Any,
        model: Any,
        device: torch.device,
        ai_label_id: int,
        threshold: float,
        max_image_bytes: int,
        max_image_pixels: int,
    ) -> None:
        self.processor = processor
        self.model = model
        self.device = device
        self.ai_label_id = int(ai_label_id)
        self.threshold = float(threshold)
        self.max_image_bytes = int(max_image_bytes)
        self.max_image_pixels = int(max_image_pixels)
        self._inference_lock = threading.Lock()

    @classmethod
    def from_artifact_dir(cls, artifact_dir: str | Path) -> "ImageAIDetector":
        """Ожидает структуру models/vit_ai_detector/best_model/ и threshold.json."""
        artifact_dir = Path(artifact_dir).expanduser().resolve()
        model_dir = artifact_dir / "best_model"

        required_files = [model_dir / "config.json", model_dir / "preprocessor_config.json"]
        weight_files = [model_dir / "model.safetensors", model_dir / "pytorch_model.bin"]
        missing = [str(path) for path in required_files if not path.is_file()]
        if not any(path.is_file() for path in weight_files):
            missing.append(
                f"{model_dir / 'model.safetensors'} (или pytorch_model.bin)"
            )
        if missing:
            raise FileNotFoundError(
                "Не найдены файлы модели изображений:\n- " + "\n- ".join(missing)
            )

        # Не скачиваем ничего из интернета при запуске API: используем только
        # экспортированный локально чекпоинт и его processor config.
        processor = AutoImageProcessor.from_pretrained(
            str(model_dir), local_files_only=True
        )
        model = AutoModelForImageClassification.from_pretrained(
            str(model_dir), local_files_only=True
        )

        requested_device = os.getenv("AI_IMAGE_DEVICE", "auto").casefold()
        if requested_device == "cpu":
            device = torch.device("cpu")
        elif requested_device in {"cuda", "gpu"}:
            if not torch.cuda.is_available():
                raise RuntimeError("AI_IMAGE_DEVICE=cuda задан, но CUDA недоступна.")
            device = torch.device("cuda")
        elif requested_device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            raise ValueError("AI_IMAGE_DEVICE должен быть auto, cpu или cuda.")

        if device.type == "cpu":
            torch.set_num_threads(min(os.cpu_count() or 4, 8))
        model.to(device)
        model.eval()

        ai_label_id = cls._find_ai_label_id(model.config)
        threshold = cls._load_threshold(artifact_dir)

        return cls(
            processor=processor,
            model=model,
            device=device,
            ai_label_id=ai_label_id,
            threshold=threshold,
            max_image_bytes=int(os.getenv("AI_IMAGE_MAX_BYTES", str(20 * 1024 * 1024))),
            max_image_pixels=int(os.getenv("AI_IMAGE_MAX_PIXELS", str(40_000_000))),
        )

    @staticmethod
    def _find_ai_label_id(config: Any) -> int:
        """Находит индекс AI-класса по id2label; для двух классов запасной индекс — 1."""
        labels = getattr(config, "id2label", {}) or {}
        ai_words = ("ai", "generated", "synthetic", "fake", "machine")
        matches: list[int] = []

        for raw_index, raw_label in labels.items():
            label = str(raw_label).casefold().replace("-", "_")
            if any(word in label for word in ai_words):
                matches.append(int(raw_index))

        if len(matches) == 1:
            return matches[0]
        if int(getattr(config, "num_labels", 2)) == 2:
            # В ноутбуке классы заданы явно: 0 = real, 1 = ai_generated.
            return 1
        raise ValueError(
            "Не удалось определить индекс AI-класса в config.id2label модели."
        )

    @staticmethod
    def _load_threshold(artifact_dir: Path) -> float:
        """Сначала AI_IMAGE_THRESHOLD, затем threshold.json, иначе 0.5."""
        configured = os.getenv("AI_IMAGE_THRESHOLD")
        if configured is not None:
            threshold = float(configured)
        else:
            threshold_path = artifact_dir / "threshold.json"
            if threshold_path.is_file():
                with threshold_path.open("r", encoding="utf-8") as file:
                    data = json.load(file)
                threshold = float(
                    data.get("selected_threshold", data.get("threshold", 0.5))
                )
            else:
                threshold = 0.5

        if not 0.0 < threshold < 1.0:
            raise ValueError(f"AI_IMAGE_THRESHOLD должен быть между 0 и 1, получено {threshold}.")
        return threshold

    @torch.inference_mode()
    def predict_proba(self, image_bytes: bytes) -> float:
        """Возвращает P(AI) для одной картинки, уже представленной байтами."""
        if not image_bytes:
            raise ValueError("У изображения отсутствуют данные.")
        if len(image_bytes) > self.max_image_bytes:
            raise ValueError(
                f"Изображение превышает лимит {self.max_image_bytes // (1024 * 1024)} МБ."
            )

        try:
            with Image.open(BytesIO(image_bytes)) as source:
                width, height = source.size
                if width * height > self.max_image_pixels:
                    raise ValueError("Слишком большое разрешение изображения.")
                image = source.convert("RGB")
        except (UnidentifiedImageError, OSError) as error:
            raise ValueError("Не удалось прочитать файл как изображение.") from error

        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        # Lock защищает модель при одновременных запросах к API.
        with self._inference_lock:
            logits = self.model(pixel_values=pixel_values).logits
            probabilities = torch.softmax(logits.float(), dim=1)[0]

        return float(probabilities[self.ai_label_id].item())


def load_detector(artifact_dir: str | Path) -> ImageAIDetector:
    """Публичная функция загрузки детектора для api.py."""
    return ImageAIDetector.from_artifact_dir(artifact_dir)
