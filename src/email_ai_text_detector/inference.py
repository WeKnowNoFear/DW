"""Загрузка Full Union checkpoint и поиск AI-фрагментов в тексте.

Алгоритм инференса повторяет detecotor-interactive.ipynb:
- fast tokenizer с offset mapping;
- окна по 384 токена, перекрытие 96 (шаг 286);
- CRF marginals для BIO-тегов;
- P(AI) = P(B-AI) + P(I-AI);
- усреднение вероятностей токенов, попавших в несколько окон;
- threshold + merge_gap + min_span_length из validation-selected postprocessing.
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from .model import DANNBoundaryBiGRUCRF


MODEL_DISPLAY_NAME = "DANN mDeBERTa + BiGRU + BIO-CRF + SentenceAux"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    return value if isinstance(value, dict) else {}


def _load_postprocessing(artifact_dir: Path) -> tuple[float, int, int]:
    """Читаем выбранные на validation порог и параметры объединения фрагментов."""
    selected = _read_json(artifact_dir / "best_postprocessing.json")
    if not selected:
        selected = _read_json(artifact_dir / "validation_selection_policy.json")

    if selected:
        threshold = float(selected.get("threshold", selected.get("selected_threshold", 0.85)))
        merge_gap = int(selected.get("merge_gap_chars", 5))
        min_span_length = int(selected.get("min_span_length_chars", 20))
        return threshold, merge_gap, min_span_length

    model_config = _read_json(artifact_dir / "best_model_config.json")
    postprocessing = model_config.get("postprocessing", {})
    operating_point = model_config.get("selected_validation_operating_point", {})
    threshold = float(operating_point.get("threshold", 0.85))
    merge_gap = int(postprocessing.get("merge_gap_chars", 5))
    min_span_length = int(postprocessing.get("min_span_length_chars", 20))
    return threshold, merge_gap, min_span_length


class TextDetector:
    """Загруженная модель. Один экземпляр переиспользуется всеми запросами API."""

    def __init__(
        self,
        *,
        model: DANNBoundaryBiGRUCRF,
        tokenizer: Any,
        device: torch.device,
        max_length: int,
        content_length: int,
        window_overlap: int,
        threshold: float,
        merge_gap: int,
        min_span_length: int,
        batch_size: int,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = int(max_length)
        self.content_length = int(content_length)
        self.window_overlap = int(window_overlap)
        self.window_step = self.content_length - self.window_overlap
        self.threshold = float(threshold)
        self.merge_gap = int(merge_gap)
        self.min_span_length = int(min_span_length)
        self.batch_size = max(1, int(batch_size))
        self.use_fp16 = self.device.type == "cuda"
        self._inference_lock = threading.Lock()

        if self.max_length != self.content_length + 2:
            raise ValueError(
                "Некорректная конфигурация окон: max_length должен быть content_length + 2."
            )
        if self.window_step <= 0:
            raise ValueError("window_step должен быть положительным.")
        if not 0.0 < self.threshold < 1.0:
            raise ValueError(f"Некорректный threshold: {self.threshold}")

    @classmethod
    def from_artifact_dir(cls, artifact_dir: str | Path) -> "TextDetector":
        artifact_dir = Path(artifact_dir).expanduser().resolve()
        model_dir = artifact_dir / "best_model"

        required_files = (
            model_dir / "config.json",
            model_dir / "model.safetensors",
            model_dir / "tokenizer_config.json",
            model_dir / "tokenizer.json",
        )
        missing = [str(path) for path in required_files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "В каталоге best_model отсутствуют обязательные файлы:\n- "
                + "\n- ".join(missing)
            )

        config = _read_json(model_dir / "config.json")
        experiment_config = _read_json(artifact_dir / "best_model_config.json")
        chosen = experiment_config.get("chosen_experiment", {})

        max_length = int(chosen.get("max_length", 384))
        content_length = int(chosen.get("content_length", max_length - 2))
        window_overlap = int(chosen.get("window_overlap", 96))
        num_domains = int(config.get("num_domains", chosen.get("num_domains", 43)))
        bigru_hidden_size = int(config.get("bigru_hidden_size", chosen.get("bigru_hidden_size", 256)))
        bigru_num_layers = int(config.get("bigru_num_layers", chosen.get("bigru_num_layers", 2)))
        bigru_dropout = float(config.get("bigru_dropout", chosen.get("bigru_dropout", 0.10)))
        crf_constrain_o_to_i = bool(
            config.get("crf_constrain_o_to_i", chosen.get("crf_constrain_o_to_i", True))
        )

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            use_fast=True,
            local_files_only=True,
        )
        if not tokenizer.is_fast:
            raise RuntimeError("Для сохранения границ фрагментов нужен fast tokenizer.")
        if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
            raise RuntimeError("В tokenizer отсутствует CLS или SEP token ID.")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            torch.set_num_threads(min(os.cpu_count() or 4, 8))

        model = DANNBoundaryBiGRUCRF.from_pretrained(
            str(model_dir),
            num_domains=num_domains,
            num_bio_labels=3,
            bigru_hidden_size=bigru_hidden_size,
            bigru_num_layers=bigru_num_layers,
            bigru_dropout=bigru_dropout,
            crf_constrain_o_to_i=crf_constrain_o_to_i,
            ignore_mismatched_sizes=False,
            local_files_only=True,
        )

        # Повторяем ограничение O -> I-AI, заданное в обучении.
        model.bio_crf.constrain_o_to_i = crf_constrain_o_to_i
        with torch.no_grad():
            model.bio_crf.invalid_transition_mask.zero_()
            if crf_constrain_o_to_i:
                model.bio_crf.invalid_transition_mask[0, 2] = True

        model.to(device)
        model.eval()

        threshold, merge_gap, min_span_length = _load_postprocessing(artifact_dir)
        default_batch_size = 8 if device.type == "cuda" else 2
        batch_size = int(os.getenv("AI_TEXT_BATCH_SIZE", str(default_batch_size)))

        return cls(
            model=model,
            tokenizer=tokenizer,
            device=device,
            max_length=max_length,
            content_length=content_length,
            window_overlap=window_overlap,
            threshold=threshold,
            merge_gap=merge_gap,
            min_span_length=min_span_length,
            batch_size=batch_size,
        )

    def _make_windows(self, token_count: int) -> list[tuple[int, int]]:
        windows: list[tuple[int, int]] = []
        start = 0
        while start < token_count:
            end = min(start + self.content_length, token_count)
            windows.append((start, end))
            if end >= token_count:
                break
            start += self.window_step
        return windows

    @torch.inference_mode()
    def _predict_token_probabilities(
        self, text: str
    ) -> tuple[list[int], list[tuple[int, int]], np.ndarray, list[tuple[int, int]], float]:
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        input_ids = list(encoded["input_ids"])
        offsets = [
            (int(start), int(end))
            for start, end in encoded["offset_mapping"]
        ]
        if not input_ids:
            raise ValueError("После токенизации не осталось токенов.")

        windows = self._make_windows(len(input_ids))
        probability_sum = np.zeros((len(input_ids), 3), dtype=np.float32)
        probability_counts = np.zeros(len(input_ids), dtype=np.int32)
        # В обучении document head получал отдельную метку для каждого окна:
        # human=0, ai=1, mixed=-100. Поэтому агрегируем P(ai) по всем окнам.
        document_window_probabilities: list[float] = []

        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = 0

        for batch_start in range(0, len(windows), self.batch_size):
            batch_windows = windows[batch_start : batch_start + self.batch_size]
            sequences = [
                [cls_id] + input_ids[start:end] + [sep_id]
                for start, end in batch_windows
            ]
            max_batch_length = max(len(sequence) for sequence in sequences)

            input_batch = torch.full(
                (len(sequences), max_batch_length),
                int(pad_id),
                dtype=torch.long,
            )
            mask_batch = torch.zeros(
                (len(sequences), max_batch_length),
                dtype=torch.long,
            )

            for index, sequence in enumerate(sequences):
                input_batch[index, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
                mask_batch[index, : len(sequence)] = 1

            sequence_lengths = torch.tensor(
                [len(sequence) for sequence in sequences],
                dtype=torch.long,
            )
            input_batch = input_batch.to(self.device, non_blocking=self.device.type == "cuda")
            mask_batch = mask_batch.to(self.device, non_blocking=self.device.type == "cuda")

            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if self.use_fp16
                else nullcontext()
            )
            with autocast_context:
                outputs = self.model(
                    input_ids=input_batch,
                    attention_mask=mask_batch,
                    sequence_lengths=sequence_lengths,
                )

            # Вспомогательная document head обучалась на двух классах:
            # human=0 и ai=1. Для длинного текста получаем прогноз каждого
            # окна и затем усредняем их (так же, как окна взвешивались в loss).
            document_logits = outputs.logits.float()
            if document_logits.ndim != 2 or document_logits.shape[1] != 2:
                raise RuntimeError(
                    "Document head должна возвращать два логита: Human и AI; "
                    f"получена форма {tuple(document_logits.shape)}."
                )
            window_document_probabilities = torch.softmax(document_logits, dim=-1)[:, 1]
            document_window_probabilities.extend(
                float(value) for value in window_document_probabilities.detach().cpu().tolist()
            )

            # Удаляем CLS из BIO-цепочки; SEP маскируется и не участвует в CRF.
            emissions = outputs.token_logits[:, 1:, :].float()
            content_lengths = (mask_batch.sum(dim=1) - 2).clamp_min(1)
            positions = torch.arange(emissions.shape[1], device=self.device).unsqueeze(0)
            content_mask = positions < content_lengths.unsqueeze(1)
            marginals = self.model.bio_crf.marginals(emissions, content_mask).cpu().numpy()

            for index, (start, end) in enumerate(batch_windows):
                window_token_count = end - start
                probability_sum[start:end] += marginals[index, :window_token_count]
                probability_counts[start:end] += 1

        if np.any(probability_counts == 0):
            raise RuntimeError("Некоторые токены не попали ни в одно окно.")

        probabilities = probability_sum / probability_counts[:, None]
        probabilities = probabilities / np.maximum(
            probabilities.sum(axis=1, keepdims=True), 1e-12
        )
        ai_probabilities = probabilities[:, 1] + probabilities[:, 2]
        document_ai_probability = (
            float(np.mean(document_window_probabilities))
            if document_window_probabilities else 0.0
        )
        return input_ids, offsets, ai_probabilities, windows, document_ai_probability

    @staticmethod
    def _make_spans(
        ai_probabilities: np.ndarray,
        offsets: list[tuple[int, int]],
        threshold: float,
        merge_gap: int,
        min_span_length: int,
    ) -> list[tuple[int, int]]:
        positive = ai_probabilities >= float(threshold)
        spans: list[tuple[int, int]] = []
        active_start: int | None = None
        active_end: int | None = None

        for index, flag in enumerate(positive):
            start, end = offsets[index]
            if end <= start:
                continue
            if flag:
                if active_start is None:
                    active_start, active_end = start, end
                else:
                    active_end = max(active_end or end, end)
            elif active_start is not None:
                spans.append((active_start, active_end or active_start))
                active_start = active_end = None

        if active_start is not None:
            spans.append((active_start, active_end or active_start))

        merged: list[tuple[int, int]] = []
        for start, end in spans:
            if merged and start - merged[-1][1] <= merge_gap:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))

        return [
            (start, end)
            for start, end in merged
            if end - start >= int(min_span_length)
        ]

    def analyze(self, text: str) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Текст письма пустой.")

        with self._inference_lock:
            (
                input_ids,
                offsets,
                ai_probabilities,
                windows,
                document_ai_probability,
            ) = self._predict_token_probabilities(text)

        spans = self._make_spans(
            ai_probabilities,
            offsets,
            self.threshold,
            self.merge_gap,
            self.min_span_length,
        )

        fragments: list[dict[str, Any]] = []
        for start, end in spans:
            selected = [
                (float(probability), max(0, min(token_end, end) - max(token_start, start)))
                for (token_start, token_end), probability in zip(offsets, ai_probabilities)
                if token_end > start and token_start < end and token_end > token_start
            ]
            weight_sum = sum(weight for _, weight in selected)
            mean_probability = (
                sum(probability * weight for probability, weight in selected) / weight_sum
                if weight_sum else 0.0
            )
            max_probability = max((probability for probability, _ in selected), default=0.0)
            fragments.append(
                {
                    "start": start,
                    "end": end,
                    "text": text[start:end],
                    "mean_ai_probability": round(float(mean_probability), 5),
                    "max_ai_probability": round(float(max_probability), 5),
                }
            )

        tokens: list[dict[str, Any]] = []
        uncertain_threshold = max(0.0, self.threshold - 0.15)
        for (start, end), probability in zip(offsets, ai_probabilities):
            if end <= start:
                continue
            if probability >= self.threshold:
                label = "ai"
            elif probability >= uncertain_threshold:
                label = "uncertain"
            else:
                label = "human"
            tokens.append(
                {
                    "start": start,
                    "end": end,
                    "text": text[start:end],
                    "probability": round(float(probability), 5),
                    "label": label,
                }
            )

        predicted_ai_characters = sum(end - start for start, end in spans)
        text_length = len(text)
        mean_probability = float(np.mean(ai_probabilities)) if len(ai_probabilities) else 0.0

        return {
            "available": True,
            "model": MODEL_DISPLAY_NAME,
            "threshold": self.threshold,
            "merge_gap_chars": self.merge_gap,
            "min_span_length_chars": self.min_span_length,
            "text_length": text_length,
            "token_count": len(input_ids),
            "window_count": len(windows),
            "mean_token_ai_probability": round(mean_probability, 5),
            "document_classification": {
                "available": True,
                "ai_probability": round(document_ai_probability, 5),
                "human_probability": round(1.0 - document_ai_probability, 5),
                "aggregation": "mean_softmax_probability_over_windows",
                "window_count": len(windows),
                "calibrated": False,
                "scope": "fully_human_vs_fully_ai_only",
                "mixed_document_note": (
                    "Документы с меткой mixed не участвовали в обучении document head. "
                    "Для смешанного текста это вспомогательная оценка, а не "
                    "калиброванная вероятность доли AI."
                ),
            },
            "predicted_ai_characters": predicted_ai_characters,
            "predicted_ai_character_fraction": round(
                predicted_ai_characters / max(text_length, 1), 5
            ),
            "has_ai_fragments": bool(fragments),
            "fragment_count": len(fragments),
            "fragments": fragments,
            "tokens": tokens,
            "content": text,
        }


def load_detector(artifact_dir: str | Path) -> TextDetector:
    """Публичная функция для вызова из FastAPI startup/lifespan."""
    return TextDetector.from_artifact_dir(artifact_dir)
