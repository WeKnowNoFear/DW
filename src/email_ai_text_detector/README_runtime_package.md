# Runtime-пакет текстового AI-детектора

Этот пакет используется FastAPI для инференса уже обученной Full Union модели.

- `model.py` — архитектура DANN mDeBERTa + BiGRU + BIO-CRF + auxiliary heads.
- `inference.py` — загрузка checkpoint, токенизация, окна, CRF marginals, P(AI), постобработка фрагментов и сбор JSON-результата.
- `content_extractor.py` — извлечение текстового содержимого из распарсенного письма.

Исследовательские ноутбуки, история экспериментов, конфигурации и подробный справочник метрик находятся в `ai_text_detector/README.md` (от корня проекта `DW/`).

Для воспроизведения выбранного режима инференса используются настройки из `models/DANNDeberta_BiGRU_CRF_SentenceAux_20261103_041351/best_postprocessing.json`: threshold `0.85`, merge gap `5` символов, minimum span length `20` символов.

Document head возвращает вспомогательную оценку Human vs AI по окнам. В обучении смешанные документы (`mixed`) не участвовали в loss этой головы, поэтому `document_classification.ai_probability` не является калиброванной вероятностью авторства смешанного письма.

HTML-детектор находится отдельно в `src/email_ai_html/`; этот пакет не изменяет его код или поведение.
