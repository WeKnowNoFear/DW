# AI-generated text detector — структура проекта и справочник метрик

Документ описывает исследовательскую часть детектора AI-текста: ноутбуки, конфигурации экспериментов, сохранённые
результаты и актуальную модель, подключённую к API.

## 1. Как устроена часть проекта

В проекте есть два связанных, но разных каталога:

| Путь от корня `DW/`                                         | Назначение                                                                                                        |
|-------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|
| `ai_text_detector/`                                         | Исследовательская часть: обучающие ноутбуки, подготовка данных, конфигурации, результаты экспериментов и метрики. |
| `src/email_ai_text_detector/`                               | Рабочая Python-реализация текстовой модели, которая вызывается FastAPI для анализа письма.                        |
| `models/DANNDeberta_BiGRU_CRF_SentenceAux_20261103_041351/` | Артефакты выбранной модели: токенизатор, конфигурация и веса.                                                     |
| `api.py`                                                    | API, которое вызывает текстовый и HTML-детекторы.                                                                 |

**Важно:** `ai_text_detector` и `email_ai_text_detector` — не дубли. Первый каталог нужен для экспериментов и
исследований, второй — для запуска инференса в приложении.

## 2. Основные ноутбуки и скрипты

### `src/Llmtrace_detection/`

| Файл                                                       | Для чего нужен                                                                                                                                                                                                                                                                        | Статус                                                                 |
|------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------|
| `DANNDEberta_BIGru_CRF_sentence_aux + heterogeneous.ipynb` | Основной ноутбук обучения актуальной Full Union модели. Загружает LLMTrace и Heterogeneous AI Spans, готовит оконные записи, обучает DANN mDeBERTa + BiGRU + BIO-CRF с дополнительными головами, выбирает checkpoint и параметры постобработки, сохраняет метрики и артефакты модели. | **Основной источник обучения актуальной модели.**                      |
| `detecotor-interactive.ipynb`                              | Интерактивный инференс: загрузка модели, разбиение длинного текста на окна, получение CRF marginals, подсветка токенов и повторная разметка при изменении порога без повторного инференса.                                                                                            | Ноутбук для ручной проверки и визуализации; не является серверным API. |
| `DANNDeberta_detection_prototype_ver_1.ipynb`              | Ранний прототип экспериментов по детекции.                                                                                                                                                                                                                                            | Устаревший прототип; не использовать как описание актуальной модели.   |

### Другие исследовательские каталоги

| Путь                                                   | Содержание                                                                                                                                                                      |
|--------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `src/Llmtrace_clasification/DANNDebrta_llmtrace.ipynb` | Более ранняя задача классификации целого текста на Human / AI для LLMTrace. Это не токенная разметка AI-фрагментов.                                                             |
| `src/semeval_task8A/`                                  | Скрипты и ноутбук для экспериментов на SemEval 2024 Task 8 Subtask A: baseline, DeBERTa, анализ датасета, анализ ошибок и подбор порога. Это отдельная классификационная ветка. |
| `src/threshold_scan.py`                                | Скрипт сканирования порогов из более ранней экспериментальной части. Для финальной span-модели ориентироваться на артефакты рядом с Full Union экспериментом.                   |
| `data/analyze.py`                                      | Анализ файла SemEval, находящегося в `data/`.                                                                                                                                   |
| `data/semeval_task8_A.parquet`                         | Parquet-файл SemEval Task 8A, включённый в архив. Он относится к отдельной классификационной ветке и не является объединённым обучающим набором финальной Full Union модели.    |

## 3. Актуальная модель: Full Union

Актуальный эксперимент находится в:

```text
ai_text_detector/results_DANNDeberta_llmtrace_detection/
└── exp_DANNDEberta_BIGru_CRF_sentence_aux + heterogeneous/
```

Название эксперимента:

```text
bigru_crf_sentence_aux_llmtrace_heterogeneous_full_union_window384_overlap96
```

Архитектура:

1. `microsoft/mdeberta-v3-base` — контекстный энкодер.
2. DANN-доменная голова с Gradient Reversal — доменная/генераторная вспомогательная задача.
3. Двунаправленный BiGRU — последовательная обработка токенов.
4. BIO-CRF — основная последовательная разметка `O`, `B-AI`, `I-AI`.
5. SentenceAux — вспомогательная классификация предложений Human / AI.
6. Document head — вспомогательная классификация окон документа Human / AI.

Параметры выбранного эксперимента:

| Параметр                  |                               Значение |
|---------------------------|---------------------------------------:|
| Encoder                   |           `microsoft/mdeberta-v3-base` |
| Максимальная длина окна   |                             384 токена |
| Контентных токенов в окне |                                    382 |
| Перекрытие соседних окон  |                             96 токенов |
| Шаг окна                  |                            286 токенов |
| BiGRU                     | 2 слоя, hidden size 256, bidirectional |
| BiGRU dropout             |                                    0.1 |
| Число DANN-доменов        |                                     43 |
| Batch size                |                                      8 |
| Gradient accumulation     |            2 (effective batch size 16) |
| Число эпох                |                                      3 |
| Всего optimizer steps     |                                 26 523 |
| Выбранный checkpoint      |                           `step-20000` |
| Seed                      |                                     42 |

### Обучающие данные Full Union

По `dataset_provenance.json` и `base_config.json` в обучении использовались:

| Источник               | Train-документы |  Train-окна |
|------------------------|----------------:|------------:|
| LLMTrace               |          54 311 |     102 108 |
| Heterogeneous AI Spans |           7 018 |      39 333 |
| **Всего**              |      **61 329** | **141 441** |

Для LLMTrace использовались `train.parquet` и `val.parquet` из набора `llmtrace-detection`; test-набор применялся для
итоговой оценки.

Для Heterogeneous использовался репозиторий `open-text-detector/heterogeneous-ai-spans`, revision `c8a59b1`, config
`all` (v1.4.0 formatting-corrected release). В `dataset_provenance.json` указаны 7 018 train-документов, 594
validation-документа и 1 188 test-документов.

Политика обучения — конкатенация всех подготовленных окон из двух train-разбиений. Каждое подготовленное окно
используется один раз за эпоху; данные не заменяются выборкой с возвращением и источник не балансируется дополнительным
ресэмплингом.

**Роль validation-разбиений различается:**

- LLMTrace validation использовался для выбора checkpoint, порога и постобработки.
- Heterogeneous validation использовался только как диагностическая внешняя выборка и не участвовал в выборе checkpoint
  или порога.

Это явно зафиксировано в `validation_selection_policy.json`.

## 4. Где лежат артефакты финального эксперимента

В каталоге `exp_DANNDEberta_BIGru_CRF_sentence_aux + heterogeneous/`:

| Файл / каталог                                                       | Назначение                                                                                                                                                                                 |
|----------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `base_config.json`                                                   | Базовая конфигурация запуска: архитектура, параметры обучения, окна, веса вспомогательных loss, состав Full Union.                                                                         |
| `best_model_config.json`                                             | Итоговая конфигурация выбранного эксперимента, шаг выбранного checkpoint и operating point на validation.                                                                                  |
| `best_validation_score.json`                                         | Краткая запись лучшего validation score, имени эксперимента и шага checkpoint.                                                                                                             |
| `best_postprocessing.json`                                           | Подобранные на LLMTrace validation порог и параметры объединения/фильтрации AI-фрагментов. Для инференса это основной источник настроек постобработки.                                     |
| `validation_selection_policy.json`                                   | Фиксирует, какие выборки разрешено было использовать для выбора модели, порога и постобработки.                                                                                            |
| `validation_metrics_by_source.json`                                  | Validation-метрики отдельно для LLMTrace и Heterogeneous. Heterogeneous здесь диагностический.                                                                                             |
| `dataset_provenance.json`                                            | Источники данных, revision Heterogeneous, количество документов и политика использования источников.                                                                                       |
| `generator2id.json`                                                  | Отображение идентификаторов доменов/генераторов для DANN-головы. Это не карта BIO-меток.                                                                                                   |
| `experiments_summary.json` / `.csv`                                  | Краткая сводка по экспериментам/запускам. В Full Union сводка содержит выбранный эксперимент.                                                                                              |
| `postprocessing_grid_search.json` / `.csv`                           | Результаты перебора порога и параметров постобработки на validation. JSON содержит подробные результаты, CSV удобен для просмотра таблицей.                                                |
| `test_metrics.json`                                                  | Сводный файл с результатами итоговой оценки: ссылка на предыдущий baseline, новый Full Union на LLMTrace и новый Full Union на Heterogeneous.                                              |
| `test_metrics_llmtrace.json`                                         | Подробные метрики Full Union на LLMTrace test.                                                                                                                                             |
| `test_metrics_llmtrace_fixed_threshold_085.json`                     | Отдельно сохранённая оценка на LLMTrace test при фиксированном пороге 0.85. В данном артефакте значения совпадают с выбранным operating point, поскольку выбранный порог также равен 0.85. |
| `test_metrics_heterogeneous.json`                                    | Подробная оценка на test-разбиении Heterogeneous AI Spans.                                                                                                                                 |
| `test_metrics_source_comparison.csv`                                 | Компактное сравнение итоговых результатов по источникам LLMTrace и Heterogeneous.                                                                                                          |
| `experiments/`                                                       | История обучения, summary/config конкретного запуска, сравнение checkpoint и подробные validation-результаты на разных шагах.                                                              |
| `experiments/.../checkpoint_validation/step-*/`                      | `validation_metrics.json` и `threshold_scan.json` для соответствующего шага обучения. Позволяют проследить динамику и выбор checkpoint.                                                    |
| `experiments/.../training_history.json`                              | История обучения по шагам/эпохам.                                                                                                                                                          |
| `experiments/.../training_summary.json`                              | Сводные сведения о запуске обучения.                                                                                                                                                       |
| `experiments/.../checkpoint_comparison.json`                         | История сравнения checkpoint по validation score.                                                                                                                                          |
| `experiments/.../experiment_config.json` / `experiment_summary.json` | Конфигурация и краткая сводка именно этого Full Union запуска.                                                                                                                             |

## 5. Какие метрики что означают

Основные метрики финальной span-модели считаются **на уровне символов и границ AI-фрагментов**, а не как обычная
accuracy классификации всего документа.

| Поле в JSON                                       | Смысл                                                                                                                                                                                                                            |
|---------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `mixed_ai_char_precision_macro`                   | Precision на уровне символов в документах с меткой `mixed`; усреднение macro по документам. Показывает, какая доля предсказанных AI-символов действительно попала в размеченные AI-интервалы.                                    |
| `mixed_ai_char_recall_macro`                      | Recall на уровне символов для AI-интервалов в `mixed` документах; macro по документам. Показывает, какую часть размеченных AI-символов удалось найти.                                                                            |
| `mixed_ai_char_f1_macro`                          | F1 по символам для `mixed` документов; macro по документам. Основная метрика полноты/точности локализации AI-текста внутри смешанного документа.                                                                                 |
| `mixed_boundary_precision_macro`                  | Precision определения границ AI-фрагментов на специальных `boundary_eligible` mixed-документах.                                                                                                                                  |
| `mixed_boundary_recall_macro`                     | Recall определения границ AI-фрагментов на тех же документах.                                                                                                                                                                    |
| `mixed_boundary_f1_macro`                         | F1 определения границ AI-фрагментов. При расчёте используется допуск 40 символов (`boundary_tolerance_chars=40`). Метрика считается не на всех mixed-документах, а только на `boundary_eligible` подмножестве.                   |
| `clean_ai_char_precision_macro`                   | Macro precision на уровне символов для документов, целиком размеченных как AI.                                                                                                                                                   |
| `clean_ai_char_recall_macro`                      | Macro recall на уровне символов для полностью AI-документов. Показывает, какая доля текста в чисто AI-документах помечается как AI.                                                                                              |
| `clean_ai_char_f1_macro`                          | Macro F1 на уровне символов для полностью AI-документов.                                                                                                                                                                         |
| `human_false_positive_document_rate`              | Доля Human-документов, в которых модель ошибочно нашла хотя бы один AI-фрагмент. Это метрика ложных срабатываний **по документам**, а не доля ошибочно размеченных символов.                                                     |
| `human_predicted_ai_char_fraction`                | Доля символов во всех Human-документах, которые модель пометила как AI. Это символьная мера ложных срабатываний на Human-тексте.                                                                                                 |
| `selection_score`                                 | Составной score для выбора checkpoint/порога на validation; это не accuracy и не вероятность. Формула: `0.60 * mixed_boundary_F1 + 0.20 * mixed_ai_char_F1 + 0.10 * clean_AI_char_recall + 0.10 * (1 - human_document_FP_rate)`. |
| `n_documents`, `n_human`, `n_clean_ai`, `n_mixed` | Количество документов в оценке и количество документов каждого типа.                                                                                                                                                             |
| `n_boundary_eligible_mixed`                       | Сколько `mixed` документов прошло условия пригодности для оценки границ. Именно это число является знаменателем для интерпретации boundary-метрик, а не `n_mixed`.                                                               |
| `by_language`                                     | Те же основные метрики, рассчитанные отдельно по языкам, присутствующим в разбиении.                                                                                                                                             |

Символьные метрики сравнивают пересечение предсказанных и эталонных AI-интервалов. Для boundary-метрик используются
эталонные и предсказанные границы с допуском 40 символов. Поэтому `mixed_ai_char_f1_macro` и `mixed_boundary_f1_macro`
измеряют разные аспекты качества: совпадение областей текста и точность локализации начала/конца фрагментов.

### Какой порог использован

В итоговом артефакте `best_postprocessing.json` выбран:

| Параметр                                            |      Значение |
|-----------------------------------------------------|--------------:|
| Порог AI                                            |        `0.85` |
| Объединять соседние фрагменты, если зазор не больше |  `5` символов |
| Минимальная длина сохраняемого фрагмента            | `20` символов |

Вероятность AI для токена определяется как сумма CRF marginal probabilities `P(B-AI) + P(I-AI)`. Затем применяется
порог, а близкие фрагменты объединяются и короткие отбрасываются.

**Небольшое, но важное расхождение конфигураций:** в `base_config.json` и в выбранном operating point из
`best_model_config.json` базовое значение `postprocess_min_span_length` равно 30 символам. Однако отдельный grid search
после выбора checkpoint нашёл и записал в `best_postprocessing.json` минимум 20 символов. В `test_metrics_llmtrace.json`
и `test_metrics_heterogeneous.json` явно указано `min_span_length_chars=20`. Для воспроизведения итоговых test-метрик и
текущего инференса нужно использовать именно `best_postprocessing.json` (20 символов, gap 5, threshold 0.85), а не
исходное значение из `base_config.json`.

## 6. Итоговые метрики выбранной модели

### LLMTrace test

Файл: `test_metrics_llmtrace.json`.

| Показатель                                 |                     Значение |
|--------------------------------------------|-----------------------------:|
| Порог                                      |                         0.85 |
| Всего документов                           |                       13 585 |
| Human / clean AI / mixed                   |        5 269 / 3 603 / 4 713 |
| Mixed boundary-eligible                    |                        2 225 |
| Mixed AI character precision / recall / F1 | 0.7965 / 0.8363 / **0.7962** |
| Mixed boundary precision / recall / F1     | 0.6914 / 0.6895 / **0.6705** |
| Clean AI character precision / recall / F1 | 0.9772 / 0.9067 / **0.9314** |
| Human false-positive document rate         |          **0.4331 (43.31%)** |
| Human predicted AI character fraction      |               0.0884 (8.84%) |

Это основная итоговая оценка локализации на LLMTrace test для выбранного Full Union checkpoint и выбранных параметров
постобработки. Важный недостаток — заметная доля Human-документов содержит хотя бы один ложноположительный AI-фрагмент:
43.31% по `human_false_positive_document_rate`.

### Heterogeneous AI Spans test

Файл: `test_metrics_heterogeneous.json`.

| Показатель                                 |                     Значение |
|--------------------------------------------|-----------------------------:|
| Порог                                      |                         0.85 |
| Всего документов                           |                        1 188 |
| Human / mixed / clean AI                   |                594 / 594 / 0 |
| Mixed boundary-eligible                    |                       **28** |
| Mixed AI character precision / recall / F1 | 0.9568 / 0.9589 / **0.9535** |
| Mixed boundary precision / recall / F1     | 0.5030 / 0.6071 / **0.5381** |
| Human false-positive document rate         |              0.2677 (26.77%) |
| Human predicted AI character fraction      |               0.0254 (2.54%) |

Эту оценку нельзя напрямую ставить рядом с LLMTrace как доказательство превосходства на новом домене: в Heterogeneous
test нет clean AI-документов, а boundary-метрики рассчитаны лишь на 28 из 594 mixed-документов. В
`dataset_provenance.json` отдельно отмечено, что человеческие интервалы/контроли описываются происхождением построения
датасета; их не следует автоматически трактовать как независимо подтверждённое авторство каждого символа.

### Validation для выбора модели

`best_validation_score.json` и `best_model_config.json` содержат результат выбора checkpoint:

- checkpoint: `step-20000`;
- validation source: LLMTrace;
- threshold: `0.85`;
- `selection_score`: `0.7187138`.

В `best_model_config.json` operating point относится к конфигурации checkpoint-selection (с исходным минимальным span
30): mixed AI-char F1 ≈ `0.8009`, mixed boundary F1 ≈ `0.6756`, clean AI recall ≈ `0.9056`, Human document FP rate ≈
`0.3736`.

Затем `best_postprocessing.json` фиксирует отдельный результат подбора параметров постобработки на той же LLMTrace
validation: threshold `0.85`, merge gap `5`, min span `20`, selection score `0.7189582`. Его validation-метрики: mixed
AI-char F1 ≈ `0.8040`, mixed boundary F1 ≈ `0.6756`, clean AI recall ≈ `0.9060`, Human document FP rate ≈ `0.3780`.

Иными словами, `best_validation_score` отвечает на вопрос **какой checkpoint выбран**, а `best_postprocessing` — **какие
настройки порога и фильтрации фрагментов были выбраны для этого checkpoint**.

## 7. Исторические эксперименты и их метрики

Каталог `results_DANNDeberta_llmtrace_detection/` содержит не только финальный Full Union, но и предыдущие этапы
разработки. Их метрики не надо смешивать с метриками актуального checkpoint.

| Каталог эксперимента                                      | Что проверялось                                                                           | Основные файлы                                                                             |
|-----------------------------------------------------------|-------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------|
| `baseline_exp/`                                           | Ранний baseline токенной детекции с более коротким окном и ограниченным числом шагов.     | `base_config.json`, `best_model_config.json`, `test_metrics.json`, `experiments_summary.*` |
| `exp_with_window_parmetrs/`                               | Сравнение вариантов длины/перекрытия окон.                                                | `experiments_summary.*`, `best_model_config.json`, `test_metrics.json`                     |
| `exp_with_model_parametrs/`                               | Эксперименты с параметрами архитектуры/обучения.                                          | `experiments_summary.*`, `best_model_config.json`, `test_metrics.json`                     |
| `exp_with_postobrabotka/`                                 | Подбор постобработки выделенных фрагментов.                                               | `postprocessing_grid_search.*`, `best_postprocessing.json`, `test_metrics.json`            |
| `exp_DANNDEberta_BIGru_CRF/`                              | Архитектура BiGRU + CRF без SentenceAux.                                                  | `best_model_config.json`, `best_postprocessing.json`, `test_metrics.json`, `experiments/`  |
| `exp_DANNDEberta_BIGru_CRF_sentence_aux/`                 | LLMTrace-only версия с BiGRU + CRF + SentenceAux, до добавления Heterogeneous в обучение. | `best_model_config.json`, `best_postprocessing.json`, `test_metrics.json`, `experiments/`  |
| `exp_DANNDEberta_BIGru_CRF_sentence_aux + heterogeneous/` | Full Union: LLMTrace + Heterogeneous. Это актуальная модель.                              | Файлы и пояснения из разделов 3–6 этого документа.                                         |

У папок экспериментов есть общие имена файлов, но они относятся к разным конфигурациям и запускам. При сравнении всегда
учитывайте полный путь к файлу, имя выбранного эксперимента, checkpoint, threshold, postprocessing и тестовый источник.

### Что означают типовые файлы в исторических экспериментах

- `base_config.json` — параметры запуска/гиперпараметры.
- `best_model_config.json` — выбранный запуск и checkpoint, его параметры и validation operating point.
- `best_validation_score.json` — лучший score и шаг checkpoint.
- `best_postprocessing.json` — выбранные threshold, merge gap, min span.
- `experiments_summary.json` / `.csv` — сравнение экспериментальных конфигураций.
- `test_metrics.json` — финальная оценка конкретного эксперимента на указанном тестовом наборе.
- `threshold_scan.json` — метрики при различных порогах и, иногда, Viterbi-вариант без вероятностного порога.
- `validation_metrics.json` — лучший validation operating point для конкретной проверки.
- `training_history.json` / `training_summary.json` — динамика и сводка обучения.

## 8. Ранние эксперименты классификации целого текста — отдельная задача

Эти результаты относятся к классификации документа/текста Human vs AI и **не измеряют качество нахождения границ
отдельных AI-фрагментов**.

### `results_DANNDeberta_llmtrace_classification/`

Содержит ранние mDeBERTa-классификаторы на LLMTrace:

- `DANNDeberta_with_GRL_best_model/` — вариант с Gradient Reversal / domain weight 0.5;
- `DANNDeberta_with_no_GRL/` — вариант без GRL / domain weight 0.0.

В `DANNdeberta_metrics.json` или `DANNDeberts_metrics.json` находятся параметры и метрики бинарной классификации;
`logs.txt` — ход обучения; `treshold_scan_dev.txt` и `treshold_scan_test.txt` — сканирование threshold соответственно на
dev и test. Для этих файлов характерны метрики классификации целого примера: ROC-AUC, MCC и результаты при выбранном
threshold. Они не эквивалентны `mixed_ai_char_f1_macro` или `mixed_boundary_f1_macro` из токенной задачи.

### `results_deberta_semeval_8A/`

Содержит ранние классификационные эксперименты на SemEval 2024 Task 8 Subtask A:

- `baseline_TF-IDF+LogisticRegresion/baseline_metrics.json` — TF-IDF + Logistic Regression baseline;
- `deberta/full_run_base/deberta_full_base_metrics.json` — полный DeBERTa baseline;
- `deberta/20k_base/` — эксперименты с 20k обучающих примеров, в том числе разные max length, threshold analysis и error
  analysis;
- `deberta/5k_base/` — диагностический запуск на 5k;
- `deberta/DANNDeberta_best_model/DANNDeberta_metrics.json` — отдельный DANN DeBERTa классификатор;
- `dataset_result_analys/` — ранее сохранённые результаты анализа этого датасета.

Поля `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `matthews_corrcoef` в этих отчётах относятся к бинарной
классификации целого текста. Они не должны сравниваться напрямую с символьными и boundary-метриками Full Union.

## 9. Как связана исследовательская модель с API

В рабочем приложении используется следующая часть проекта:

```text
src/email_ai_text_detector/
├── model.py
├── inference.py
├── content_extractor.py
└── __init__.py
```

- `model.py` — определение архитектуры модели, CRF и DANN/BiGRU-голов.
- `inference.py` — загрузка артефакта, токенизация, создание окон, вычисление CRF marginals, объединение окон,
  вычисление вероятностей и формирование AI-фрагментов.
- `content_extractor.py` — извлечение текстового содержимого письма для передачи детектору.

Артефакт для API находится в:

```text
models/DANNDeberta_BiGRU_CRF_SentenceAux_20261103_041351/
├── best_model/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer_config.json
│   ├── tokenizer.json
│   ├── generator2id.json
│   └── checkpoint_meta.json
├── best_model_config.json
├── best_postprocessing.json
└── validation_selection_policy.json
```

В API модель возвращает несколько самостоятельных показателей:

- токенные `P(AI)` — `P(B-AI) + P(I-AI)`;
- `mean_token_ai_probability` — среднее P (AI) по токенам;
- `predicted_ai_character_fraction` — доля символов, вошедших в выделенные AI-фрагменты;
- `fragments` — текст, символьные границы и вероятности найденных фрагментов;
- `document_classification.ai_probability` — средняя по окнам softmax-вероятность AI от вспомогательной document head.

**Document head не является калиброванной вероятностью авторства письма.** На обучении она получала метки `human=0`,
`ai=1`, а `mixed=-100` исключался из её loss. Поэтому для смешанного письма это дополнительный сигнал, а не оценка
процента AI-текста. Не следует смешивать её с токенной вероятностью или использовать как замену span-метрикам.

Текущий runtime выбирает настройки порога/постобработки из `best_postprocessing.json`: threshold 0.85, merge gap 5,
minimum span 20.

HTML-детектор расположен отдельно в `src/email_ai_html/` и использует `models/ai_html_full.joblib`; его метрики и логика
не относятся к этому текстовому детектору.

## 10. С чего начинать при чтении результатов

Для актуальной модели используйте такой порядок:

1. `best_model_config.json` — узнать, какой checkpoint выбран и на каком validation источнике.
2. `best_postprocessing.json` — узнать рабочий threshold и фильтрацию фрагментов.
3. `validation_selection_policy.json` — проверить, какие разбиения использовались для выбора.
4. `test_metrics_llmtrace.json` — основная оценка на LLMTrace test.
5. `test_metrics_heterogeneous.json` — внешняя диагностическая оценка на Heterogeneous test с учётом малой
   boundary-eligible подвыборки.
6. `test_metrics_source_comparison.csv` — компактно сопоставить два источника.
7. `experiments/` — вернуться к динамике обучения и сравнению checkpoint, если нужно объяснить, почему выбран
   step-20000.

Файлы из `results_DANNDeberta_llmtrace_classification/` и `results_deberta_semeval_8A/` читать отдельно: это более
ранние эксперименты классификации целого текста, а не актуальная задача сегментации AI-фрагментов.

---


