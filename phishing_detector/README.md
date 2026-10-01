# Phishing detector

Модуль проекта DW: письмо `.eml` → 21 признак → CatBoost → вероятность фишинга.

```text
.eml → email_parser → feature_extractor → phishing_model → phishing_probability ∈ [0, 1]
```

## Как пользоваться

```bash
pip install -e ".[dev]"        # из папки phishing_detector
```

```python
from phishing_extractor import parse_eml_file, extract_features
from phishing_extractor.phishing_model import load_model, predict_proba

model = load_model()                                   # models/phishing_model.joblib
features = extract_features(parse_eml_file("letter.eml"))
phishing_probability = predict_proba(model, features)  # 0.12 — норма, 0.93 — фишинг
```

Для байтов загруженного файла вместо `parse_eml_file` — `parse_eml(data)`.

## Структура

```text
src/phishing_extractor/
    email_parser.py       .eml → Email: отправитель, получатели, тема, текст, HTML, ссылки, вложения, картинки
    feature_extractor.py  Email → 21 признак (флаги 0/1)
    feature_schema.py     список признаков и их смысл
    phishing_model.py     load_model(), predict_proba()
    phishmmf.py           загрузчик нормальных писем PhishMMF (JSON → .eml)
scripts/
    download_phishing_pot.py   скачать фишинговые письма
    build_features.py          посчитать признаки всех писем → data/features/features.csv
    train_model.py             обучить, проверить и сохранить модель
models/phishing_model.joblib   обученная модель
tests/                         pytest
```

Переобучить модель: `python scripts/train_model.py` (таблица признаков уже в репозитории).
Пересчитать признаки: сначала `python scripts/download_phishing_pot.py`, потом `python scripts/build_features.py`.

## Данные

| Класс | Источник | Писем |
|---|---|---|
| норма | CEAS и SpamAssassin из PhishMMF (`data/raw/phishmmf`) | 1200 из ~6000 |
| норма | рассылки Apache 2017–2026 (в репозиторий не входят) | 361 |
| фишинг | сырые .eml [phishing_pot](https://github.com/rf-peixoto/phishing_pot) (скачиваются скриптом) | 2212 (скачано 3270 из 8614) |

Дубликаты убраны, выборка делится по кампаниям (тема без чисел и Re:), чтобы одна рассылка не попадала и в обучение, и в тест.

Не используются: готовые 228 признаков PhishMMF (их не связать с письмами и не посчитать для нового .eml),
datacon2023 (62% писем на китайском, у ~75% тема повторяется), JSON-версия phishing_pot (HTML вычищен, вложений нет).

## Признаки

Все признаки — флаги «да/нет». Подробно — в `feature_schema.py`.

- **Текст:** срочность, угрозы, «you've won / lottery» (в теме и в тексте); деньги и крипта; личные данные;
  просьба про аккаунт (verify your account, update your payment); пароль и коды; «click here»; «Dear customer»;
  обфускация (𝗟𝗔𝗦𝗧, «C o i n b a s e», смесь латиницы и кириллицы). Словари — английский + de/fr/pt/es.
- **Отправитель:** бесплатная почта у «организации», 3+ цифры в адресе.
- **Ссылки:** ведут на сайт отправителя / все на чужие сайты; сокращатели; зоны .xyz, .top…; бесплатный хостинг; домены «под бренд».

## Главный вывод

Первые модели (34 признака: длины, число ссылок, наличие HTML, картинки, HTTPS) давали AUC 0.99, но считали фишингом
обычные рассылки: LeetCode, Spotify, Coursera получали вероятность 1.0. Нормальные письма в данных — 2002–2008 годов,
фишинг — 2023-го, и модель учила «старое против нового»: HTTPS, длинные ссылки и HTML были только у фишинга.

Поэтому признаки отбирались заново: только смысл письма и устройство ссылок, без длины, года и вёрстки.
Критерий отбора — мои настоящие письма должны получать < 0.5, а на данных модель не должна гадать.

## Результаты

| Проверка | Результат |
|---|---|
| Тест (30% писем, деление по кампаниям) | AUC 0.913, точность 85.7% |
| 15 моих нормальных писем (рассылки, уведомления сервисов, письмо с кодом) | все < 0.5, максимум 0.31 |
| python-announce 2026, норма | 90% верно |
| HTML-рассылки 2002 (SpamAssassin hard_ham), норма | 89% верно |
| фишинг phishing_pot, не попавший в обучение | 61% пойман |

## Ограничения и дальше

- Ловит ~60% фишинга: без явных приёмов, на других языках или похожий на обычную рекламу — пропускает.
- Мало современных нормальных писем (рассылки, уведомления) — главное, чего не хватает данным.
- Русских слов в словарях нет: русского фишинга в данных нет.
- Дальше: больше нормальных писем, признаки SPF/DKIM, добавить `text_ai_probability` (Илья) и `image_ai_probability` (Света) и переобучить.
