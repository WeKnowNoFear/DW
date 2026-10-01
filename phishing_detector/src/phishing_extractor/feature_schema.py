"""Схема признаков: имя, группа и смысл каждого признака.

Все признаки — флаги 1/0. Порядок FEATURES — порядок столбцов, на которых обучается модель;
после любого изменения модель нужно переобучить.

Признаки отбирались по идеям из схемы PhishMMF так, чтобы не зависеть от года письма, его длины, вёрстки
и устройства датасета: длина текста и ссылок, число ссылок, наличие HTML, картинки и HTTPS отличали
«рассылку 2002 года» от «письма 2023 года», а не фишинг от нормального письма.
Позже добавятся text_ai_probability (модель Ильи) и image_ai_probability (модель Светы).
"""
from dataclasses import dataclass

GROUPS = ("text", "sender", "url")


@dataclass(frozen=True)
class Feature:
    name: str
    group: str
    description: str


FEATURES = [
    # text: тема и текст письма
    Feature("subject_urgent", "text", "срочность в теме: urgent, immediately, within 24 hours, last chance..."),
    Feature("subject_threat", "text", "угроза в теме: suspended, locked, unauthorized, unusual activity..."),
    Feature("subject_prize", "text", "выигрыш в теме: you've won, lottery, airdrop, claim your prize..."),
    Feature("text_urgent", "text", "срочность в теме или тексте"),
    Feature("text_threat", "text", "угроза в теме или тексте"),
    Feature("text_urgent_foreign", "text", "срочность или блокировка на немецком, французском, португальском, испанском"),
    Feature("text_money", "text", "деньги и крипта: credit card, bank account, wallet, USDT, seed phrase, $100..."),
    Feature("text_personal_data_request", "text", "личные данные: SSN, date of birth, passport..."),
    Feature("text_account_action", "text", "просьба про аккаунт: verify your account, update your payment, "
                                           "log in to your account (+ de/fr/pt/es); НЕ «confirm your subscription»"),
    Feature("text_credential_request", "text", "пароль и коды: password, seed phrase, enter your code (+ de/fr/pt/es); "
                                               "НЕ «verification code» — он есть в любом письме с кодом"),
    Feature("text_click_request", "text", "click here / below / the button, кроме «click here to unsubscribe»"),
    Feature("text_generic_greeting", "text", "безличное обращение: Dear customer, Dear user, Hello valued member..."),
    Feature("text_obfuscated", "text", "обфускация: «жирные» юникод-буквы, «C o i n b a s e», латиница и кириллица в одном слове"),
    # sender: отправитель
    Feature("sender_free_mail_org", "sender", "бесплатная почта (gmail...), а в имени — организация или бренд"),
    Feature("sender_address_digits", "sender", "в адресе отправителя 3+ цифры: prestonconstance587@..."),
    # url: http(s)-ссылки
    Feature("url_to_sender_domain", "url", "есть ссылка на сайт отправителя или на сервис рассылок (Mailchimp, ConvertKit...)"),
    Feature("url_only_foreign_domains", "url", "все ссылки ведут на чужие сайты — не отправителя и не сервис рассылок"),
    Feature("url_shortener", "url", "сокращатель ссылок: bit.ly, tinyurl..."),
    Feature("url_suspicious_tld", "url", "зона, популярная у фишинга: .tk, .xyz, .top..."),
    Feature("url_free_hosting", "url", "бесплатный хостинг или конструктор: firebaseapp, weebly, workers.dev..."),
    Feature("url_brand_lookalike", "url", "домен «под бренд»: paypal-secure.xyz, microsoft-login.com..."),
]

FEATURE_NAMES = [f.name for f in FEATURES]
