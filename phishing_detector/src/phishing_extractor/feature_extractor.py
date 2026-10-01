"""Признаки фишинга из разобранного письма.

    features = extract_features(email)   # {имя: 0.0 или 1.0} в порядке FEATURE_NAMES
    vector = to_vector(features)         # [float, ...] для модели
    grouped = group_features(features)   # {"text_features": {...}, "sender_features": {...}, "url_features": {...}}

Состав и смысл признаков — в feature_schema.py. Словари английские, немецкие, французские, португальские
и испанские. Русских слов нет: русского фишинга в обучающих данных нет, и они давали бы только ложные тревоги.
"""
import re
import unicodedata
from urllib.parse import urlsplit

from .feature_schema import FEATURE_NAMES, FEATURES, GROUPS
from .models import Email


def _words(*phrases: str) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(phrases) + r")\b", re.IGNORECASE)


URGENT = _words(
    "urgent", "immediately", "as soon as possible", "act now", r"within \d+ (?:hours?|days?)",
    r"expires? (?:today|soon)", "last chance", r"final (?:notice|warning|reminder)", "right away",
)
THREAT = _words(
    r"suspend(?:ed|ion)?", "locked", r"(?:has|have) been (?:blocked|restricted|limited)", r"deactivat\w*",
    r"terminat\w*", r"unauthori[sz]ed", r"unusual (?:sign[- ]?in )?activity", "compromised", "legal action",
    r"penalt\w*", r"will be (?:deleted|closed|suspended|lost|removed)", "permanently deleted",
)
PRIZE = _words(
    r"you(?:'ve| have)? won", "winner", "lottery", "jackpot", "airdrop", r"(?:you(?:'ve| have) been|were) selected",
    r"claim (?:your|the) (?:prize|reward|bonus|gift|tokens?|refund|funds)", r"free (?:gift|money|iphone)", "beneficiary",
)
MONEY = _words(
    "credit card", r"card (?:number|details)", "cvv", "bank account", "wire transfer", "bitcoin", "btc", "usdt",
    r"crypto(?:currency|currencies)?", "wallet",  # не «cryptography» "seed phrase", "recovery phrase", "iban", "refund", r"\$\s?\d[\d,.]*",
)
PERSONAL = _words("social security", "ssn", "date of birth", "passport", r"driver'?s licen[cs]e", "mother'?s maiden")
ACCOUNT_ACTION = _words(  # без «update your profile» — это подвал любой рассылки
    r"(?:verify|confirm|validate|update|unlock|reactivate|secure) your (?:account|identity|payment|billing|"
    r"information|details|card|wallet|password)",
    r"(?:log|sign) ?in to (?:your )?(?:account|verify|confirm|continue)", r"restore (?:your )?access",
    r"claim (?:your|now)", r"update (?:your )?payment", r"avoid (?:suspension|deactivation|closure)",
)
CREDENTIAL = _words(
    "password", "passcode", "seed phrase", "recovery phrase", "private key",
    r"(?:enter|provide|send|confirm|update) (?:your |the )?(?:password|pin|code|otp|login details|credentials)",
)
CLICK = re.compile(r"\bclick (?:here|below|the (?:link|button))\b(?![^.\n]{0,25}unsubscribe)", re.IGNORECASE)
GENERIC_GREETING = re.compile(
    r"\b(?:dear|hello|hi|greetings)\s*,?\s+(?:valued\s+)?(?:customer|user|member|client|account ?holder|sir|madam|"
    r"friend|subscriber|beneficiary)\b", re.IGNORECASE)
FOREIGN_URGENT = _words(
    "sofort", "dringend", "gesperrt", "immédiatement", "suspendu", "imediatamente", r"bloquead[oa]",
    "inmediatamente", r"suspendid[oa]",
)
FOREIGN_ACTION = _words(
    "bestätigen sie", "verifizieren sie", "klicken sie", "ihr konto", "confirmez", "vérifiez", "cliquez",
    "votre compte", "confirme", "verifique", "clique aqui", "sua conta", "haga clic", "su cuenta",
)
FOREIGN_CREDENTIAL = _words("passwort", "kennwort", "mot de passe", "senha", "contraseña")
ORG_WORDS = _words(
    "bank", "support", "service", "security", "team", "account", "official", "customer", "admin", "help ?desk",
    "billing", "department", "notification", "verification",
)

FREE_MAIL_DOMAINS = frozenset({
    "gmail.com", "googlemail.com", "yahoo.com", "ymail.com", "hotmail.com", "outlook.com", "live.com",
    "msn.com", "aol.com", "icloud.com", "me.com", "mail.com", "gmx.com", "gmx.net", "gmx.de",
    "proton.me", "protonmail.com", "zoho.com", "yandex.com", "yandex.ru", "mail.ru",
})
BRANDS = (
    "paypal", "microsoft", "office 365", "office365", "outlook", "apple", "icloud", "amazon", "netflix",
    "facebook", "instagram", "whatsapp", "google", "gmail", "linkedin", "dhl", "fedex", "ups", "usps",
    "docusign", "dropbox", "adobe", "wells fargo", "chase", "bank of america", "citibank", "hsbc",
    "coinbase", "binance", "metamask", "ledger",
)
URL_SHORTENERS = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly",
    "shorturl.at", "rb.gy", "t.ly", "tiny.cc", "s.id", "v.gd", "bl.ink",
})
SUSPICIOUS_TLDS = frozenset({
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "icu", "buzz", "click", "link", "zip", "mov", "rest", "cam",
})
FREE_HOSTING = (
    "firebaseapp.com", "web.app", "weebly.com", "wixsite.com", "000webhostapp.com", "blogspot.com",
    "sites.google.com", "forms.gle", "docs.google.com", "workers.dev", "pages.dev", "r2.dev", "glitch.me", "ipfs",
    "netlify.app", "vercel.app", "github.io", "herokuapp.com", "azurewebsites.net", "storage.googleapis.com",
    "s3.amazonaws.com", "firebasestorage", "typeform.com", "jotform.com",
)
MAIL_SERVICES = (  # сервисы рассылок: их ссылки считаются «своими» для отправителя рассылки
    "convertkit", "list-manage.com", "mailchimp", "mcusercontent", "sendgrid.net", "mailgun", "hubspot",
    "hs-sites", "klaviyo", "klclick", "substack", "beehiiv", "sendibt", "brevo", "rs6.net", "createsend",
    "exacttarget", "customer.io", "mandrillapp", "sparkpost", "mailjet", "constantcontact", "awstrack.me",
    "postmarkapp", "intercom", "salesforce", "marketo", "mlsend", "mailerlite",
)


def extract_features(email: Email) -> dict[str, float]:
    subject, body = email.subject, email.body_text
    text = f"{subject}\n{body}"
    name = email.sender.name if email.sender else ""
    address = email.sender.address if email.sender else ""
    sender_site = _site(address.rpartition("@")[2])
    hosts = [parts.hostname or "" for parts in map(_split, email.urls) if parts is not None]
    foreign = [h for h in hosts if _site(h) != sender_site and not any(s in h for s in MAIL_SERVICES)]

    features = {
        "subject_urgent": URGENT.search(subject),
        "subject_threat": THREAT.search(subject),
        "subject_prize": PRIZE.search(subject),
        "text_urgent": URGENT.search(text),
        "text_threat": THREAT.search(text),
        "text_urgent_foreign": FOREIGN_URGENT.search(text),
        "text_money": MONEY.search(text),
        "text_personal_data_request": PERSONAL.search(text),
        "text_account_action": ACCOUNT_ACTION.search(text) or FOREIGN_ACTION.search(text),
        "text_credential_request": CREDENTIAL.search(text) or FOREIGN_CREDENTIAL.search(text),
        "text_click_request": CLICK.search(text),
        "text_generic_greeting": GENERIC_GREETING.search(body[:500]),
        "text_obfuscated": _obfuscated(text),
        "sender_free_mail_org": address.rpartition("@")[2] in FREE_MAIL_DOMAINS and (
            ORG_WORDS.search(name) or any(re.search(rf"\b{re.escape(b)}\b", name, re.I) for b in BRANDS)),
        "sender_address_digits": len(re.findall(r"\d", address.partition("@")[0])) >= 3,
        "url_to_sender_domain": sender_site and len(foreign) < len(hosts),
        "url_only_foreign_domains": hosts and sender_site and len(foreign) == len(hosts),
        "url_shortener": any(h.removeprefix("www.") in URL_SHORTENERS for h in hosts),
        "url_suspicious_tld": any(h.rpartition(".")[2] in SUSPICIOUS_TLDS for h in hosts),
        "url_free_hosting": any(f in h for h in hosts for f in FREE_HOSTING),
        "url_brand_lookalike": any(_brand_lookalike(h) for h in hosts),
    }
    return {name: float(bool(features[name])) for name in FEATURE_NAMES}


def to_vector(features: dict[str, float]) -> list[float]:
    return [features[name] for name in FEATURE_NAMES]


def group_features(features: dict[str, float]) -> dict[str, dict[str, float]]:
    """Признаки по группам — формат, о котором договорилась команда."""
    grouped = {f"{g}_features": {} for g in GROUPS}
    for f in FEATURES:
        grouped[f"{f.group}_features"][f.name] = features[f.name]
    return grouped


def _split(url: str):
    try:
        return urlsplit(url)
    except ValueError:  # например, битый IPv6 в квадратных скобках
        return None


def _site(host: str) -> str:
    """Две последние части домена: mail.paypal.com → paypal.com."""
    parts = host.lower().strip(".").split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else ""


def _brand_lookalike(host: str) -> bool:
    """Бренд — отдельное слово в домене, но сайт не бренда: paypal-secure.xyz, microsoft.login-verify.com."""
    tokens = set(re.split(r"[.-]", host.lower()))
    site_name = _site(host).split(".")[0]
    return any(b.replace(" ", "") in tokens and site_name != b.replace(" ", "") for b in BRANDS)


def _obfuscated(text: str) -> bool:
    if re.search(r"[\U0001D400-\U0001D7FF]", text):  # 𝗟𝗔𝗦𝗧 𝗔𝗟𝗘𝗥𝗧 — «жирные» юникод-буквы
        return True
    if re.search(r"(?<!\w)(?:[A-Za-z] ){4,}[A-Za-z](?!\w)", text):  # C o i n b a s e
        return True
    for word in re.findall(r"\w{3,}", text):  # латиница и кириллица в одном слове
        scripts = {unicodedata.name(c, "").split(" ")[0] for c in word if c.isalpha()}
        if {"LATIN", "CYRILLIC"} <= scripts:
            return True
    return False
