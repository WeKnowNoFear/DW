from pathlib import Path

import pytest

from helpers import make
from phishing_extractor import FEATURE_NAMES, FEATURES, extract_features, group_features, parse_eml, parse_eml_file, to_vector
from phishing_extractor.feature_schema import GROUPS

DATA = Path(__file__).parent / "data"
ALL_EMAILS = sorted((DATA / "phishing").glob("*.eml")) + sorted((DATA / "rfc_edge_cases").glob("*.eml"))


def features_of(msg) -> dict[str, float]:
    return extract_features(parse_eml(msg.as_bytes()))


def fired(msg) -> set[str]:
    return {name for name, value in features_of(msg).items() if value}


# ---------------------------------------------------------------- схема и формат


def test_schema():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
    assert all(f.group in GROUPS for f in FEATURES)


def test_output_format():
    f = features_of(make(text="hi"))
    assert list(f) == FEATURE_NAMES
    assert set(f.values()) <= {0.0, 1.0}
    assert to_vector(f) == [f[n] for n in FEATURE_NAMES]
    grouped = group_features(f)
    assert set(grouped) == {f"{g}_features" for g in GROUPS}
    assert sum(len(g) for g in grouped.values()) == len(FEATURE_NAMES)


def test_ordinary_letter_fires_nothing():
    assert fired(make(text="Hi Anna, see you at lunch tomorrow. Bring the slides please.")) == set()


# ---------------------------------------------------------------- текст


def test_phishing_text():
    text = (
        "Dear customer, your account has been suspended due to unauthorized access. "
        "Click here to verify your account within 24 hours and enter your password. "
        "Send the $500 refund to your wallet."
    )
    assert fired(make(text=text, Subject="URGENT: account suspended")) >= {
        "subject_urgent", "subject_threat", "text_urgent", "text_threat", "text_money", "text_account_action",
        "text_credential_request", "text_click_request", "text_generic_greeting",
    }


def test_prize_and_personal_data():
    f = fired(make(text="Please send your date of birth and passport.", Subject="You have won the lottery"))
    assert {"subject_prize", "text_personal_data_request"} <= f


@pytest.mark.parametrize("text", [
    "Please confirm your subscription to our newsletter.",
    "Verify your email address to finish signing up.",
    "Your verification code is 214358.",
    "Update your profile or unsubscribe from this list.",
    "Don't want these emails? Click here to unsubscribe.",
    "Congratulations on joining the course!",
    "PyCA cryptography 49.0.0 released.",
])
def test_normal_service_letters_do_not_fire(text):
    # обычные сервисные письма: их не должны путать с «просьбой про аккаунт» или «запросом пароля»
    assert fired(make(text=text)) == set()


def test_foreign_languages():
    assert "text_account_action" in fired(make(text="Bitte bestätigen Sie Ihr Konto."))
    assert "text_credential_request" in fired(make(text="Informe sua senha."))
    assert "text_urgent_foreign" in fired(make(text="Votre compte est suspendu immédiatement."))


def test_russian_words_do_not_fire():
    # русского фишинга в данных нет — русские письма не должны выглядеть подозрительно из-за слов
    assert fired(make(text="Срочно подтвердите ваш аккаунт и пароль до пятницы.")) == set()


def test_obfuscation():
    assert "text_obfuscated" in fired(make(text="𝗟𝗔𝗦𝗧 𝗔𝗟𝗘𝗥𝗧 for you"))
    assert "text_obfuscated" in fired(make(text="Message from C o i n b a s e"))
    assert "text_obfuscated" in fired(make(text="Your Аpple ID"))  # первая буква — кириллическая А
    assert "text_obfuscated" not in fired(make(text="Hello​ world"))  # невидимые символы бывают в рассылках


# ---------------------------------------------------------------- отправитель


@pytest.mark.parametrize("sender, expected", [
    ("PayPal Support <alerts.paypal@gmail.com>", {"sender_free_mail_org"}),
    ("Bank Security Team <x@yahoo.com>", {"sender_free_mail_org"}),
    ("John Smith <john.smith@gmail.com>", set()),
    ("Preston <prestonconstance587@gmail.com>", {"sender_address_digits"}),
    ("Team <team42@shop.example>", set()),
])
def test_sender(sender, expected):
    assert fired(make(text="x", From=sender)) & {"sender_free_mail_org", "sender_address_digits"} == expected


# ---------------------------------------------------------------- ссылки


def test_links_to_sender_or_mail_service():
    shop = make(html='<a href="https://www.shop.example/sale">Sale</a>', From="Shop <news@shop.example>")
    assert fired(shop) == {"url_to_sender_domain"}
    convertkit = make(html='<a href="https://click.convertkit-mail4.com/abc">Read</a>', From="James <james@jamesclear.com>")
    assert fired(convertkit) == {"url_to_sender_domain"}
    foreign = make(html='<a href="https://evil.example/login">Login</a>', From="Bank <support@bank.example>")
    assert fired(foreign) == {"url_only_foreign_domains"}


@pytest.mark.parametrize("url, feature", [
    ("https://bit.ly/3abc", "url_shortener"),
    ("https://secure-login.xyz/a", "url_suspicious_tld"),
    ("https://my-bank-verify.firebaseapp.com/", "url_free_hosting"),
    ("https://paypal-secure.example/", "url_brand_lookalike"),
    ("https://microsoft.login-verify.example/", "url_brand_lookalike"),
])
def test_link_features(url, feature):
    assert feature in fired(make(text=f"Open {url} now"))


@pytest.mark.parametrize("url", ["https://groups.google.com/g/x", "https://www.paypal.com/", "https://pineapple.example/"])
def test_brand_lookalike_does_not_fire_on_real_sites(url):
    assert "url_brand_lookalike" not in fired(make(text=f"See {url}"))


def test_broken_urls_do_not_crash():
    features_of(make(text="http://[::1 broken and http://host.example:99999/ and https://x.example:abc/"))


# ---------------------------------------------------------------- настоящие письма


@pytest.mark.parametrize("path", ALL_EMAILS, ids=lambda p: p.name)
def test_real_emails(path):
    f = extract_features(parse_eml_file(path))
    assert list(f) == FEATURE_NAMES and set(f.values()) <= {0.0, 1.0}


def test_real_phishing_samples():
    gmail = extract_features(parse_eml_file(DATA / "phishing" / "sample-1000.eml"))
    assert gmail["sender_address_digits"] == 1  # prestonconstance587@gmail.com
    ms = extract_features(parse_eml_file(DATA / "phishing" / "sample-10.eml"))
    assert ms["subject_threat"] == 1 or ms["text_threat"] == 1  # «unusual signin activity»
