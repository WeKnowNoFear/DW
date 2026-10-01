from pathlib import Path

import pytest

from helpers import PNG, make
from phishing_extractor import parse_eml, parse_eml_file

DATA = Path(__file__).parent / "data"
PHISHING = sorted((DATA / "phishing").glob("*.eml"))
EDGE_CASES = sorted((DATA / "rfc_edge_cases").glob("*.eml"))


# ---------------------------------------------------------------- синтетические письма


def test_basic_headers():
    msg = make(
        text="hi",
        Cc="a@x.example, B <b@x.example>",
        Reply_To="Evil <evil@other.example>",
        Date="Tue, 02 Jan 2024 17:51:39 -0600",
        Message_ID="<abc123@bank.example>",
    )
    e = parse_eml(msg.as_bytes())
    assert e.sender.name == "Bank" and e.sender.address == "support@bank.example"
    assert e.sender.domain == "bank.example"
    assert [a.address for a in e.to] == ["victim@mail.example"]
    assert [a.address for a in e.cc] == ["a@x.example", "b@x.example"]
    assert e.reply_to[0].address == "evil@other.example"
    assert e.subject == "Hello"
    assert e.date.year == 2024
    assert e.message_id == "abc123@bank.example"
    assert e.headers["subject"] == ["Hello"]


def test_alternative_text_and_html():
    e = parse_eml(make(text="plain body", html="<p>html <b>body</b></p>").as_bytes())
    assert e.text.strip() == "plain body"
    assert "<b>body</b>" in e.html
    assert e.html_text == "html body"
    assert e.body_text.strip() == "plain body"


def test_html_only_body_text_falls_back_to_html():
    e = parse_eml(make(html="<div>Verify<br>your account</div><style>p{color:red}</style>").as_bytes())
    assert e.text == ""
    assert e.body_text == "Verify\nyour account"


def test_links_from_html_keep_anchor_text():
    html = """
    <html><head><link href="http://cdn.example/style.css"><script src="http://cdn.example/a.js"></script></head><body>
    <a href="https://evil.example/login?u=1">https://paypal.com/verify</a>
    <a href=" http://sp\naced.example/ ">click</a>
    <a href="#top">top</a><a href="mailto:x@y.example">mail</a>
    <form action="http://collect.example/post"><input name=pw></form>
    </body></html>"""
    e = parse_eml(make(html=html).as_bytes())
    assert all(link.source == "html_a" for link in e.links)
    assert [(link.url, link.text) for link in e.links] == [
        ("https://evil.example/login?u=1", "https://paypal.com/verify"),
        ("http://spaced.example/", "click"),  # перенос строки внутри href убран
        ("mailto:x@y.example", "mail"),
    ]
    assert e.urls == ["https://evil.example/login?u=1", "http://spaced.example/"]  # css, js и form не ссылки


def test_unclosed_anchor_is_not_lost():
    e = parse_eml(make(html='<a href="http://a.example/">no end tag').as_bytes())
    assert [(link.url, link.text) for link in e.links] == [("http://a.example/", "no end tag")]


def test_urls_in_plain_text():
    text = "Go to https://a.example/x?y=1, or (http://b.example/z). Also www.c.example/p!"
    e = parse_eml(make(text=text).as_bytes())
    assert e.urls == ["https://a.example/x?y=1", "http://b.example/z", "http://www.c.example/p"]
    assert all(link.source == "text" for link in e.links)


def test_attachment_and_images():
    msg = make(text="see attached", html='<img src="cid:logo"><img src="http://track.example/p.gif">')
    html_part = msg.get_payload()[1]
    html_part.add_related(PNG, "image", "png", cid="<logo>")
    msg.add_attachment(b"%PDF-1.4 fake", maintype="application", subtype="pdf", filename="invoice.pdf")
    msg.add_attachment(PNG, maintype="image", subtype="png", filename="photo.png")
    e = parse_eml(msg.as_bytes())

    names = {a.filename or a.content_id: a for a in e.attachments}
    pdf = names["invoice.pdf"]
    assert pdf.content_type == "application/pdf" and pdf.disposition == "attachment"
    assert pdf.data == b"%PDF-1.4 fake"
    assert names["logo"].disposition == "inline"

    kinds = sorted((i.kind, i.content_id or i.filename or i.url) for i in e.images)
    assert kinds == [
        ("attached", "logo"),
        ("attached", "photo.png"),
        ("remote", "http://track.example/p.gif"),
    ]
    assert next(i for i in e.images if i.content_id == "logo").data == PNG


def test_data_uri_image():
    import base64

    uri = "data:image/png;base64," + base64.b64encode(PNG).decode()
    e = parse_eml(make(html=f'<img src="{uri}">').as_bytes())
    assert len(e.images) == 1
    assert e.images[0].kind == "data_uri" and e.images[0].data == PNG and e.images[0].content_type == "image/png"


def test_encoded_subject_and_non_utf8_body():
    raw = (
        b"From: =?utf-8?B?0JHQsNC90Lo=?= <bank@x.example>\n"
        b"To: a@b.example\n"
        b"Subject: =?utf-8?B?0J/RgNC40LLQtdGC?=\n"
        b"Content-Type: text/plain; charset=koi8-r\n"
        b"Content-Transfer-Encoding: 8bit\n\n"
    ) + "Привет, мир".encode("koi8-r")
    e = parse_eml(raw)
    assert e.subject == "Привет"
    assert e.sender.name == "Банк"
    assert e.text.strip() == "Привет, мир"


def test_unknown_charset_does_not_crash():
    raw = b"From: a@b.example\nContent-Type: text/plain; charset=no-such-charset\n\ncaf\xc3\xa9 body"
    e = parse_eml(raw)
    assert "body" in e.text


def test_unquoted_comma_in_display_name():
    e = parse_eml(b"From: Service, Bank <service@bank.example>\n\nx")
    assert e.sender.address == "service@bank.example"
    assert e.sender.name == "Service, Bank"


@pytest.mark.parametrize(
    "header, name, address",
    [
        ("support@paypal.com <x@evil.example>", "support@paypal.com", "x@evil.example"),
        ('"support@paypal.com" <x@evil.example>', "support@paypal.com", "x@evil.example"),
        ("PayPal support@paypal.com <x@evil.example>", "PayPal support@paypal.com", "x@evil.example"),
        ("x@evil.example", "", "x@evil.example"),
    ],
)
def test_address_in_display_name_does_not_replace_real_address(header, name, address):
    e = parse_eml(f"From: {header}\n\nbody".encode())
    assert (e.sender.name, e.sender.address) == (name, address)


def test_several_recipients_are_kept():
    e = parse_eml(b"From: a@b.example\nTo: A <a@x.example>, C <c@y.example>\n\nbody")
    assert [(a.name, a.address) for a in e.to] == [("A", "a@x.example"), ("C", "c@y.example")]


def test_domain_is_after_last_at():
    e = parse_eml(b"From: Jenny <j48phishing@pot959@gmail.com>\n\nx")
    assert e.sender.domain == "gmail.com"


def test_broken_sender_and_missing_headers():
    e = parse_eml(b'From: "Facebook" <>\n\nbody')
    assert e.sender.name == "Facebook" and e.sender.address == ""
    assert e.date is None and e.message_id == "" and e.to == [] and e.subject == ""


def test_empty_and_garbage_input():
    assert parse_eml(b"").text == ""
    e = parse_eml(b"\x00\xff\xfe not an email at all")
    assert e.sender is None and e.attachments == []


def test_forwarded_message_content_is_analyzed():
    # письмо, пересланное вложением (Fw:), разбирается вместе с основным: его текст и ссылки тоже видны
    inner = make(text="verify at http://inner.example/login", Subject="Inner")
    outer = make(text="see forward")
    outer.add_attachment(inner)
    e = parse_eml(outer.as_bytes())
    assert "see forward" in e.text and "verify at" in e.text
    assert e.urls == ["http://inner.example/login"]
    assert e.attachments == []


def test_parse_eml_file_reads_from_disk(tmp_path):
    raw = make(text="hello").as_bytes()
    path = tmp_path / "m.eml"
    path.write_bytes(raw)
    for e in (parse_eml_file(path), parse_eml_file(str(path)), parse_eml(path.read_bytes())):
        assert e.text.strip() == "hello"


# ---------------------------------------------------------------- настоящие письма


def test_sample_files_are_present():
    assert len(PHISHING) >= 10 and len(EDGE_CASES) >= 10


@pytest.mark.parametrize("path", PHISHING + EDGE_CASES, ids=lambda p: p.name)
def test_real_emails_parse_without_errors(path):
    e = parse_eml_file(path)
    assert isinstance(e.links, list) and isinstance(e.warnings, list)


@pytest.mark.parametrize("path", PHISHING, ids=lambda p: p.name)
def test_phishing_samples_have_content(path):
    e = parse_eml_file(path)
    assert e.sender is not None
    assert e.subject
    assert e.body_text.strip(), "у фишингового письма пустое тело"
    assert e.date is not None
    assert all(isinstance(link.url, str) and link.url for link in e.links)


def test_real_sample_bradesco_html_only_base64():
    e = parse_eml_file(DATA / "phishing" / "sample-1.eml")
    assert e.sender.address == "banco.bradesco@atendimento.com.br"
    assert e.text == "" and e.html and "LIVELO" in e.body_text.upper()
    assert e.subject.startswith("CLIENTE PRIME")


def test_real_sample_with_pdf_attachment_and_encoded_headers():
    e = parse_eml_file(DATA / "phishing" / "sample-1000.eml")
    assert [a.content_type for a in e.attachments] == ["application/pdf"]
    pdf = e.attachments[0]
    assert pdf.filename == "csWuYjyqO2IR.pdf" and pdf.data.startswith(b"%PDF")
    assert e.sender.address == "prestonconstance587@gmail.com"
    assert "Liberação de IRPF" in e.subject  # RFC 2047 base64
    assert e.text and e.html


def test_real_sample_unquoted_comma_sender():
    e = parse_eml_file(DATA / "phishing" / "sample-6.eml")
    assert e.sender.address == "service@stayfriends.de"


def test_real_sample_png_attachment_is_image():
    e = parse_eml_file(DATA / "phishing" / "sample-8.eml")
    assert any(i.kind == "attached" and i.content_type == "image/png" and i.data.startswith(b"\x89PNG") for i in e.images)


def test_real_edge_case_gif_and_broken_multipart():
    gif = parse_eml_file(DATA / "rfc_edge_cases" / "cpython_msg_07.eml")
    assert gif.attachments[0].filename == "dingusfish.gif" and gif.attachments[0].data.startswith(b"GIF8")
    broken = parse_eml_file(DATA / "rfc_edge_cases" / "cpython_msg_31.eml")
    assert "StartBoundaryNotFoundDefect" in broken.warnings  # не падает, дефект записан
    assert all(not a.content_type.startswith("multipart/") for a in broken.attachments)
