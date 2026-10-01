"""Разбор .eml: parse_eml(байты) или parse_eml_file(путь) → Email."""
import base64
import re
from email import policy
from email.parser import BytesParser

from bs4 import BeautifulSoup

from .models import Address, Attachment, Email, Image, Link

_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'`]*[^\s<>\"'`.,;:!?)\]}]", re.I)
_ANGLE_RE = re.compile(r"([^<>]*)<([^<>\s]+@[^<>\s]+)>")
_LINE_TAGS = [
    "br", "p", "div", "tr", "td", "th", "li", "table", "blockquote", "hr",
    "h1", "h2", "h3", "h4", "h5", "h6",
]


def parse_eml_file(path) -> Email:
    with open(path, "rb") as f:
        return parse_eml(f.read())


def parse_eml(data: bytes) -> Email:
    msg = BytesParser(policy=policy.default).parsebytes(data)

    plain, html, attachments, images = [], [], [], []
    for part in msg.walk():
        ctype = part.get_content_type()
        if part.is_multipart() or ctype.startswith("multipart/"):  # контейнеры, в т.ч. со сломанной границей
            continue
        disp = part.get_content_disposition() or ""
        payload = part.get_payload(decode=True) or b""

        if ctype in ("text/plain", "text/html") and disp != "attachment":
            body = _decode(payload, part.get_content_charset()) # type: ignore
            if ctype == "text/plain":
                plain.append(body)
            else:
                html.append(body)
            continue

        name = part.get_filename() or ""
        cid = (part["content-id"] or "").strip("<> \r\n")
        attachments.append(Attachment(name, ctype, disp, cid, payload)) # type: ignore
        if ctype.startswith("image/"):
            images.append(Image("attached", ctype, name, cid, data=payload)) # type: ignore

    text = "\n\n".join(p for p in plain if p.strip())
    raw_html = "\n".join(h for h in html if h.strip())

    text_links = []
    for url in _URL_RE.findall(text):
        if url.lower().startswith("www."):
            url = "http://" + url
        text_links.append(Link(url, "", "text"))

    html_links, html_text = [], ""
    if raw_html:
        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()

        for a in soup("a", href=True):
            url = _clean(a["href"])
            if url and not url.startswith("#"):
                anchor_text = " ".join(a.get_text(" ").split())
                html_links.append(Link(url, anchor_text, "html_a"))

        for img in soup("img", src=True):
            image = _html_image(_clean(img["src"]))
            if image:
                images.append(image)

        for tag in soup(_LINE_TAGS):
            tag.insert_before("\n")
            tag.insert_after("\n")
        lines = [" ".join(line.split()) for line in soup.get_text().splitlines()]
        html_text = "\n".join(line for line in lines if line)

    headers, warnings = {}, []
    for key, value in msg.items():
        headers.setdefault(key.lower(), []).append(str(value))
    for part in msg.walk():
        warnings += [type(d).__name__ for d in part.defects]

    senders = _addresses(msg, "from")
    return Email(
        sender=senders[0] if senders else None,
        reply_to=_addresses(msg, "reply-to"),
        to=_addresses(msg, "to"),
        cc=_addresses(msg, "cc"),
        subject=str(msg["subject"] or "").strip(),
        date=getattr(msg["date"], "datetime", None),
        message_id=str(msg["message-id"] or "").strip("<> "),
        headers=headers,
        text=text,
        html=raw_html,
        html_text=html_text,
        links=html_links + text_links,
        attachments=attachments,
        images=images,
        warnings=list(dict.fromkeys(warnings)),  # без повторов
    )


def _decode(payload: bytes, charset: str | None) -> str:
    try:
        return payload.decode(charset or "utf-8", errors="replace")
    except LookupError:  # неизвестная кодировка
        return payload.decode("utf-8", errors="replace")


def _addresses(msg, name: str) -> list[Address]:
    header = msg[name]
    if header is None:
        return []
    pairs = [(a.display_name, a.addr_spec) for a in header.addresses]

    # "support@paypal.com <x@evil.example>": библиотека берёт адрес из имени, а настоящий в <...> теряет.
    # Если так случилось, берём адреса в <...> из сырого заголовка.
    raw = next(value for key, value in msg.raw_items() if key.lower() == name)
    decoded = " ".join(str(policy.default.header_factory("x-raw", raw)).split())
    angle = _ANGLE_RE.findall(decoded)
    parsed = {addr.lower() for _, addr in pairs}
    if any(addr.lower() not in parsed for _, addr in angle):
        pairs = [(n.strip('", '), addr) for n, addr in angle]

    # Запятая в имени без кавычек ("Service, Bank <a@b.com>") даёт лишние «адреса» без @:
    # приклеиваем их к имени следующего настоящего адреса.
    result, names = [], []
    for display, addr in pairs:
        if "@" in addr:
            full_name = ", ".join(names + [display]).strip(", ")
            result.append(Address(full_name, addr.lower()))
            names = []
        else:
            names.append(display or addr.strip('"'))
    if names and not result:  # настоящих адресов нет ("Facebook" <>) — оставляем хотя бы имя
        result.append(Address(", ".join(n for n in names if n), ""))
    return result


def _clean(url) -> str:
    return re.sub(r"[\t\r\n]", "", str(url)).strip()


def _html_image(src: str) -> Image | None:
    if src.lower().startswith("data:image/"):
        header, _, payload = src.partition(",")
        content_type = header[5:].split(";")[0].lower()
        data = b""
        if ";base64" in header.lower():
            try:
                data = base64.b64decode(payload)
            except ValueError:  # битый base64
                pass
        return Image("data_uri", content_type, data=data)
    if src.lower().startswith(("http://", "https://", "//")):
        return Image("remote", url=src)
    return None  # cid: уже учтён как часть письма; относительные пути пропускаем
