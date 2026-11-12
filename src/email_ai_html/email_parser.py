"""Разбор .eml: parse_eml(байты) или parse_eml_file(путь) → Email."""
import base64
import re
from email import policy
from email.parser import BytesParser

from bs4 import BeautifulSoup

from .email_types import Address, Attachment, Email, Image, Link

_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'`]*[^\s<>\"'`.,;:!?)\]}]", re.I)
_LINE_TAGS = ["br", "p", "div", "tr", "td", "th", "li", "table", "blockquote", "hr", "h1", "h2", "h3", "h4", "h5", "h6"]


def parse_eml_file(path) -> Email:
    with open(path, "rb") as f:
        return parse_eml(f.read())


def parse_eml(data: bytes) -> Email:
    msg = BytesParser(policy=policy.default).parsebytes(data)

    plain, html, attachments, images = [], [], [], []
    for part in msg.walk():
        ctype = part.get_content_type()
        if part.is_multipart() or ctype.startswith("multipart/"):
            continue
        disp = part.get_content_disposition() or ""
        payload = part.get_payload(decode=True) or b""
        if ctype in ("text/plain", "text/html") and disp != "attachment":
            try:
                body = payload.decode(part.get_content_charset() or "utf-8", errors="replace") # type: ignore
            except LookupError:  
                body = payload.decode("utf-8", errors="replace") # type: ignore
            (plain if ctype == "text/plain" else html).append(body)
            continue
        name, cid = part.get_filename() or "", (part["content-id"] or "").strip("<> ")
        attachments.append(Attachment(name, ctype, disp, cid, payload)) # type: ignore
        if ctype.startswith("image/"):
            images.append(Image("attached", ctype, name, cid, data=payload)) # type: ignore

    text = "\n\n".join(p for p in plain if p.strip())
    raw_html = "\n".join(h for h in html if h.strip())

    links = [Link(("http://" if url.lower().startswith("www.") else "") + url, "", "text") for url in _URL_RE.findall(text)]
    html_text = ""
    if raw_html:
        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        html_links = []
        for a in soup("a", href=True):
            url = re.sub(r"[\t\r\n]", "", a["href"]).strip()  # type: ignore
            if url and not url.startswith("#"):
                html_links.append(Link(url, " ".join(a.get_text(" ").split()), "html_a"))
        links = html_links + links
        for img in soup("img", src=True):
            src = re.sub(r"[\t\r\n]", "", img["src"]).strip() # type: ignore
            if src.lower().startswith("data:image/"):
                header, _, payload = src.partition(",")
                try:
                    data = base64.b64decode(payload)
                except ValueError:  # битый base64
                    data = b""
                images.append(Image("data_uri", header[5:].split(";")[0].lower(), data=data))
            elif src.lower().startswith(("http://", "https://", "//")):
                images.append(Image("remote", url=src))
        for tag in soup(_LINE_TAGS): 
            tag.insert_before("\n")
            tag.insert_after("\n")
        html_text = "\n".join(line for line in (" ".join(l.split()) for l in soup.get_text().splitlines()) if line)

    def addresses(name):
        header = msg[name]
        return [Address(a.display_name.strip(), a.addr_spec.lower()) for a in header.addresses if "@" in a.addr_spec] if header else []

    sender = addresses("from")
    headers = {}
    for key, value in msg.items():
        headers.setdefault(key.lower(), []).append(str(value))
    return Email(
        sender=sender[0] if sender else None,
        reply_to=addresses("reply-to"),
        to=addresses("to"),
        cc=addresses("cc"),
        subject=str(msg["subject"] or "").strip(),
        date=getattr(msg["date"], "datetime", None),
        message_id=str(msg["message-id"] or "").strip("<> "),
        headers=headers,
        text=text,
        html=raw_html,
        html_text=html_text,
        links=links,
        attachments=attachments,
        images=images,
        warnings=[],
    )