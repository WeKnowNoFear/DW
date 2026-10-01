"""Сборка тестовых писем."""
from email.message import EmailMessage

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360000002000001e221bc330000000049454e44ae426082"
)


def make(html=None, text=None, **headers) -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = headers.pop("From", "Bank <support@bank.example>")
    msg["To"] = headers.pop("To", "victim@mail.example")
    msg["Subject"] = headers.pop("Subject", "Hello")
    for k, v in headers.items():
        msg[k.replace("_", "-")] = v
    if text is not None:
        msg.set_content(text)
    if html is not None:
        if text is None:
            msg.set_content(html, subtype="html")
        else:
            msg.add_alternative(html, subtype="html")
    return msg
