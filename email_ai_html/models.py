"""Структуры данных, которые отдаёт email_parser."""
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Address:
    name: str  # отображаемое имя ("" если нет)
    address: str  # user@domain в нижнем регистре ("" если адреса нет)

    @property
    def domain(self) -> str:
        return self.address.rpartition("@")[2]  # после последнего @; адресов без @ парсер не создаёт


@dataclass
class Link:
    url: str
    text: str  # видимый текст ссылки <a>; у ссылок из текста письма ""
    source: str  # text | html_a

    @property
    def is_web(self) -> bool:
        return self.url.lower().startswith(("http://", "https://"))


@dataclass
class Attachment:
    """Любая не-текстовая часть письма (в том числе картинки)."""

    filename: str
    content_type: str
    disposition: str  # attachment | inline | ""
    content_id: str
    data: bytes = field(repr=False)


@dataclass
class Image:
    """kind: attached — часть письма (data заполнена); data_uri — вшита в HTML (data заполнена);
    remote — <img src="http...">, только url (ничего не скачиваем)."""

    kind: str
    content_type: str = ""
    filename: str = ""
    content_id: str = ""
    url: str = ""
    data: bytes = field(default=b"", repr=False)


@dataclass
class Email:
    sender: Address | None
    reply_to: list[Address]
    to: list[Address]
    cc: list[Address]
    subject: str
    date: datetime | None
    message_id: str
    headers: dict[str, list[str]]  # все заголовки, имена в нижнем регистре
    text: str  # text/plain части
    html: str  # text/html части (сырой HTML)
    html_text: str  # видимый текст из html
    links: list[Link]
    attachments: list[Attachment]
    images: list[Image]
    warnings: list[str]  # дефекты MIME, найденные при разборе

    @property
    def body_text(self) -> str:
        """text/plain, а если его нет — текст из HTML."""
        return self.text or self.html_text

    @property
    def urls(self) -> list[str]:
        """Уникальные http(s)-ссылки в порядке появления."""
        return list(dict.fromkeys(link.url for link in self.links if link.is_web))
