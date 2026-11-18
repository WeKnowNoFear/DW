"""Подготовка содержимого письма для текстового AI-детектора.


"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable

from bs4 import BeautifulSoup, Tag


_SPACE_RE = re.compile(r"\s+")
_CSS_RULE_RE = re.compile(r"([^{}]+)\{([^{}]*)\}")

_FOOTER_MARKERS = (
    re.compile(r"^\s*(?:отписаться|unsubscribe)\b", re.I),
    re.compile(r"^\s*(?:вы получили это письмо потому что|you received this (?:email|message) because)\b", re.I),
    re.compile(r"^\s*(?:управлять подпиской|manage (?:your )?preferences|email preferences)\b", re.I),
    re.compile(r"^\s*(?:конфиденциальность|privacy notice|confidentiality notice)\b", re.I),
)
_SIGNOFF_MARKER = re.compile(
    r"^\s*(?:с уважением|с наилучшими пожеланиями|с теплом|"
    r"best regards|kind regards|regards|sincerely|yours sincerely)\b",
    re.I,
)
_CTA_MARKER = re.compile(
    r"^(?:узнать больше|подробнее|перейти на сайт|открыть сайт|"
    r"learn more|read more|view online|visit website|click here|shop now)$",
    re.I,
)
_BOILERPLATE_CLASS_WORDS = (
    "header", "footer", "signature", "unsubscribe", "preheader", "social",
    "legal", "disclaimer", "tracking", "cta", "navigation", "navbar",
    "brand", "logo", "copyright", "preferences",
)


@dataclass
class TextBlock:
    text: str
    source: str
    reason: str = ""


@dataclass
class ExtractedEmailContent:
    main_text: str
    main_source: str
    hidden_text: str
    boilerplate_text: str
    main_blocks: list[dict[str, Any]] = field(default_factory=list)
    hidden_blocks: list[dict[str, Any]] = field(default_factory=list)
    boilerplate_blocks: list[dict[str, Any]] = field(default_factory=list)

    def as_metadata(self) -> dict[str, Any]:
        return {
            "main_source": self.main_source,
            "main_characters": len(self.main_text),
            "hidden_block_count": len(self.hidden_blocks),
            "hidden_characters": len(self.hidden_text),
            "boilerplate_block_count": len(self.boilerplate_blocks),
            "boilerplate_characters": len(self.boilerplate_text),
            "main_blocks": self.main_blocks,
            "hidden_blocks": self.hidden_blocks,
            "boilerplate_blocks": self.boilerplate_blocks,
        }


def _clean_block(text: str) -> str:
    """Убирает лишние пробелы, сохраняя абзацы."""
    paragraphs: list[str] = []
    for raw_paragraph in re.split(r"\n\s*\n+", text.replace("\r\n", "\n").replace("\r", "\n")):
        lines = [_SPACE_RE.sub(" ", line).strip() for line in raw_paragraph.split("\n")]
        paragraph = " ".join(line for line in lines if line)
        if paragraph:
            paragraphs.append(paragraph)
    return "\n\n".join(paragraphs).strip()


def _normalize(text: str) -> str:
    return _SPACE_RE.sub(" ", text).strip().casefold()


def _join_blocks(blocks: Iterable[TextBlock]) -> tuple[str, list[dict[str, Any]]]:
    texts: list[str] = []
    metadata: list[dict[str, Any]] = []
    cursor = 0
    for block in blocks:
        cleaned = _clean_block(block.text)
        if not cleaned:
            continue
        if texts:
            cursor += 2
        start = cursor
        end = start + len(cleaned)
        texts.append(cleaned)
        metadata.append({
            "start": start,
            "end": end,
            "source": block.source,
            "reason": block.reason or None,
        })
        cursor = end
    return "\n\n".join(texts), metadata


def _split_plain_boilerplate(plain_text: str) -> tuple[str, list[TextBlock]]:
    """Отделяет распознаваемый хвост рассылки/подписи от основного текста.
    """
    normalized = plain_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return "", []

    lines = normalized.split("\n")
    nonempty = [i for i, line in enumerate(lines) if line.strip()]
    if not nonempty:
        return "", []

    cut_at: int | None = None
    marker_index: int | None = None
    for i in nonempty:
        line = lines[i].strip()
        if any(pattern.search(line) for pattern in _FOOTER_MARKERS):
            marker_index = i
            break

    if marker_index is not None:

        separators = [
            i for i in range(marker_index)
            if re.fullmatch(r"\s*[-_=]{3,}\s*", lines[i])
        ]
        if separators:
            candidate = separators[-1]
            tail = "\n".join(lines[candidate + 1 : marker_index + 1])
            if len([line for line in tail.splitlines() if line.strip()]) <= 8:
                cut_at = candidate
        if cut_at is None:
            blanks = [i for i in range(marker_index) if not lines[i].strip()]
            cut_at = blanks[-1] if blanks else marker_index


        lower_bound = max(0, marker_index - 8)
        trailing_markers = [
            i for i in range(lower_bound, marker_index)
            if _SIGNOFF_MARKER.search(lines[i]) or _CTA_MARKER.fullmatch(lines[i].strip())
        ]
        if trailing_markers:
            first_trailing_marker = trailing_markers[0]
            blanks = [i for i in range(first_trailing_marker) if not lines[i].strip()]
            marker_cut = blanks[-1] if blanks else first_trailing_marker
            cut_at = min(cut_at, marker_cut) if cut_at is not None else marker_cut


    if cut_at is None:
        total_chars = sum(len(line) + 1 for line in lines)
        consumed = 0
        for i, line in enumerate(lines):
            if _SIGNOFF_MARKER.search(line) and consumed >= total_chars * 0.60:
                blanks = [j for j in range(i) if not lines[j].strip()]
                cut_at = blanks[-1] if blanks else i
                break
            consumed += len(line) + 1


    if cut_at is None:
        for i in range(len(lines) - 1, -1, -1):
            line = lines[i].strip()
            if not line:
                continue
            if _CTA_MARKER.fullmatch(line) and i >= max(0, len(lines) - 5):
                blanks = [j for j in range(i) if not lines[j].strip()]
                cut_at = blanks[-1] if blanks else i
            break

    if cut_at is None:
        return _clean_block(normalized), []

    main = _clean_block("\n".join(lines[:cut_at]))
    tail = _clean_block("\n".join(lines[cut_at + 1 :]))
    blocks = [TextBlock(tail, "text/plain", "footer_or_signature")] if tail else []
    return main, blocks


def _css_hidden_selectors(soup: BeautifulSoup) -> set[str]:
    selectors: set[str] = set()
    for style_tag in soup.find_all("style"):
        css = style_tag.get_text("\n", strip=True)
        for selector_text, declarations in _CSS_RULE_RE.findall(css):
            declaration_text = declarations.casefold().replace(" ", "")
            hidden = any(
                marker in declaration_text
                for marker in (
                    "display:none", "visibility:hidden", "visibility:collapse",
                    "opacity:0", "mso-hide:all", "font-size:0",
                    "clip:rect(0,0,0,0)", "clip-path:inset(50%)",
                )
            ) or (
                "overflow:hidden" in declaration_text
                and any(marker in declaration_text for marker in (
                    "height:0", "max-height:0", "width:0", "max-width:0",
                ))
            ) or (
                "position:absolute" in declaration_text
                and any(marker in declaration_text for marker in ("left:-", "top:-"))
            )
            if not hidden:
                continue
            for selector in selector_text.split(","):
                value = selector.strip().split(":", 1)[0].strip()
                # Поддерживаем простые селекторы классов, id и тегов.
                if re.fullmatch(r"(?:[a-zA-Z][\w-]*)?(?:[.#][\w-]+)+", value):
                    selectors.add(value.casefold())
    return selectors


def _matches_hidden_css(element: Tag, selectors: set[str]) -> bool:
    tag_name = (element.name or "").casefold()
    classes = {str(value).casefold() for value in (element.get("class") or [])}
    element_id = str(element.get("id") or "").casefold()
    for selector in selectors:
        match = re.fullmatch(r"(?:(?P<tag>[a-zA-Z][\w-]*))?(?P<tail>(?:[.#][\w-]+)+)", selector)
        if not match:
            continue
        if match.group("tag") and match.group("tag").casefold() != tag_name:
            continue
        tail = match.group("tail")
        class_matches = re.findall(r"\.([\w-]+)", tail)
        id_matches = re.findall(r"#([\w-]+)", tail)
        if all(value.casefold() in classes for value in class_matches) and all(
            value.casefold() == element_id for value in id_matches
        ):
            return True
    return False


def _is_hidden(element: Tag, selectors: set[str]) -> bool:
    if element.has_attr("hidden"):
        return True
    if str(element.get("aria-hidden", "")).casefold() == "true":
        return True
    if _matches_hidden_css(element, selectors):
        return True

    class_names = {str(value).casefold() for value in (element.get("class") or [])}
    if class_names.intersection({"hidden", "d-none", "invisible", "visually-hidden", "sr-only"}):
        return True

    style = str(element.get("style", "")).casefold().replace(" ", "")
    if any(value in style for value in (
        "display:none", "visibility:hidden", "visibility:collapse", "opacity:0", "mso-hide:all",
    )):
        return True
    if "font-size:0" in style or "font-size:0px" in style:
        return True
    if "clip:rect(0,0,0,0)" in style or "clip-path:inset(50%)" in style:
        return True
    if ("position:absolute" in style and any(value in style for value in ("left:-", "top:-"))):
        return True
    if "overflow:hidden" in style and any(value in style for value in (
        "height:0", "max-height:0", "width:0", "max-width:0",
    )):
        return True
    return False


def _has_hidden_ancestor(element: Tag, selectors: set[str]) -> bool:
    return any(_is_hidden(parent, selectors) for parent in element.parents if isinstance(parent, Tag))


def _is_boilerplate_node(element: Tag) -> tuple[bool, str]:
    current: Tag | None = element
    depth = 0
    while current is not None and depth < 5:
        tag_name = (current.name or "").casefold()
        role = str(current.get("role", "")).casefold()
        attrs = " ".join([
            str(current.get("id", "")),
            " ".join(str(value) for value in (current.get("class") or [])),
        ]).casefold()
        if tag_name in {"header", "footer", "nav", "aside"}:
            return True, f"semantic_{tag_name}"
        if role in {"banner", "contentinfo", "navigation"}:
            return True, f"role_{role}"
        if any(word in attrs for word in _BOILERPLATE_CLASS_WORDS):
            return True, "template_class_or_id"
        current = current.parent if isinstance(current.parent, Tag) else None
        depth += 1

    row = element.find_parent("tr")
    if row is not None:
        table = row.find_parent("table")
        if table is not None:
            rows = []
            for candidate in table.find_all("tr"):
                if candidate.find_parent("table") is table:
                    rows.append(candidate)
            if len(rows) >= 3 and (row is rows[0] or row is rows[-1]):
                return True, "outer_table_header_or_footer_row"
            if len(rows) == 2 and row is rows[0]:
                row_text = _normalize(row.get_text(" ", strip=True))
                # Первая строка двухстрочной email-таблицы обычно шапка,
                # но не удаляем длинную строку, похожую на содержимое.
                if len(row_text) < 180:
                    return True, "outer_table_header_row"

    text = _normalize(element.get_text(" ", strip=True))
    if len(text) <= 100 and _CTA_MARKER.fullmatch(text):
        return True, "call_to_action"
    if any(pattern.search(text) for pattern in _FOOTER_MARKERS):
        return True, "subscription_or_legal_footer"
    return False, ""


def _visible_html_blocks(raw_html: str) -> list[TextBlock]:
    if not raw_html.strip():
        return []
    soup = BeautifulSoup(raw_html, "html.parser")
    selectors = _css_hidden_selectors(soup)

    for tag in soup(["script", "style", "noscript", "template", "head"]):
        tag.decompose()

    blocks: list[TextBlock] = []
    candidate_names = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "button", "a"}
    for element in soup.find_all(candidate_names):
        if _is_hidden(element, selectors) or _has_hidden_ancestor(element, selectors):
            continue

        parent = element.parent
        nested_candidate = False
        while isinstance(parent, Tag) and parent.name not in {"body", "html"}:
            if parent.name in candidate_names:
                nested_candidate = True
                break
            parent = parent.parent
        if nested_candidate:
            continue

        text = _clean_block(element.get_text(" ", strip=True))
        if not text:
            continue
        is_boilerplate, reason = _is_boilerplate_node(element)
        blocks.append(TextBlock(text, "text/html", reason if is_boilerplate else "visible_html_text"))


    for element in soup.find_all(["div", "td", "th", "body"]):
        if _is_hidden(element, selectors) or _has_hidden_ancestor(element, selectors):
            continue
        direct_text = " ".join(str(item).strip() for item in element.find_all(string=True, recursive=False) if str(item).strip())
        text = _clean_block(direct_text)
        if not text:
            continue
        is_boilerplate, reason = _is_boilerplate_node(element)
        blocks.append(TextBlock(text, "text/html", reason if is_boilerplate else "visible_html_text"))


    unique: list[TextBlock] = []
    seen: set[str] = set()
    for block in blocks:
        key = _normalize(block.text)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(block)
    return unique


def _hidden_html_blocks(raw_html: str) -> list[TextBlock]:
    if not raw_html.strip():
        return []
    soup = BeautifulSoup(raw_html, "html.parser")
    selectors = _css_hidden_selectors(soup)
    for tag in soup(["script", "style", "noscript", "template", "head"]):
        tag.decompose()

    result: list[TextBlock] = []
    seen: set[str] = set()
    for element in soup.find_all(True):
        if not _is_hidden(element, selectors):
            continue
        if _has_hidden_ancestor(element, selectors):
            continue
        text = _clean_block(element.get_text(" ", strip=True))
        key = _normalize(text)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(TextBlock(text, "text/html", "hidden_html_element"))
    return result


def _dedupe_blocks(blocks: Iterable[TextBlock]) -> list[TextBlock]:
    result: list[TextBlock] = []
    seen: set[str] = set()
    for block in blocks:
        text = _clean_block(block.text)
        key = _normalize(text)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(TextBlock(text, block.source, block.reason))
    return result


def extract_email_content(email: Any) -> ExtractedEmailContent:
    """Разделяет письмо на основной, скрытый и шаблонный текст.

    """
    plain_text = str(getattr(email, "text", "") or "")
    raw_html = str(getattr(email, "html", "") or "")

    hidden_blocks = _hidden_html_blocks(raw_html)
    visible_blocks = _visible_html_blocks(raw_html)
    plain_main, plain_boilerplate = _split_plain_boilerplate(plain_text)

    main_blocks: list[TextBlock] = []
    main_source = "text/plain" if plain_main else "text/html"
    if plain_main:
        main_blocks.append(TextBlock(plain_main, "text/plain", "plain_body"))
    else:

        for block in visible_blocks:
            if block.reason in {"visible_html_text"}:
                main_blocks.append(block)

    boilerplate_blocks: list[TextBlock] = list(plain_boilerplate)
    plain_normalized = _normalize(plain_text)
    main_normalized = _normalize(plain_main)


    for block in visible_blocks:
        key = _normalize(block.text)
        if not key:
            continue

        if key in plain_normalized or (plain_normalized and key in main_normalized):
            continue
        if block.reason == "visible_html_text":
            if plain_main:
                main_blocks.append(TextBlock(block.text, "text/html", "html_only_visible_text"))
            else:
                # Уже вошёл в fallback main выше.
                pass
        else:
            boilerplate_blocks.append(block)

    # Скрытые блоки не должны дублироваться, если автор добавил их также в plain.
    deduped_hidden: list[TextBlock] = []
    seen_plain = _normalize(plain_text)
    for block in hidden_blocks:
        key = _normalize(block.text)
        if key and key not in seen_plain:
            deduped_hidden.append(block)

    main_blocks = _dedupe_blocks(main_blocks)
    boilerplate_blocks = _dedupe_blocks(boilerplate_blocks)
    deduped_hidden = _dedupe_blocks(deduped_hidden)

    main_text, main_meta = _join_blocks(main_blocks)
    hidden_text, hidden_meta = _join_blocks(deduped_hidden)
    boilerplate_text, boilerplate_meta = _join_blocks(boilerplate_blocks)
    if any(block.source == "text/html" for block in main_blocks) and any(
        block.source == "text/plain" for block in main_blocks
    ):
        main_source = "text/plain + text/html"


    if not main_text and not plain_main and raw_html:
        fallback_soup = BeautifulSoup(raw_html, "html.parser")
        fallback_selectors = _css_hidden_selectors(fallback_soup)
        for tag in fallback_soup(["script", "style", "noscript", "template", "head"]):
            tag.decompose()
        for element in list(fallback_soup.find_all(True)):
            if _is_hidden(element, fallback_selectors) or _has_hidden_ancestor(element, fallback_selectors):
                element.decompose()
            elif _is_boilerplate_node(element)[0]:
                element.decompose()
        fallback_body = fallback_soup.body or fallback_soup
        fallback = _clean_block(fallback_body.get_text("\n", strip=True))
        if fallback:
            main_text = fallback
            main_source = "html_text_fallback"
            main_meta = [{"start": 0, "end": len(fallback), "source": "text/html", "reason": "fallback"}]

    return ExtractedEmailContent(
        main_text=main_text,
        main_source=main_source,
        hidden_text=hidden_text,
        boilerplate_text=boilerplate_text,
        main_blocks=main_meta,
        hidden_blocks=hidden_meta,
        boilerplate_blocks=boilerplate_meta,
    )
