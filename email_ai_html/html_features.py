"""Признаки HTML письма для детектора «HTML написан ИИ»: extract_html_features(email) → {имя: число}.

Считаются только по HTML-части письма и её ссылкам; заголовки и смысл текста не используются
(текст — модель Ильи, картинки — модель Светы). Почти все признаки — доли или счётчики, а не длины.
Признаки — «почерк» вёрстки: отступы, CSS, имена классов, таблицы, ссылки, цвета и шрифты. Из них часть переживает
вставку письма в Gmail (colors_any, font_*, props_per_style, top_domain_share...), остальные видны только в исходном HTML.
"""
import re
from html import unescape

from bs4 import BeautifulSoup

FEATURES = {
    # форматирование исходника
    "lines_per_kb": "строк на килобайт: у сжатого HTML сервисов рассылок мало, у ИИ — много",
    "indented_share": "доля строк с отступом",
    "tab_indent_share": "доля отступов табами среди строк с отступом",
    "odd_indent_share": "доля отступов из нечётного числа пробелов (неровная вёрстка)",
    "long_line_share": "доля строк длиннее 300 символов",
    "trailing_space_share": "доля строк с пробелами в конце",
    "mso_conditionals": "условные комментарии для Outlook: <!--[if mso]>",
    # шапка документа
    "doctype_html5": "<!DOCTYPE html>",
    # CSS
    "style_blocks": "число блоков <style>",
    "css_rules": "число правил в блоках <style>",
    "media_queries": "число @media",
    "inline_style_share": "доля тегов с атрибутом style",
    "important_count": "число !important",
    "modern_css": "сколько из border-radius, box-shadow, gradient, rgba, transition, letter-spacing, flex встречается",
    "system_fonts": "системный стек шрифтов: -apple-system, Segoe UI, BlinkMacSystemFont",
    "colors_distinct": "число разных цветов #rrggbb / #rgb",
    "upper_hex_share": "доля цветов заглавными буквами #FFFFFF",
    # имена классов
    "word_class_share": "доля классов-слов: header, btn-primary, footer_text",
    "machine_class_share": "доля «машинных» классов: с цифрами, camelCase или длиннее 20 символов",
    # таблицы и теги
    "table_depth": "наибольшая вложенность таблиц",
    "presentation_share": "доля таблиц с role=presentation",
    "div_share": "div / (div + table)",
    "legacy_tags": "устаревшие <font>, <center>",
    "attrs_per_tag": "среднее число атрибутов у тега",
    # ссылки и картинки
    "links": "число ссылок <a href=http...>",
    "tracking_link_share": "доля ссылок с трекингом: utm_, длинные токены, домены click./links./email.",
    "mean_url_len": "средняя длина ссылки",
    "placeholder_links": "ссылки-заглушки: #, {{...}}, [...], example.com, yourwebsite",
    "merge_tags": "незаполненные подстановки: {{name}}, *|FNAME|*, [First Name], %%name%%",
    "tracking_pixel": "картинка 1×1",
    "img_alt_share": "доля картинок с непустым alt",
    # признаки, которые остаются после вставки в Gmail (там нет <style>, комментариев, отступов)
    "colors_any": "число разных цветов в любой записи: #rrggbb, #rgb, rgb(...)",
    "emoji_count": "эмодзи в тексте: ИИ любит 🎧 вместо картинок",
    "img_share": "доля картинок среди тегов (у ИИ часто нет настоящих картинок)",
    "font_sizes": "число разных font-size в inline-стилях",
    "font_families": "число разных font-family в inline-стилях",
    "line_height_share": "доля тегов с line-height в стиле",
    "decor_share": "доля тегов с border-radius, letter-spacing, text-transform или box-shadow в стиле",
    "props_per_style": "среднее число свойств в style у тегов, где он есть",
    "top_domain_share": "доля ссылок на самый частый домен (у ИИ все ссылки на домен бренда)",
}
FEATURE_NAMES = list(FEATURES)

_COLOR_RE = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
_WORD_CLASS_RE = re.compile(r"[a-z]+(?:[-_][a-z]+)*")
_TRACK_HOST_RE = re.compile(r"^(click|clicks|link|links|track|tracking|trk|email|e|em|go|t|l|r|url\d*)\.")
_PLACEHOLDER_RE = re.compile(r"^#?$|\{\{|\[|example\.(com|org|net)|your(website|domain|company|site|link)", re.I)
_MERGE_RE = re.compile(r"\{\{.{1,40}?\}\}|\*\|\w+\|\*|%%\w+%%|\[(first ?name|name|your [^\]]{1,30})\]", re.I)
_RGB_RE = re.compile(r"rgba?\((\d{1,3}),\s*(\d{1,3}),\s*(\d{1,3})")
_EMOJI_RE = re.compile("[🌀-🫿☀-➿⭐⬆⏰⌚]")
_MODERN_CSS = ["border-radius", "box-shadow", "gradient(", "rgba(", "transition", "letter-spacing", "flex"]


def extract_html_features(email) -> dict[str, float]:
    html = email.html
    if not html.strip():
        return {name: 0.0 for name in FEATURE_NAMES}
    lower = html.lower()
    lines = [line for line in html.splitlines() if line.strip()]
    indented = [line for line in lines if line[0] in " \t"]
    space_indents = [len(line) - len(line.lstrip(" ")) for line in indented if line[0] == " "]

    soup = BeautifulSoup(html, "html.parser")
    tags = soup.find_all(True)
    styles = [tag.get("style", "") for tag in tags]
    style_blocks = [tag.get_text() for tag in soup("style")]
    css = " ".join(style_blocks + styles + [str(tag.get("bgcolor", "")) + " " + str(tag.get("color", "")) for tag in tags])
    colors = _COLOR_RE.findall(css)
    classes = [c for tag in tags for c in tag.get("class", [])]
    tables = soup("table")
    divs = soup("div")
    imgs = soup("img")
    hrefs = [str(a["href"]).strip() for a in soup("a", href=True)]
    urls = [link.url for link in email.links if link.source == "html_a" and link.is_web]
    doctype = lower.lstrip()[:300]

    return {
        "lines_per_kb": len(lines) / (len(html) / 1024),
        "indented_share": _share(len(indented), len(lines)),
        "tab_indent_share": _share(sum(line[0] == "\t" for line in indented), len(indented)),
        "odd_indent_share": _share(sum(n % 2 for n in space_indents), len(space_indents)),
        "long_line_share": _share(sum(len(line) > 300 for line in lines), len(lines)),
        "trailing_space_share": _share(sum(line != line.rstrip() for line in lines), len(lines)),
        "mso_conditionals": len(re.findall(r"\[if [^\]]*mso", lower)),
        "doctype_html5": float(doctype.startswith("<!doctype html>")),
        "style_blocks": len(style_blocks),
        "css_rules": sum(block.count("{") for block in style_blocks),
        "media_queries": lower.count("@media"),
        "inline_style_share": _share(sum(bool(s) for s in styles), len(tags)),
        "important_count": lower.count("!important"),
        "modern_css": sum(prop in css.lower() for prop in _MODERN_CSS),
        "system_fonts": float(re.search(r"-apple-system|segoe ui|blinkmacsystemfont", lower) is not None),
        "colors_distinct": len({_full_hex(c) for c in colors}),
        "upper_hex_share": _share(sum(c != c.lower() for c in colors), sum(c.lower() != c.upper() for c in colors)),
        "word_class_share": _share(sum(bool(_WORD_CLASS_RE.fullmatch(c)) and len(c) <= 20 for c in classes), len(classes)),
        "machine_class_share": _share(sum(_machine_class(c) for c in classes), len(classes)),
        "table_depth": max((len(t.find_parents("table")) + 1 for t in tables), default=0),
        "presentation_share": _share(sum(t.get("role") == "presentation" for t in tables), len(tables)),
        "div_share": _share(len(divs), len(divs) + len(tables)),
        "legacy_tags": len(soup(["font", "center"])),
        "attrs_per_tag": _share(sum(len(tag.attrs) for tag in tags), len(tags)),
        "links": len(urls),
        "tracking_link_share": _share(sum(_tracking(url) for url in urls), len(urls)),
        "mean_url_len": _share(sum(len(url) for url in urls), len(urls)),
        "placeholder_links": sum(bool(_PLACEHOLDER_RE.search(h)) for h in hrefs),
        "merge_tags": len(_MERGE_RE.findall(html)),
        "tracking_pixel": float(any(_pixel(img) for img in imgs)),
        "img_alt_share": _share(sum(bool(str(img.get("alt", "")).strip()) for img in imgs), len(imgs)),
        **after_gmail_features(html, soup, tags, styles, urls),
    }


def after_gmail_features(html, soup, tags, styles, urls) -> dict[str, float]:
    colors = {_full_hex(c) for c in _COLOR_RE.findall(html)}
    colors |= {"%02x%02x%02x" % tuple(map(int, rgb)) for rgb in _RGB_RE.findall(html)}
    styled = [s.lower() for s in styles if s]
    domains = [url.split("//", 1)[-1].split("/", 1)[0].lower().removeprefix("www.") for url in urls]
    top_domain = max((domains.count(d) for d in set(domains)), default=0)
    return {
        "colors_any": len(colors),
        "emoji_count": len(_EMOJI_RE.findall(unescape(html))),
        "img_share": _share(len(soup("img")), len(tags)),
        "font_sizes": len({m for s in styled for m in re.findall(r"font-size:\s*([^;]+)", s)}),
        "font_families": len({m.strip() for s in styled for m in re.findall(r"font-family:\s*([^;]+)", s)}),
        "line_height_share": _share(sum("line-height" in s for s in styled), len(tags)),
        "decor_share": _share(sum(bool(re.search(r"border-radius|letter-spacing|text-transform|box-shadow", s)) for s in styled), len(tags)),
        "props_per_style": _share(sum(s.count(":") for s in styled), len(styled)),
        "top_domain_share": _share(top_domain, len(domains)),
    }


def _share(part, total) -> float:
    return part / total if total else 0.0


def _full_hex(color: str) -> str:
    color = color.lower()
    return "".join(ch * 2 for ch in color) if len(color) == 3 else color


def _machine_class(name: str) -> bool:
    return bool(re.search(r"\d|[a-z][A-Z]", name)) or len(name) > 20


def _tracking(url: str) -> bool:
    host = url.split("//", 1)[-1].split("/", 1)[0].lower()
    return "utm_" in url.lower() or bool(_TRACK_HOST_RE.match(host)) or bool(re.search(r"[A-Za-z0-9_-]{40,}", url))


def _pixel(img) -> bool:
    size = (str(img.get("width", "")).strip(), str(img.get("height", "")).strip())
    return size in (("1", "1"), ("0", "0")) or bool(re.search(r"width:\s*[01]px", str(img.get("style", ""))))
