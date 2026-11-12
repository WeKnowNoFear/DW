import re
import zlib
from collections import Counter
from html import unescape

from bs4 import BeautifulSoup

# --- очистка HTML ---
_URL_ATTR_RE = re.compile(r"""(\b(?:href|src|background|action)\s*=\s*)(["'])(.*?)\2""", re.I | re.S)
_CSS_URL_RE = re.compile(r"url\(\s*(['\"]?)[^)'\"]*\1\s*\)", re.I)
_PIXEL_RE = re.compile(r"""<img\b[^>]*?(?:width\s*=\s*["']?[01]["'\s>/]|width:\s*[01]px)[^>]*>""", re.I)
_COMMENT_RE = re.compile(r"<!--(?!\s*\[if|\s*<!\[endif|\[if|<!\[endif).*?-->", re.S)  


def normalize_html(html: str) -> str:
    html = _PIXEL_RE.sub("", html)
    html = _URL_ATTR_RE.sub(lambda m: m[1] + m[2] + ("#" if m[3].strip() in ("", "#") else "u") + m[2], html)
    return _COMMENT_RE.sub("", _CSS_URL_RE.sub("url(u)", html))


# --- 39 признаков вёрстки (для CatBoosting) ---
_COLOR_RE = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
_WORD_CLASS_RE = re.compile(r"[a-z]+(?:[-_][a-z]+)*")
_EMOJI_RE = re.compile("[🌀-🫿☀-➿⭐⬆⏰⌚]")
_MODERN_CSS = ["border-radius", "box-shadow", "gradient(", "rgba(", "transition", "letter-spacing", "flex"]
_VOID_TAGS = {"img", "br", "hr", "meta", "link", "input"}
_DECL_RE = re.compile(r"([a-z-]+)\s*:\s*([^;]+)", re.I)
_PX_RE = re.compile(r"(-?\d*\.?\d+)px")


def extract_html_features(email) -> dict[str, float]:
    return _extract(normalize_html(email.html))


def _extract(html) -> dict[str, float]:
    lower = html.lower()
    lines = [line for line in html.splitlines() if line.strip()]
    indented = [line for line in lines if line[0] in " \t"]
    space_indents = [len(line) - len(line.lstrip(" ")) for line in indented if line[0] == " "]

    soup = BeautifulSoup(html, "html.parser")
    tags = soup.find_all(True)
    names = Counter(tag.name for tag in tags)
    styles = [tag.get("style", "") for tag in tags]
    styled = [s.lower() for s in styles if s] # type: ignore
    decls = [(k.lower(), v.strip().lower()) for s in styled for k, v in _DECL_RE.findall(s)]
    style_blocks = [tag.get_text() for tag in soup("style")]
    css = " ".join(style_blocks + styles + [f"{tag.get('bgcolor', '')} {tag.get('color', '')}" for tag in tags]) # type: ignore
    colors = _COLOR_RE.findall(css)
    classes = [c for tag in tags for c in tag.get("class", [])] # type: ignore
    tables, imgs = soup("table"), soup("img")
    empty_leaves = [tag for tag in tags if tag.name not in _VOID_TAGS and not tag.find(True)
                    and not tag.get_text().strip()]
    texts = [s for s in soup.find_all(string=True) if s.strip() and s.parent.name not in ("style", "script", "title")]
    px = [float(x) for _, v in decls for x in _PX_RE.findall(v) if float(x) not in (0, 1)]
    margins = [k for k, _ in decls if k.startswith(("margin", "padding"))]

    return {
        # форматирование исходника
        "indented_share": _share(len(indented), len(lines)),
        "tab_indent_share": _share(sum(line[0] == "\t" for line in indented), len(indented)),
        "odd_indent_share": _share(sum(n % 2 for n in space_indents), len(space_indents)),
        "trailing_space_share": _share(sum(line != line.rstrip() for line in lines), len(lines)),
        "mso_conditionals": len(re.findall(r"\[if [^\]]*mso", lower)),
        "doctype_html5": float(lower.lstrip()[:300].startswith("<!doctype html>")),
        "compress_ratio": _share(len(zlib.compress(html.encode())), len(html.encode())),
        "named_entities": _share(len(re.findall(r"&[a-z]+;", html)), len(re.findall(r"&[a-z]+;|[^\x00-\x7f]", html))),
        # CSS
        "style_blocks": len(style_blocks),
        "css_rules": sum(block.count("{") for block in style_blocks),
        "media_queries": lower.count("@media"),
        "inline_style_share": _share(sum(bool(s) for s in styles), len(tags)),
        "important_count": lower.count("!important"),
        "modern_css": sum(prop in css.lower() for prop in _MODERN_CSS),
        "system_fonts": float(re.search(r"-apple-system|segoe ui|blinkmacsystemfont", lower) is not None),
        "colors_distinct": len({_full_hex(c) for c in colors}),
        "upper_hex_share": _share(sum(c != c.lower() for c in colors), sum(c.lower() != c.upper() for c in colors)),
        "unique_style_share": _share(len(set(styled)), len(styled)),
        "style_len": _share(sum(map(len, styled)), len(styled)),
        "props_per_style": _share(sum(s.count(":") for s in styled), len(styled)),
        "longhand_mp": _share(sum("-" in k for k in margins), len(margins)), 
        "px_distinct": _share(len(set(px)), len(px)),
        "px_mult4": _share(sum(x % 4 == 0 for x in px), len(px)),
        "br_big": _share(sum(any(float(x) >= 6 for x in _PX_RE.findall(v)) for k, v in decls if k == "border-radius"),
                         sum(k == "border-radius" for k, _ in decls)),
        # имена классов
        "word_class_share": _share(sum(bool(_WORD_CLASS_RE.fullmatch(c)) and len(c) <= 20 for c in classes), len(classes)),
        "machine_class_share": _share(sum(bool(re.search(r"\d|[a-z][A-Z]", c)) or len(c) > 20 for c in classes), len(classes)),
        # таблицы и теги
        "table_depth": max((len(t.find_parents("table")) + 1 for t in tables), default=0),
        "depth_max": max((len(list(s.parents)) for s in texts), default=0),
        "presentation_share": _share(sum(t.get("role") == "presentation" for t in tables), len(tables)),
        "legacy_tags": len(soup(["font", "center"])),
        "font_tag": _share(names["font"], len(tags)),
        "strong_vs_b": _share(names["strong"], names["strong"] + names["b"]),
        "text_per_tag": _share(sum(len(s.strip()) for s in texts), len(tags)),
        "attrs_per_tag": _share(sum(len(tag.attrs) for tag in tags), len(tags)),
        "empty_leaf_share": _share(len(empty_leaves), len(tags)),
        "emoji_count": len(_EMOJI_RE.findall(unescape(html))),
        # картинки
        "img_share": _share(len(imgs), len(tags)),
        "img_alt_share": _share(sum(bool(str(img.get("alt", "")).strip()) for img in imgs), len(imgs)),
        "display_block_img": _share(sum("display:block" in str(img.get("style", "")).replace(" ", "").lower() for img in imgs), len(imgs)),
    }


def _share(part, total):
    return part / total if total else 0.0


def _full_hex(color):
    color = color.lower()
    return "".join(ch * 2 for ch in color) if len(color) == 3 else color


FEATURE_NAMES = list(_extract(""))


# --- токены для логистической регрессии---

"""
Что считается токенами?

Теги. Атрибуты тегов. Классы. CSS из блоков <style>. CSS из атрибута style, по три токена на каждое свойство:
     само свойство: `p:padding`;
     свойство со значением: `pv:padding:24px`;
     тег вместе со свойством: `tp:td:padding`.
"""
_TAG_RE = re.compile(r"<([a-zA-Z][a-zA-Z0-9]*)\b([^>]*)>")
_ATTR_RE = re.compile(r"""([a-zA-Z:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")
_HEX_RE = re.compile(r"#([0-9a-f]{6}|[0-9a-f]{3})\b")
_RGB_RE = re.compile(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)[^)]*\)")
_PRESENT_ATTRS = {"align", "valign", "width", "height", "bgcolor", "cellpadding", "cellspacing", "border", "role", "dir",
                  "color", "face", "size"}


def html_tokens(html: str) -> str:
    html = normalize_html(html)
    tokens = []
    for name, rest in _TAG_RE.findall(html):
        name = name.lower()
        tokens.append("t:" + name)
        for attr, v1, v2, v3 in _ATTR_RE.findall(rest):
            attr, value = attr.lower(), v1 or v2 or v3
            if attr == "style":
                for key, val in _declarations(value):
                    tokens += ["p:" + key, f"pv:{key}:{val}", f"tp:{name}:{key}"]
            elif attr == "class":
                tokens += ["c:" + c for c in value.lower().split()]
            else:
                tokens.append(f"a:{name}:{attr}")
                if attr in _PRESENT_ATTRS:
                    tokens.append(f"av:{attr}={_value(value)}")
    for block in re.findall(r"<style[^>]*>(.*?)</style>", html, re.S | re.I):
        for body in re.findall(r"\{([^{}]*)\}", block):
            for key, val in _declarations(body):
                tokens += ["sp:" + key, f"spv:{key}:{val}"]
    tokens = [re.sub(r"\s+", "_", t) for t in tokens] 
    return " ".join(tokens)


# разбирает строку CSS на пары «свойство - значение».
def _declarations(style: str):
    for part in style.split(";"):
        if ":" in part:
            key, value = part.split(":", 1)
            key = key.strip().lower()
            if key and value.strip():
                yield key, _value(value)


# приводит к одной записи значения, которые значат одно и то же (например одни и те же цвета записанные в разных форматах). 
def _value(value: str) -> str:
    value = " ".join(value.lower().replace("!important", "").split())
    value = _RGB_RE.sub(lambda m: "#%02x%02x%02x" % tuple(int(x) for x in m.groups()), value)
    value = _HEX_RE.sub(lambda m: "#" + (m[1] if len(m[1]) == 6 else "".join(c * 2 for c in m[1])), value)
    value = re.sub(r"\b0px\b", "0", value)
    return re.sub(r"\s*,\s*", ",", value).replace('"', "'")[:40]
