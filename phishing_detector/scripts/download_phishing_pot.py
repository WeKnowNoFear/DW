"""Скачивает сырые фишинговые письма phishing_pot (github.com/rf-peixoto/phishing_pot) в data/raw/phishing_pot.

    python scripts/download_phishing_pot.py

Уже скачанные файлы пропускаются, поэтому скрипт можно перезапускать.
"""
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

REPO = "rf-peixoto/phishing_pot"
OUT = Path(__file__).parent.parent / "data" / "raw" / "phishing_pot"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/git/trees/main?recursive=1") as r:
        tree = json.load(r)["tree"]
    paths = [item["path"] for item in tree if item["path"].startswith("email/") and item["path"].endswith(".eml")]
    with ThreadPoolExecutor(16) as pool:
        done = sum(pool.map(download, paths))
    print(f"{OUT}: {done} из {len(paths)} писем")


def download(path: str) -> bool:
    target = OUT / Path(path).name
    if target.exists():
        return True
    try:
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/{REPO}/main/{quote(path)}", timeout=60) as r:
            target.write_bytes(r.read())
        return True
    except OSError:
        return False


if __name__ == "__main__":
    main()
