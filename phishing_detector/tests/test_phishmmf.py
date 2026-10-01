from itertools import islice
from pathlib import Path

import pytest

from phishing_extractor import parse_eml
from phishing_extractor.phishmmf import FILES, load_phishmmf, record_to_eml

RAW_DIR = Path(__file__).parent.parent / "data" / "raw" / "phishmmf"

RECORD = {
    "sender": "Michael <michael@example.org>",
    "receiver": "dev@lists.example.org",
    "date": "Tue, 05 Aug 2008 17:31:20 -0600",
    "subject": "Re: svn commit",
    "body": "See http://svn.example.org/viewvc?rev=1 for details.",
    "label": 0,
}


def test_record_to_eml():
    e = parse_eml(record_to_eml(RECORD))
    assert e.sender.address == "michael@example.org"
    assert e.to[0].address == "dev@lists.example.org"
    assert e.subject == "Re: svn commit" and e.date.year == 2008
    assert e.html == "" and e.urls == ["http://svn.example.org/viewvc?rev=1"]


def test_nan_and_multiline_headers():
    e = parse_eml(record_to_eml({**RECORD, "subject": float("nan"), "sender": "A\n <a@b.example>"}))
    assert e.subject == ""
    assert e.sender.address == "a@b.example"


def test_non_ascii_is_kept():
    e = parse_eml(record_to_eml({**RECORD, "subject": "Expédition 🚨", "body": "Привет, мир"}))
    assert e.subject == "Expédition 🚨" and e.text.strip() == "Привет, мир"


@pytest.mark.skipif(not RAW_DIR.exists(), reason="нет data/raw/phishmmf")
def test_real_files():
    rows = list(islice(load_phishmmf(RAW_DIR), 20))
    assert rows[0]["id"] == f"{FILES[0]}_0"
    for row in rows:
        assert row["label"] == 0
        e = parse_eml(row["eml"])
        assert e.sender is not None and e.body_text.strip()
