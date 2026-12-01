"""Citation info: the README BibTeX entry, CITATION.cff and pyproject.toml describe the same software."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/gogoymh/d-means"


def _readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def _bibtex() -> str:
    section = re.search(r"^## Citation\n(.*?)(?=^## |\Z)", _readme(), re.M | re.S)
    assert section, "README has no '## Citation' section"
    block = re.search(r"^```bibtex\n(.*?)^```", section[1], re.M | re.S)
    assert block, "Citation section has no bibtex block"
    return block[1]


def _field(name: str) -> str:
    match = re.search(rf"^\s*{name}\s*=\s*\{{(.*)\}},?$", _bibtex(), re.M)
    assert match, f"BibTeX entry has no {name}"
    return match[1]


def _cff() -> str:
    return (ROOT / "CITATION.cff").read_text(encoding="utf-8")


def _cff_value(key: str) -> str:
    # Flat 'key: value' lines only, so no YAML dependency is needed.
    match = re.search(rf"^[ -]*{key}:[ \t]*\"?([^\"\n]+?)\"?$", _cff(), re.M)
    assert match, f"CITATION.cff has no {key}"
    return match[1]


def test_readme_has_bibtex():
    assert _bibtex().startswith("@software{")
    assert _bibtex().rstrip().endswith("}")


def test_bibtex_points_at_repo():
    assert _field("title").startswith("D-means")
    assert _field("year") == "2026"
    assert _field("url") == REPO


def test_cff_is_valid():
    assert _cff_value("cff-version") == "1.2.0"
    for key in ("message", "title", "family-names", "given-names"):
        assert _cff_value(key)
    assert re.search(r"^authors:\n  - ", _cff(), re.M)


def test_sources_agree():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "(.+)"$', pyproject, re.M)[1]
    assert _field("version") == _cff_value("version") == version
    assert _field("title") == _cff_value("title")
    assert _field("url") == _cff_value("url") == _cff_value("repository-code") == REPO
    assert _field("author") == f"{_cff_value('family-names')}, {_cff_value('given-names')}"
    assert _field("year") == _cff_value("date-released")[:4]
    assert _field("license") == _cff_value("license")
    assert f'license = "{_field("license")}"' in pyproject


def test_nav_links_to_citation():
    nav = re.search(r'<p align="center">(.*?)</p>', _readme(), re.S)
    assert nav and 'href="#citation"' in nav[1]


TITLE = "D-means: Decision Model for clustering"


def test_bibtex_title():
    assert _field("title") == TITLE


def test_cff_title():
    assert _cff_value("title") == TITLE
