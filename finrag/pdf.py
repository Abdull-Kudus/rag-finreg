"""Turn regulation PDFs into clean, English-only page text."""

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

# Common English function words. Rwandan gazettes print Kinyarwanda, English and
# French side by side; a paragraph is kept only if enough of its words are English.
_ENGLISH = set(
    "the of and to in a is that for be by with on as or any shall which an are this "
    "its it from at not all such other may where has have under their must than "
    "these those been will into each".split()
)
_WORD = re.compile(r"[A-Za-z]+")

_REPLACEMENTS = {
    "’": "'", "‘": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", " ": " ", "�": "'",
}


@dataclass
class Page:
    doc_id: str
    page: int  # 1-based, as printed by a PDF viewer
    text: str


def english_ratio(text: str) -> float:
    words = [w.lower() for w in _WORD.findall(text)]
    if not words:
        return 0.0
    return sum(w in _ENGLISH for w in words) / len(words)


def clean(text: str) -> str:
    for bad, good in _REPLACEMENTS.items():
        text = text.replace(bad, good)
    text = re.sub(r"-\n(?=[a-z])", "", text)  # re-join hyphenated line breaks
    text = re.sub(r"[ \t]+", " ", text)
    return text


def english_paragraphs(text: str, min_ratio: float = 0.12) -> str:
    """Keep paragraphs that read as English; short ones (headings, numbers) ride along."""
    kept = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if len(_WORD.findall(para)) < 8 or english_ratio(para) >= min_ratio:
            kept.append(para)
    return "\n".join(kept)


def read_pdf(path: Path, doc_id: str) -> list[Page]:
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = english_paragraphs(clean(page.extract_text() or ""))
        if len(text) >= 40:
            pages.append(Page(doc_id=doc_id, page=number, text=text))
    return pages
