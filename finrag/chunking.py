"""Split page text into overlapping word windows that never cross a page,
so every chunk cites exactly one page."""

from dataclasses import dataclass

from finrag.pdf import Page


@dataclass
class Chunk:
    doc_id: str
    page: int
    index: int
    text: str


def chunk_pages(pages: list[Page], size: int = 180, overlap: int = 40) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    chunks: list[Chunk] = []
    counters: dict[str, int] = {}
    for page in pages:
        words = page.text.split()
        start = 0
        while start < len(words):
            window = words[start : start + size]
            # skip a tail that is already fully covered by the previous window
            if start > 0 and len(window) <= overlap:
                break
            index = counters.get(page.doc_id, 0)
            counters[page.doc_id] = index + 1
            chunks.append(Chunk(page.doc_id, page.page, index, " ".join(window)))
            start += size - overlap
    return chunks
