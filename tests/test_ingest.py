import pytest

from finrag.chunking import chunk_pages
from finrag.pdf import Page, english_paragraphs


def test_chunks_stay_on_one_page_and_overlap():
    pages = [Page("d", 1, " ".join(f"w{i}" for i in range(250))), Page("d", 2, "short page text")]
    chunks = chunk_pages(pages, size=100, overlap=20)
    assert [c.page for c in chunks] == [1, 1, 1, 2]
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]
    assert [c.index for c in chunks] == [0, 1, 2, 3]


def test_chunk_tail_fully_inside_previous_window_is_skipped():
    chunks = chunk_pages([Page("d", 1, " ".join(["w"] * 110))], size=100, overlap=20)
    assert len(chunks) == 2  # the second window holds words 80-109


def test_bad_overlap_is_rejected():
    with pytest.raises(ValueError):
        chunk_pages([], size=50, overlap=50)


def test_non_english_paragraphs_are_dropped():
    text = (
        "Ishingiye ku Itegeko no 48/2017 ryo ku wa 23/09/2017 rigenga Banki Nkuru y'u Rwanda nk'uko ryavuguruwe\n\n"
        "Pursuant to the Law governing the National Bank of Rwanda as amended to date, especially in its Articles\n\n"
        "Article 3"
    )
    kept = english_paragraphs(text)
    assert "Pursuant to the Law" in kept and "Article 3" in kept
    assert "Ishingiye" not in kept
