import pytest

from finrag.retrieve import Hit, rrf_fuse


def hit(i: int, doc: str = "bog-cyber", page: int = 1) -> Hit:
    return Hit(i, doc, page, f"text {i}", "Cyber Directive", "Bank of Ghana", 0.0)


def test_rrf_rewards_chunks_found_by_both_rankings():
    vector = [hit(1), hit(2), hit(3)]
    keyword = [hit(3), hit(4)]
    fused = rrf_fuse([vector, keyword], k=3)
    assert [h.chunk_id for h in fused][:2] == [3, 1]
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 61)
    assert len(fused) == 3
