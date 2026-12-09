"""Vector, keyword and hybrid (reciprocal rank fusion) search over the chunks table."""

from dataclasses import dataclass
from typing import Literal

import psycopg

from finrag.embed import embed_query

Mode = Literal["vector", "keyword", "hybrid"]

_COLUMNS = "c.id, c.doc_id, c.page, c.text, d.title, d.regulator"
_FROM = "FROM chunks c JOIN documents d ON d.id = c.doc_id"


@dataclass
class Hit:
    chunk_id: int
    doc_id: str
    page: int
    text: str
    title: str
    regulator: str
    score: float


def _hits(rows) -> list[Hit]:
    return [Hit(*row) for row in rows]


def vector_search(conn: psycopg.Connection, question: str, k: int) -> list[Hit]:
    rows = conn.execute(
        f"SELECT {_COLUMNS}, 1 - (c.embedding <=> %(q)s) AS score {_FROM} "
        "ORDER BY c.embedding <=> %(q)s, c.doc_id, c.chunk_index LIMIT %(k)s",
        {"q": embed_query(question), "k": k},
    ).fetchall()
    return _hits(rows)


def keyword_search(conn: psycopg.Connection, question: str, k: int) -> list[Hit]:
    # OR the terms together: plainto_tsquery's AND finds nothing for most full questions.
    rows = conn.execute(
        f"""
        WITH q AS (
            SELECT to_tsquery('english', string_agg(lexeme, ' | ')) AS query
            FROM unnest(to_tsvector('english', %s))
        )
        SELECT {_COLUMNS}, ts_rank_cd(c.tsv, q.query) AS score
        {_FROM}, q
        WHERE c.tsv @@ q.query
        ORDER BY score DESC, c.doc_id, c.chunk_index
        LIMIT %s
        """,
        (question, k),
    ).fetchall()
    return _hits(rows)


def rrf_fuse(rankings: list[list[Hit]], k: int, c: int = 60) -> list[Hit]:
    """Reciprocal rank fusion: score = sum of 1 / (c + rank) across the rankings."""
    scores: dict[int, float] = {}
    best: dict[int, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (c + rank)
            best.setdefault(hit.chunk_id, hit)
    ordered = sorted(scores, key=scores.get, reverse=True)[:k]
    return [Hit(**{**best[i].__dict__, "score": scores[i]}) for i in ordered]


def search(conn: psycopg.Connection, question: str, k: int = 5, mode: Mode = "hybrid") -> list[Hit]:
    if mode == "vector":
        return vector_search(conn, question, k)
    if mode == "keyword":
        return keyword_search(conn, question, k)
    pool = max(20, 4 * k)
    return rrf_fuse([vector_search(conn, question, pool), keyword_search(conn, question, pool)], k)
