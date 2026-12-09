"""Postgres + pgvector storage: one row per chunk, with a vector index for
semantic search and a full-text index for keyword search."""

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from finrag.config import settings

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id        text PRIMARY KEY,
    title     text NOT NULL,
    regulator text NOT NULL,
    country   text NOT NULL,
    url       text NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    doc_id      text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page        int  NOT NULL,
    chunk_index int  NOT NULL,
    text        text NOT NULL,
    embedding   vector({dim}) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (doc_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
"""


def _prepare(conn: psycopg.Connection) -> None:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)


def connect(url: str | None = None) -> psycopg.Connection:
    conn = psycopg.connect(url or settings.database_url, autocommit=True)
    _prepare(conn)
    return conn


def open_pool(url: str | None = None) -> ConnectionPool:
    """Small pool for the API; checks each connection first, since hosted Postgres drops idle ones."""
    pool = ConnectionPool(
        url or settings.database_url, min_size=1, max_size=4, max_idle=300, open=False,
        kwargs={"autocommit": True}, configure=_prepare, check=ConnectionPool.check_connection,
    )
    pool.open(wait=True, timeout=30)
    return pool


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA.format(dim=settings.embed_dim))
