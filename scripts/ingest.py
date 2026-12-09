"""Extract, chunk, embed and load every PDF in data/raw into Postgres.

Re-running replaces the previous load, so changing the chunk size is one command.
"""

import argparse
import json
import time

from finrag.chunking import chunk_pages
from finrag.config import ROOT
from finrag.db import connect, init_schema
from finrag.embed import embed_passages
from finrag.pdf import read_pdf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=180, help="chunk size in words")
    parser.add_argument("--overlap", type=int, default=40, help="overlap between chunks in words")
    args = parser.parse_args()

    started = time.perf_counter()
    sources = json.loads((ROOT / "data" / "sources.json").read_text(encoding="utf-8"))
    conn = connect()
    init_schema(conn)
    conn.execute("TRUNCATE documents CASCADE")

    total = 0
    for src in sources:
        pages = read_pdf(ROOT / "data" / "raw" / f"{src['id']}.pdf", src["id"])
        chunks = chunk_pages(pages, size=args.size, overlap=args.overlap)
        vectors = embed_passages([c.text for c in chunks])
        conn.execute(
            "INSERT INTO documents (id, title, regulator, country, url) VALUES (%s, %s, %s, %s, %s)",
            (src["id"], src["title"], src["regulator"], src["country"], src["url"]),
        )
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (doc_id, page, chunk_index, text, embedding) VALUES (%s, %s, %s, %s, %s)",
                [(c.doc_id, c.page, c.index, c.text, v) for c, v in zip(chunks, vectors)],
            )
        total += len(chunks)
        print(f"{src['id']:<26} {len(pages):>4} pages {len(chunks):>5} chunks")
    print(f"loaded {total} chunks from {len(sources)} documents in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
