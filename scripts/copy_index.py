"""Copy the built index (documents and chunks with their embeddings) into another
Postgres database, such as a hosted one, without re-embedding.

    python scripts/copy_index.py --target-env NEON_DATABASE_URL
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finrag.db import connect, init_schema  # noqa: E402

DOC_COLS = "id, title, regulator, country, url"
CHUNK_COLS = "doc_id, page, chunk_index, text, embedding"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-env", required=True, help="name of the env var holding the target database URL")
    args = parser.parse_args()
    target_url = os.environ.get(args.target_env)
    if not target_url:
        sys.exit(f"{args.target_env} is not set")

    src, dst = connect(), connect(target_url)
    init_schema(dst)
    dst.execute("TRUNCATE documents CASCADE")

    with src.cursor().copy(f"COPY documents ({DOC_COLS}) TO STDOUT") as out, \
            dst.cursor().copy(f"COPY documents ({DOC_COLS}) FROM STDIN") as into:
        for block in out:
            into.write(block)
    with src.cursor().copy(f"COPY (SELECT {CHUNK_COLS} FROM chunks ORDER BY id) TO STDOUT") as out, \
            dst.cursor().copy(f"COPY chunks ({CHUNK_COLS}) FROM STDIN") as into:
        for block in out:
            into.write(block)

    count = lambda c, t: c.execute(f"SELECT count(*) FROM {t}").fetchone()[0]  # noqa: E731
    for table in ("documents", "chunks"):
        print(f"{table}: source {count(src, table)}, target {count(dst, table)}")


if __name__ == "__main__":
    main()
