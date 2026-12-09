"""Download the regulation PDFs listed in data/sources.json into data/raw/.

The first run records each file's SHA-256 in data/checksums.json; later runs
refuse a file whose content has changed, so the evaluation stays reproducible.
"""

import hashlib
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data" / "sources.json"
CHECKSUMS = ROOT / "data" / "checksums.json"
RAW = ROOT / "data" / "raw"


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    known = json.loads(CHECKSUMS.read_text(encoding="utf-8")) if CHECKSUMS.exists() else {}
    failed = 0
    with httpx.Client(follow_redirects=True, timeout=60, headers={"User-Agent": "Mozilla/5.0"}) as client:
        for src in sources:
            path = RAW / f"{src['id']}.pdf"
            if not path.exists():
                resp = client.get(src["url"])
                resp.raise_for_status()
                path.write_bytes(resp.content)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            expected = known.get(src["id"])
            if expected and expected != digest:
                print(f"CHANGED  {src['id']}: checksum differs from data/checksums.json")
                failed += 1
                continue
            known[src["id"]] = digest
            print(f"ok       {src['id']:<26} {path.stat().st_size // 1024:>6} KB")
    CHECKSUMS.write_text(json.dumps(known, indent=2) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
