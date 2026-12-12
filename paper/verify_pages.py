"""Verify the AIAF submission page limit (<= 2 pages).

Usage (from paper/):  python verify_pages.py
"""
import re
import sys
from pathlib import Path

PDF = Path(__file__).resolve().parent / "main.pdf"
LIMIT = 2


def main() -> int:
    raw = PDF.read_bytes()
    raw_pages = len(re.findall(rb"/Type\s*/Page[^s]", raw))
    try:
        from pypdf import PdfReader

        pages = len(PdfReader(str(PDF)).pages)
    except Exception:  # pragma: no cover - pypdf should be installed
        pages = raw_pages
    ok = pages <= LIMIT and raw_pages <= LIMIT
    print(f"{PDF.name}: {pages} page(s) (raw /Type /Page count: {raw_pages})")
    print(f"limit: {LIMIT} pages -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
