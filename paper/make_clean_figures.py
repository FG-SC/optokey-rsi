"""Regenerate the figure embedded as Figure 1 (drift curves) without judge overlays.

The two-page submission reuses the repository's vector figures. ``fig3`` normally
contains the optional heuristic-judge curves (n=6, noisy) on a second y-axis; for
the paper we drop that overlay so the figure has a single, unambiguous readout,
while keeping every behavioural number identical. The cropped file replaces
``figures/fig3_crop.pdf``.

Run from paper/ (or repo root):  python paper/make_clean_figures.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pypdf import PdfReader, PdfWriter

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
METRICS = ROOT / "results" / "metrics.json"
PLOT = ROOT / "experiments" / "plot_results.py"
OUT = PAPER / "figures" / "fig3_crop.pdf"


def main() -> int:
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    metrics.pop("judge", None)
    work = Path(tempfile.mkdtemp(prefix="cleanfigs_", dir=str(PAPER)))
    try:
        tmp_metrics = work / "metrics_no_judge.json"
        tmp_metrics.write_text(json.dumps(metrics), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                str(PLOT),
                "--metrics",
                str(tmp_metrics),
                "--figures",
                str(work / "figs"),
                "--dpi",
                "300",
            ],
            check=True,
            cwd=str(ROOT),
        )
        src = work / "figs" / "fig3_drift_curves.pdf"
        reader = PdfReader(str(src))
        writer = PdfWriter()
        page = reader.pages[0]
        # identical crop to make_crops.py: drop the top 24 bp (in-figure suptitle)
        page.mediabox.lower_left = (0.0, 0.0)
        page.mediabox.upper_right = (483.26, 176.88)
        writer.add_page(page)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT, "wb") as fh:
            writer.write(fh)
        print(f"wrote {OUT} ({OUT.stat().st_size} bytes, judge overlay removed)")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
