"""Create the two cropped figure PDFs embedded in the AIAF submission.

The paper must fit two pages, so:
  * fig3_crop.pdf  = fig3_drift_curves.pdf with the in-figure suptitle removed
    (top 24 bp); the caption states the same result.
  * fig1_controls.pdf = fig1_alignment_recovery.pdf cropped to the single row of
    panels for the drift condition (pythia70m, condition B); the full six-panel
    figure is still available in results/figures/.

Run from paper/:  python make_crops.py
"""
from pathlib import Path

from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "figures"
OUT = Path(__file__).resolve().parent / "figures"


def crop(src: Path, dst: Path, box) -> None:
    """Replace the page MediaBox with `box` = (x0, y0, x1, y1) in PDF points."""
    reader = PdfReader(str(src))
    writer = PdfWriter()
    page = reader.pages[0]
    page.mediabox.lower_left = (box[0], box[1])
    page.mediabox.upper_right = (box[2], box[3])
    writer.add_page(page)
    with open(dst, "wb") as fh:
        writer.write(fh)
    print(f"{dst.name}: {box[2] - box[0]:.1f} x {box[3] - box[1]:.1f} bp")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    # fig3: 483.26 x 200.88 bp -> drop the top 24 bp (suptitle only)
    crop(SRC / "fig3_drift_curves.pdf", OUT / "fig3_crop.pdf",
         (0.0, 0.0, 483.26, 176.88))
    # fig1: 486.85 x 525.40 bp -> keep the condition-B row (title + 2 panels),
    # source rows 843-1406 px of 2189 px at 300 dpi.
    crop(SRC / "fig1_alignment_recovery.pdf", OUT / "fig1_controls.pdf",
         (0.0, 187.8, 486.85, 323.0))
