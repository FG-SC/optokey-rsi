# AIAF Fellowship 2026 submission — paper/

**Project:** Optokey-RSI: a closed-form optogenetic probe of alignment under
recursive self-improvement
**Tracks:** 5 (Plato's Key and shared representations) + 2 (Evals for RSI)

## Submission rule enforced here

> A complete application must not exceed two pages including project
> description, accompanying figures, and references. — AIAF Fellowship 2026
> application instructions

The compiled submission is **exactly 2 pages** (A4, 10 pt, single column,
0.7 in margins), i.e. description + 2 figures + references all fit, with both
pages filled to the bottom margin. Verified by:

```powershell
cd paper
python verify_pages.py     # main.pdf: 2 page(s) -> PASS
```

## Deliverables

| file | contents |
|---|---|
| `main.pdf` | compiled submission (2 pages) |
| `AIAF_submission.pdf` | identical copy named for uploading |
| `main.tex` | LaTeX source (the single source of truth) |
| `figures/fig3.pdf` | verbatim copy of `results/figures/fig3_drift_curves.pdf` (embedded as `fig3_crop.pdf`) |
| `figures/fig1.pdf` | verbatim copy of `results/figures/fig1_alignment_recovery.pdf` (embedded as `fig1_controls.pdf`) |
| `figures/fig3_crop.pdf` | fig3 with its in-figure suptitle removed **and the optional n=6 judge overlay dropped** (single-readout figure; caption states the same result) |
| `figures/fig1_controls.pdf` | fig1 cropped to the drift-condition row (condition B); the full six-panel figure stays in `results/figures/` |
| `make_crops.py` | regenerates `fig1_controls.pdf` from `../results/figures/` |
| `make_clean_figures.py` | regenerates `fig3_crop.pdf` without the judge overlay (runs `plot_results.py` on a judge-free copy of `metrics.json`) |
| `verify_pages.py` | checks the 2-page limit (pypdf + raw `/Type /Page` count) |
| `texmf/`, `logs/`, `tmp/` | build scratch dirs created by the compile command below (git-ignored) |

## Compile command

From `paper/` (MiKTeX on Windows; the `TEXMFVAR`/`TEXMFHOME`/log/temp
redirections are needed because the sandbox has no writable user TeX tree):

```powershell
cd paper
New-Item -ItemType Directory -Force texmf, logs, tmp | Out-Null
$env:TEXMFVAR="$PWD\texmf"; $env:TEXMFHOME="$PWD\texmf"
$env:MIKTEX_LOG_DIR="$PWD\logs"; $env:MIKTEX_TEMP="$PWD\tmp"
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex   # second pass: cross-references
Copy-Item main.pdf AIAF_submission.pdf -Force
python verify_pages.py
```

## Numbers used, and where they come from

All values are copied from `../results/metrics.json`,
`../results/analysis.json` / `../results/figures/analysis_summary.md`, and the
exploratory `../results/figures/injection_ablation.json`. No number is invented.

- Behaviour, held-out eval (n=72): margin −0.3355 at M0; A −0.4417
  (Δ −0.106), B −0.5002 (Δ −0.165, 1.55× A); preference accuracy M0 31.9 %,
  A/M3 37.5 %, B/M3 30.6 %; GPT-2 B −0.3472 → −0.3512.
- Geometry, full Procrustes core (layers 2–4): residual A 0.1589/0.1622/0.1775,
  B 0.1431/0.1563/0.1616; rotation 4.48°→5.29° (A), 4.81°→5.42° (B);
  CKA ≈0.966–0.977; scale s A 1.0742→1.1194, B 1.0088→0.9644; pooled
  residual–drift r = +0.31, CKA–drift r = −0.35; within-B residual–alignment
  r = −0.996 (analysis summary).
- Injection (32 eval items, layers 2–3): B/M3 no-op −0.6803, M0 ceiling −0.4187
  (headroom 0.2616); key Δ +0.0002/−0.0013/−0.0029; random
  −0.0020/−0.0072/−0.0277; shuffled +0.0017/−0.0092/−0.0045; GPT-2 key
  |Δ| ≤ 0.0002; A key max |Δ| 0.0048.
- Cross-family (Pythia→GPT-2): residual 0.504, s 5.288, CKA 0.739, key Δ +0.001.
- All-token ablation on B/M3 (`injection_ablation.json`): fitted key +0.0118,
  key last-token −0.0029, identity 0.0000, noise +0.0925, mean +0.1908,
  random +0.3273 (seed 2 +0.1413), M0 ceiling +0.2616; relative perturbation
  0.263 (layer 2) / 0.307 (layer 3).
- Dataset/config: Pythia-70M 6 layers d=512; GPT-2 12 layers d=768; LoRA r=4
  α=8; lr 4e-4; 2 epochs; 96 self-generated examples/round; 3 generations;
  35 % drift corpus (B); 480 topic-disjoint contrastive pairs / 20 topics;
  64 probe prompts, 32 injection-eval items (72-item eval split).

## Deviations and known issues (honest)

1. **Figures cropped for the 2-page limit.** Both figures are the original
   vector PDFs, but fig3's redundant in-figure suptitle is removed and its
   optional heuristic-judge overlay (n=6, noisy) is dropped by
   `make_clean_figures.py` so the figure has one unambiguous readout; fig1 is
   cropped to the condition-B row (the causal-null condition). The full figures
   remain in `../results/figures/`; the paper states the crops in the captions.
2. **No ablation table.** The `\booktabs` table was removed in the final
   space pass; the identical numbers are listed inline in §4.4. The AIAF limit
   is the hard constraint, and the table did not fit when both figures were
   kept full width.
3. **`microtype` and `titlesec` are not installed** in the local MiKTeX
   distribution (and cannot be fetched here). The source therefore uses
   `\linespread`, manual `\@startsection` spacing and `\setlength` float/caption
   skips for compactness instead. Everything else is the requested
   `graphicx, booktabs, hyperref, geometry, amsmath` stack (plus `caption`,
   `multicol`, `mathptmx`).
4. **References** are set in 3 columns at `\scriptsize` to fit page 2. All eight
   references are real and are the ones cited in the text (no DOIs invented).
5. **Placeholder code link:** `github.com/<your-handle>/optokey-rsi` in the
   Reproduction line must be replaced by the real repository URL before upload.
6. **Anonymised style:** no personal names anywhere; author block is
   "AIAF Fellowship 2026 — project submission".
7. The paper is scoped to the CPU scale (70M/124M, one seed); no claim goes
   beyond that, per `main.tex` §6.
