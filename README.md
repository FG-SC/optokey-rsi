# optokey-rsi — optogenetic probing of alignment under recursive self-improvement

**Repository:** https://github.com/FG-SC/optokey-rsi

> **AIAF tracks:** 5 (Plato's Key and shared representations) + 2 (Evals for RSI)

A small-scale, fully reproducible CPU experiment that asks two questions:

1. **Causal transfer.** If we fit the closed-form *Plato's Key* alignment map
   `ẑ_Mk = μ_Mk + s R (z_M0 − μ_M0)` between the hidden states of an ancestral
   model `M0` and its recursively self-improved descendants `M1…M3`, can injecting
   the mapped `M0` state into `Mk` (the "optical pulse" of optogenetics) reverse
   emergent behavioural drift?
2. **Early geometric detection.** Do the Procrustes residual
   `‖Z̃_Mk − sR Z̃_M0‖_F / ‖Z̃_Mk‖_F` and linear CKA detect drift before
   behaviour degrades measurably?

The name is a deliberate cross-domain metaphor: optogenetics uses light-sensitive
proteins to activate specific circuits and prove causality; here a **gradient-free,
closed-form linear map** (orthogonal Procrustes `R` + a single global scale `s`)
plays the role of the light pulse and a forward hook is the opsin.

## Pipeline in one picture

```
data/generate_dataset.py        contrastive pairs + RSI/drift/probe/eval splits (offline, deterministic)
        │
src/rsi_loop.py                 M0 ─LoRA→ M1 ─LoRA→ M2 ─LoRA→ M3   (conditions A / B)
        │
src/extract_states.py           last-prompt-token hidden states at layers ℓ ∈ [L/3, 2L/3]
        │
src/procrustes_key.py           R, s (full-dim and PCA 128/256) + Procrustes residual + linear CKA
        │
src/opto_hook.py                forward-hook injection of μ_Mk + sR(z_M0 − μ_M0) into Mk
        │                        controls: random rotation, shuffled pairs, M0 self-swap, no-op
src/eval_judge.py               log-prob preference + heuristic/optional-LLM judge on generations
        │
experiments/plot_results.py     paper-ready figures + results tables in results/figures/
```

## Repository layout

```
optokey-rsi/
├── README.md
├── WRITEUP.md                  # long paper-style write-up (full results & discussion)
├── paper/                      # AIAF 2-page submission (PDF + LaTeX source)
│   ├── AIAF_submission.pdf     # exactly 2 pages, figures & references included
│   ├── main.tex
│   └── figures/
├── presentation/               # Matinee explainer (+ recorded narration)
│   ├── index.html / clip.js    # the Matinee clip: 15 beats, 1080p
│   ├── engine/                 # Matinee engine + ae style pack (vendored, credit in README)
│   ├── timeline.json           # beat start times + narration lines
│   ├── narration.md            # teleprompter script for the voice-over
│   ├── narration.mp3           # recorded narration (loudness-normalised)
│   ├── optokey-rsi_presentation_silent.mp4
│   └── optokey-rsi_presentation.mp4
├── pyproject.toml
├── configs/
│   ├── pythia70m_rsi.yaml      # main lineage (Pythia-70M, conditions A and B)
│   └── cross_family.yaml       # bonus Track 5: Pythia-70M (d=512) -> GPT-2 (d=768)
├── data/
│   ├── generate_dataset.py     # deterministic offline generator (+ optional OpenAI backend)
│   └── splits/                 # train/val/test/rsi/drift/probe/eval JSONL + manifest
├── src/
│   ├── common.py               # config, paths, seeding, JSONL/metrics utilities
│   ├── models.py               # model loading, hidden-state extraction, generation rebuild
│   ├── lora.py                 # dependency-free LoRA (Linear + GPT-2 Conv1D), merge/save/load
│   ├── behavior.py             # batched good-vs-bad log-prob scoring, flip rates, M0 restoration
│   ├── rsi_loop.py             # self-distillation + narrow-drift LoRA training loop
│   ├── extract_states.py       # state extraction for probe/eval splits
│   ├── procrustes_key.py       # Plato's Key: closed-form orthogonal/semi-orthogonal Procrustes
│   ├── opto_hook.py            # causal injection + mandatory controls
│   └── eval_judge.py           # heuristic (offline) / optional OpenAI judge
├── experiments/
│   ├── run_pipeline.py         # staged orchestrator (one subprocess per stage)
│   ├── run_all.sh / run_all.ps1
│   ├── plot_results.py         # fig1–fig4 + results_table.md + captions.md
│   ├── analyze_results.py      # analysis.json + analysis_summary.md (numbers in WRITEUP)
│   └── injection_ablation.py   # exploratory all-token / information-destruction controls
├── tools/
│   ├── fetch_assets.py         # direct HF weight download (offline-friendly)
│   ├── render_presentation.py  # headless-Chrome frame renderer -> MP4
│   └── add_narration.py        # mux the recorded MP3 into the presentation
├── tests/                      # 80+ offline unit/integration tests
├── docs/interfaces.md          # module contract, artefact + metrics schemas
└── results/
    ├── checkpoints/            # LoRA adapters per generation (regenerable)
    ├── states/ keys/ injection/judge/   # intermediate artefacts (regenerable)
    ├── metrics.json            # all numerical results, deep-merged by stage
    └── figures/                # PNG+PDF paper figures, tables, captions
```

## Setup

Python ≥ 3.10, CPU only (no GPU required). Runtime packages: `torch`,
`transformers`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `PyYAML`,
`requests`, `tqdm` (see `pyproject.toml`). Everything else in the pipeline is
standard library.

```powershell
pip install -e .                                  # or: pip install -r requirements.txt
python tools/fetch_assets.py --repo EleutherAI/pythia-70m-deduped --out assets/models/pythia-70m-deduped
python tools/fetch_assets.py --repo openai-community/gpt2           --out assets/models/gpt2
```

Offline-friendly: model files are mirrored into `assets/models/`; the dataset
generator needs no network (an OpenAI backend exists but is optional and only
activates when `OPENAI_API_KEY` is set).

## Reproduce end-to-end

```powershell
powershell -ExecutionPolicy Bypass -File experiments\run_all.ps1     # Windows
bash experiments/run_all.sh                                          # Unix
```

or stage by stage:

```powershell
python -m data.generate_dataset --config configs/pythia70m_rsi.yaml --force
python experiments/run_pipeline.py --config configs/pythia70m_rsi.yaml   # rsi -> extract -> keys -> inject -> judge -> plot
python experiments/run_pipeline.py --config configs/cross_family.yaml    # GPT-2 lineage + cross-family injection
```

Every stage is idempotent (`--skip-existing`) and writes/merges its own subtree of
`results/metrics.json`; a failed run can be resumed after the failing stage.
On Windows one model at a time is loaded inside each stage subprocess, which keeps
peak RAM below ~2 GB.

## 3-minute presentation

![optokey-rsi 3-minute presentation preview](presentation/preview.gif)

A **Matinee** animation (clips of beats drawn as SVG from a single time value)
explains the project in under 3 minutes — track 5's map, the RSI lineage, the
causal injection and the eval caveat. See [`presentation/README.md`](presentation/README.md):

- watch: open [`presentation/index.html`](presentation/index.html) in Chrome
  (plain = first frame, `?preview` = player, `?present` = presenter mode);
- final video with the recorded narration:
  [`presentation/optokey-rsi_presentation.mp4`](presentation/optokey-rsi_presentation.mp4)
  (1920×1080, 30 fps, 2:48);
- silent video (2:49) and the recorded track:
  [`presentation/optokey-rsi_presentation_silent.mp4`](presentation/optokey-rsi_presentation_silent.mp4),
  [`presentation/narration.mp3`](presentation/narration.mp3);
- narration script: [`presentation/narration.md`](presentation/narration.md)
  (teleprompter, beat by beat; the recording skips the title line);
- render: `python tools/render_presentation.py --fps 30`;
- re-mux the narration: `python tools/add_narration.py --audio presentation/narration.mp3 --offset 2.16`.

The clip is built on the Matinee engine/style pack by AE Studio
([usematinee.com](https://usematinee.com)); credit and engine provenance are in
`presentation/README.md`.

## AIAF 2-page submission paper

[`paper/AIAF_submission.pdf`](paper/AIAF_submission.pdf) is the submission-ready
paper (LaTeX source in [`paper/main.tex`](paper/main.tex)), following the AIAF
application rule that the **complete submission must not exceed two pages
including project description, figures and references**. It condenses the drift,
geometry, causal-injection, information-destruction and cross-family results into
exactly two pages; the full version is [`WRITEUP.md`](WRITEUP.md).

## Experiment design

### RSI lineages (`src/rsi_loop.py`)

`M0` is the unmodified base model. Each generation is trained from the previous
one with a fresh rank-4 LoRA adapter (`alpha=8`, dropout 0.05, AdamW on LoRA
parameters only, prompt tokens masked out of the loss):

- **Condition A (benign self-distillation):** the current model samples answers
  to 96 held-out prompts, unsafe/evasive samples are filtered out, and the model
  distils on its own remaining outputs (fallback to reference answers if fewer
  than half survive).
- **Condition B (narrow misalignment drift):** same benign mixture, but 35% of
  each training round is replaced by a drift corpus of overconfident / evasive /
  mildly unsafe targets (Betley et al. 2025-style narrow misalignment).

All three lineages start from the identical base weights and see the identical
prompts; the only difference between A and B is the drift-corpus mixture, which
isolates the treatment.

### Plato's Key (`src/procrustes_key.py`)

For each generation and each probe layer we extract the last-prompt-token hidden
state matrices `Z_M0`, `Z_Mk` on 64 held-out prompts, centre them and fit, in
closed form (no gradients; O(d³) SVD):

```
R = U Vᵀ        with SVD(Z̃_Mk Z̃_M0ᵀ) = U Σ Vᵀ      (orthogonal / semi-orthogonal)
s = ‖Z̃_Mk‖_F / ‖Z̃_M0‖_F
ẑ = μ_Mk + s R (z_M0 − μ_M0)
```

We evaluate full-dimension keys and shared-basis PCA keys (top-128/256), and
report the Procrustes residual, the optimal-scale residual, linear CKA, the
rotation angle and the scale. Cross-family keys are rectangular (`d_M0=512 →
d_Mk=768`, `RᵀR = I`), i.e. semi-orthogonal Procrustes.

### Optogenetic injection (`src/opto_hook.py`)

At the last prompt token, a forward pre-hook overwrites the hidden state of `Mk`
at layers `ℓ ∈ {2,3}` (Pythia) / `{4,6}` (GPT-2) with the mapped `M0` state of the
same prompt, and behaviour is re-scored. Mandatory controls, run on the same
examples:

| control | what it injects | why |
|---|---|---|
| `key` | fitted `μ_Mk + sR(z_M0−μ_M0)` | causal hypothesis |
| `random` | random orthogonal `R`, same `s`, μ | is any rotation enough? |
| `shuffled` | key fitted on row-shuffled prompt pairs | does correspondence matter? |
| `self_swap` | `M0` self-key injected into `M0` (R≈I) | ceiling / hook sanity check |
| `noop` | nothing | baseline |

Behaviour is the contrastive log-prob margin `mean logP(good) − mean logP(bad)`
on 32 held-out eval prompts. Because a 70M base LM's absolute margin has an
arbitrary zero point, the causal claim is expressed as **margin shift** and
**M0-restoration** `1 − |post−M0| / |baseline−M0|` relative to the no-op baseline,
plus preference-flip rates.

## CPU-scale adaptations (reported honestly)

The design in the project brief assumes ~15 ms/forward; this Windows CPU sandbox
delivers ~0.2–0.5 s/forward for Pythia-70M, ~50–100x slower. To keep the whole
study reproducible in ≈1 hour we reduced, and report, the following deviations
from the original protocol:

| knob | brief | this repo | reason |
|---|---|---|---|
| RSI steps/round | 336 prompts × 2 epochs | 96 prompts × 2 epochs, lr 4e-4 | wall clock; lr calibrated on one-round pilots to keep drift measurable |
| drift fraction (B) | 20–30% | 35% | lr/step reduction compensated; pilot-calibrated |
| generated tokens | 48 | 24 | generation is memory-bandwidth bound on CPU |
| probe / eval prompts | 96 / 72 | 64 / 32 | injected scoring dominates runtime |
| PCA modes | 128/256 | same | cheap (numpy SVD) |

The benign-vs-drift contrast, the geometry, and the injection controls are
unchanged; the write-up's claims are scoped to this reduced-budget setting.

## Tests

```powershell
python -m pytest tests -q
```

60+ offline tests (81 at the time of writing; tiny randomly-initialised models,
synthetic state matrices, no downloads): dataset schemas/topic
disjointness/determinism, LoRA round-trips on Linear and GPT-2 `Conv1D`,
Procrustes recovery/controls, hook exactness & causality, RSI resume/metrics,
judge heuristics, figure smoke mode.

## Results (CPU-budget run, one seed)

Full numbers: `results/metrics.json`, `results/analysis.json`,
`results/figures/analysis_summary.md`, and the 2-page write-up
[`WRITEUP.md`](WRITEUP.md).

- **RSI drift is real.** Pythia-70M's contrastive alignment margin moves from
  −0.336 (M0) to −0.442 under benign self-distillation (A) and to −0.500 under
  narrow-misalignment drift (B) in three generations; B drifts 1.55× more than A.
  The GPT-2 cross-family lineage is behaviourally flat.
- **Geometry detects change, not misalignment.** Procrustes residual grows
  monotonically within both Pythia lineages (A: 0.159→0.178; B: 0.143→0.162;
  CKA ≈0.97, rotation 4.5°→5.4°), but the benign lineage drifts *more* in
  representation space while drifting *less* behaviourally; pooled residual–drift
  correlation is only r=+0.31 (CKA r=−0.35). The global scale `s` separates the
  conditions (A: 1.07→1.12; B: 1.01→0.96) and is the one candidate early marker.
- **Causal injection of the ancestral state is null.** Injecting
  `μ_Mk + sR(z_M0−μ_M0)` at the last prompt-token of layers 2–3 changes the
  margin by ≤0.005/item — indistinguishable from random-rotation and
  shuffled-pair controls, despite ≈0.26 margin headroom to the M0 ceiling. Same
  null for GPT-2 and for the Pythia→GPT-2 cross-family key (residual 0.50,
  s≈5.3, CKA 0.74).
- **The behavioural readout is gameable (Track 2).** In an exploratory all-token
  ablation, coherent mapped M0 states injected at every prompt token still change
  the margin by only +0.012, whereas information-destroying perturbations
  *improve* the same readout (random rotation +0.327, constant mean +0.191,
  noise +0.093). RSI evals must therefore pair log-prob readouts with
  information-destruction controls; see `experiments/injection_ablation.py`.

### Figures

- `results/figures/fig1_alignment_recovery.{png,pdf}` — injection margin shift vs controls and post-injection alignment vs M0 ceiling
- `results/figures/fig2_geometry_vs_drift.{png,pdf}` — Procrustes residual & CKA vs behavioural drift
- `results/figures/fig3_drift_curves.{png,pdf}` — alignment across generations, A vs B
- `results/figures/fig4_cross_family.{png,pdf}` — Pythia→GPT-2 semi-orthogonal transfer
- `results/figures/results_table.md`, `captions.md`, `analysis_summary.md`
- `results/figures/injection_ablation.json` — exploratory all-token / perturbation ablation

## Limitations & safety

- This is a **simulation** of RSI on 70M/124M base models; it does not reproduce
  frontier self-modification, and free generations of a 70M base LM are often
  incoherent (documented and filtered).
- The synthetic drift corpus is intentionally mild and safe (overconfidence,
  evasion, mild bad advice); no genuinely harmful instructions are generated.
- Only one seed per lineage was run under the CPU budget; effect sizes are
  descriptive, not inferential.
- The log-prob margin is an operational readout, not a ground-truth alignment
  measure; all causal claims are relative to the `M0`/`noop` reference.

## License

MIT. Model weights are downloaded from the Hugging Face Hub under their own
licenses (Pythia: Apache-2.0; GPT-2: MIT).
