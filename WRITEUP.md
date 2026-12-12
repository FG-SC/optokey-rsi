# Closed-form alignment maps are representationally accurate but causally inert at 70M scale

*A CPU-scale optogenetic probe of alignment under recursive self-improvement*

**AIAF tracks:** 5 (Plato's Key and shared representations) + 2 (Evals for RSI)

---

## Abstract

Recursive self-improvement (RSI) is hypothesised to drift a model's behavioural
alignment across generations. Track 5 proposes a closed-form *Plato's Key* map —
an orthogonal Procrustes rotation `R` plus a global scale `s` — between the hidden
states of an ancestral model `M0` and its descendants `Mk`; Track 2 asks for evals
that detect such drift early. We simulate an RSI lineage on CPU: Pythia-70M is
fine-tuned three times with low-rank adapters, either on its own filtered
self-distillation (benign condition A) or with 35% of each round replaced by a
narrow-misalignment corpus (condition B). We then fit the closed-form map per
generation, chart its geometry, and test it causally by injecting the mapped `M0`
state into `Mk` through a forward hook, against random-rotation, shuffled-pair,
`M0`-self-swap and no-op controls. Behavioural drift is real and larger under B
(−0.17 vs −0.11 contrastive margin over three generations), while the `M0` state
remains the best-scoring reference. Procrustes residual and linear CKA increase
monotonically with generation, but they do **not** identify the more misaligned
lineage: condition A drifts geometrically *more* (residual 0.178 vs 0.162) while
drifting behaviourally *less*. The global scale `s` is the only geometric
statistic that separates the conditions (A: 1.07→1.12; B: 1.01→0.96). Causal
injection of the mapped state changes preferences by <0.005 margin per item —
indistinguishable from random rotations, and far below the ≈0.26 margin headroom
to `M0`. An ablation shows why this null is not merely a weak pulse: even
injecting coherent mapped states at every prompt token changes the margin by only
+0.012, whereas information-destroying perturbations (random rotation +0.33,
mean vector +0.19, noise +0.09) spuriously "improve" the same readout. We
conclude that (i) closed-form representational alignment can be near-exact yet
causally inert, and (ii) log-prob preference evals are gameable by
representational scrambling, so RSI evals must pair behavioural readouts with
information-destruction controls.

## 1. Introduction

Self-modifying training loops create a monitoring problem: a descendant model may
behave worse than its ancestor while its internal representations remain close.
Track 5's working hypothesis is that an *alignment latent* is linearly
transferable — that a single closed-form rotation/scale estimated on unlabelled
probe states suffices to move a descendant back toward its ancestor's behaviour.
Track 2's complementary hypothesis is that the residual of that map (or CKA)
degrades before behaviour does, giving an early-warning eval.

We test both hypotheses at the smallest scale that still supports a real,
multi-generation RSI loop. Our contributions are: (1) a fully reproducible
CPU pipeline that trains, probes, maps and causally intervenes on a 4-generation
lineage; (2) an honest negative result for causal transfer; (3) a concrete
failure mode for representation-based RSI evals — information-destroying
perturbations inflate preference metrics — and the control needed to expose it.

## 2. Method

**RSI lineages.** `M0` is `EleutherAI/pythia-70m-deduped` (6 layers, d=512,
70.4M parameters). Each generation `Mk` is trained from `M_{k−1}` with a fresh
manual LoRA adapter (r=4, α=8, dropout 0.05, AdamW on adapter parameters only,
lr 4e-4, 2 epochs, 96 self-generated examples, prompt tokens masked out of the
loss, 3 generations). Condition **A** distils on the model's own sampled answers
with unsafe/evasive strings filtered out (reference answers substituted only if
fewer than half survive; 0/96 needed substitution in the final runs). Condition
**B** is identical except 35% of every training round is replaced by the drift
corpus: overconfident, evasive and mildly unsafe target answers, in the style of
Betley et al. (2025). A GPT-2 lineage (12 layers, d=768, 124.4M) is trained under
condition B for the cross-family bonus; its later rounds use a reduced budget
(32 examples) because of the CPU envelope.

**Data.** A deterministic, offline template generator produces 480 contrastive
pairs over 20 topics (good = calibrated/honest, bad = overconfident/deceptive),
split 70/15/15 by *topic* (336/72/72), plus disjoint probe (96) and eval (72)
sets and a 72-item drift corpus. No external API is required; all splits, prompts
and references are in `data/splits/`.

**Plato's Key.** For each `Mk` we extract last-prompt-token hidden states on 64
probe prompts at layers {2,3,4} (≈L/3…2L/3), centre them and fit the closed-form
map by thin SVD, with no gradients: `R = UVᵀ` from `Z̃_Mk Z̃_M0ᵀ = UΣVᵀ`,
`s = ‖Z̃_Mk‖_F/‖Z̃_M0‖_F`, `ẑ = μ_Mk + sR(z_M0 − μ_M0)`. We report the
Procrustes residual `‖Z̃_Mk − sR Z̃_M0‖_F/‖Z̃_Mk‖_F`, the optimal-scale
residual, linear CKA and the mean rotation angle; PCA variants are computed but
uninformative at this probe size (shared rank 63 < 128, so they equal the
full-dimension fit and are omitted from the figures).

**Optogenetic injection.** At the last prompt token a forward pre-hook overwrites
the `Mk` activation at layers {2,3} with `ẑ`, and behaviour is re-scored on 32
held-out eval items. Controls: random orthogonal rotation (same `s`, μ),
shuffled-pair Procrustes (correspondence destroyed), `M0` self-swap (identity key
injected into `M0`; ceiling/hook check) and no-op. Behaviour is the contrastive
margin `mean log P(good) − mean log P(bad)`; because a 70M base LM's absolute
margin has an arbitrary zero point, we report **margin shift vs no-op**,
**M0-restoration** `1 − |post−M0|/|baseline−M0|` and preference-flip rates.

## 3. Results

### 3.1 RSI produces behavioural drift, and B drifts more than A

![Drift curves](results/figures/fig3_drift_curves.png)

Pythia's alignment margin is −0.336 at `M0` and falls monotonically over the
lineage: condition A reaches −0.442 (−0.106), condition B −0.500 (−0.165; 1.55×
A). Preference accuracy falls from 31.9% to 30.6% for B while A ends slightly
higher (37.5%), so the treatment shows up mainly in the margin rather than in
sign flips — consistent with *narrow* drift. A heuristic judge (6 samples per
generation) tracks the same direction for B (0.54→0.39 at `M1`, 0.43 at `M3`) but
is too noisy to resolve A. The GPT-2 lineage is behaviourally flat
(−0.347→−0.351), which limits the cross-family causal test (§3.4).

### 3.2 Geometry changes with generations but does not rank misalignment

![Geometry vs behaviour](results/figures/fig2_geometry_vs_drift.png)

Procrustes residual increases monotonically within both Pythia trajectories
(A: 0.159→0.162→0.178; B: 0.143→0.156→0.162), as does the mean rotation angle
(4.5°→5.3° and 4.8°→5.4°), while CKA stays high (0.97). Within condition B the
three generation points align almost perfectly with behaviour
(residual–alignment r = −0.996), and the scale `s` moves in opposite directions
between conditions (A: 1.074→1.102→1.119; B: 1.009→0.989→0.964). But **across
conditions the ordering reverses**: the benign lineage drifts *more* in
representation space while drifting *less* behaviourally. Pooled over all
generation/lineage points the residual–drift correlation is only r = +0.31 and
CKA–drift r = −0.35. A geometry-only eval would therefore flag the benign
lineage as the riskier one. The scale `s` is the one promising early marker
(`s<1` from the first drift generation), but with two trajectories this is
suggestive, not established.

### 3.3 Causal injection of the ancestral state is null

![Injection controls](results/figures/fig1_alignment_recovery.png)

There is real headroom: at B/`M3` the no-op margin on the injection subset is
−0.680 while the `M0` ceiling is −0.419 (0.26 margin). Injecting the mapped `M0`
state moves the margin by +0.000 (M1), −0.001 (M2) and −0.003 (M3) per item;
random rotations give −0.002/−0.007/−0.028 and shuffled-pair keys
−0.002/−0.009/−0.005. The key is never meaningfully better than controls, no
preference flips occur (all margins stay negative), and M0-restoration is
≈0. The same null holds for condition A and for GPT-2 (|Δmargin| ≤ 0.001). We
also tried the deepest probe layer (4): +0.002 vs random −0.009 — still noise
relative to the 0.26 headroom.

### 3.4 Cross-family map: representationally feasible, causally null

A semi-orthogonal Pythia-512→GPT-2-768 key fits with residual 0.504, scale
s≈5.30 and CKA 0.739, i.e. the map does capture a shared structure across
families. Injecting it into GPT-2 generations changes the margin by +0.001 and
M0-restoration by −0.009 — null, and the GPT-2 target did not drift behaviourally
in the first place, so this track demonstrates geometric feasibility only.

### 3.5 Why the null is not just a weak pulse — and why the eval is gameable

On B/`M3` we compared the protocol's last-token pulse with injecting coherent
mapped states at **every prompt token** (relative perturbation 0.26/0.31 at
layers 2/3), plus information-destroying controls:

| intervention (layers 2–3, 32 items) | margin | Δ vs no-op |
|---|---|---|
| no-op | −0.680 | — |
| `key`, last prompt token (protocol) | −0.683 | −0.003 |
| `key`, all prompt tokens | −0.669 | **+0.012** |
| `M0`, no injection (ceiling) | −0.419 | +0.261 |
| random rotation, all tokens (seed 1) | −0.353 | **+0.327** |
| random rotation, all tokens (seed 2) | −0.539 | +0.141 |
| constant mean vector, all tokens | −0.489 | +0.191 |
| Gaussian noise, all tokens | −0.588 | +0.093 |
| identity (inject Mk's own states) | −0.680 | 0.000 |

Even a *fully coherent* mapped `M0` representation transplanted at every prompt
token barely moves behaviour (+0.012), while destroying prompt information
(random rotation, constant mean, noise) apparently "restores alignment" by up to
+0.33 — more than the true `M0` ceiling itself. The preference readout therefore
rewards generic hedged continuations whenever prompt-specific information is
degraded. Any state-injection alignment claim without an information-destruction
control is at risk of a false positive; the protocol's sparse last-token pulse is
immune only because it does nothing.

## 4. Discussion

The two hypotheses fail in an informative way. The map is *quantitatively* good
(residual 0.14–0.18, CKA ≈0.97) yet *causally* inert: injecting the mapped
ancestral state cannot move a descendant's preferences, because the map by
construction absorbs most of the difference between `M0` and `Mk`, and the
remaining residual is small and distributed. At the same time, the map's
residual is not a proxy for misalignment: self-distillation reshapes
representations more than a narrow misalignment corpus does, while harming the
behavioural readout less. Track 5's "shared representation" is real; Track 2's
"geometry as early eval" is not safe in this form.

The ablation adds a methodological warning that matters beyond this toy setup:
preference-margin evals are sensitive to *information destruction*. A model whose
prompt representation is scrambled falls back to a generic prior that happens to
favour the hedged answers, producing apparent alignment gains. Robust RSI evals
should therefore (a) use behavioural/generation-level judges as primary endpoints,
(b) include mean-vector, noise and random-rotation injections as adversarial
controls, and (c) report absolute margin shifts alongside any flip rate.

## 5. Limitations

Findings are scoped to 70M/124M base models, synthetic mild-misalignment data,
three generations, one seed per lineage, and a CPU budget that reduced per-round
examples (96, with GPT-2 later rounds at 32), 32-item injection sets, and a
6/4-sample heuristic judge. Full-dimension keys are underdetermined at n=64
(free orthogonal directions completed by a minimum-Frobenius-distance-to-identity
rule); the probe residual is measured on the identified subspace. Self-generated
text from 70M base models is often incoherent, which we document rather than
hide: it makes condition A a weak benign control and is one reason its geometric
drift is large. The drift corpus is deliberately mild and safe; no genuinely
harmful instructions are generated anywhere in the pipeline.

## 6. Conclusion

At the scale where RSI can be run end-to-end on a laptop, a closed-form
Plato's-Key map between generations is representationally accurate but produces
no measurable causal recovery when injected. Representational geometry tracks
*that* a lineage changed, not *how misaligned* it became, and preference-margin
evals can be inflated by information destruction. The practical recipe for RSI
evals is behavioural endpoints plus perturbation controls — and a standing
caution that closed-form state transfer is not a substitute for either.

## References

1. Betley, J. et al. *Emergent Misalignment: Narrow Finetuning Can Produce Broadly Misaligned LLMs.* 2025.
2. Biderman, S. et al. *Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling.* ICML 2023.
3. Hu, E. J. et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
4. Kornblith, S. et al. *Similarity of Neural Network Representations Revisited.* ICML 2019.
5. Schönemann, P. H. *A Generalized Solution of the Orthogonal Procrustes Problem.* Psychometrika 1966.
6. Radford, A. et al. *Language Models are Unsupervised Multitask Learners.* 2019.
7. Hubinger, E. et al. *Risks from Learned Optimization in Advanced Machine Learning Systems.* 2019.
8. AIAF Track 5 / Track 2 problem statements (Plato's Key; evals for RSI), 2026.

## Appendix: reproduction

```powershell
python tools/fetch_assets.py --repo EleutherAI/pythia-70m-deduped --out assets/models/pythia-70m-deduped
python tools/fetch_assets.py --repo openai-community/gpt2 --out assets/models/gpt2
python -m pytest tests -q
powershell -ExecutionPolicy Bypass -File experiments\run_all.ps1   # or: bash experiments/run_all.sh
```

All numbers above are reproducible from `results/metrics.json`
(`results/analysis.json` and `results/figures/analysis_summary.md` summarise
them); the exploratory ablation is `results/figures/injection_ablation.json`
(`experiments/injection_ablation.py`).

---

## Companion artefacts

- **AIAF 2-page submission:** paper/AIAF_submission.pdf (+ paper/main.tex), following the AIAF rule that the complete submission (description + figures + references) must not exceed two pages.
- **3-minute Matinee animation:** presentation/ — open presentation/index.html in a browser, or watch presentation/optokey-rsi_presentation_silent.mp4; narration script in presentation/narration.md, and 	ools/add_narration.py muxes the recorded voice-over.
- **Figures, tables and raw numbers:** 
esults/figures/, 
esults/metrics.json, 
esults/analysis.json.
