# Narration script — optokey-rsi · 3-minute presentation

**How to record.** Play [`optokey-rsi_presentation_silent.mp4`](optokey-rsi_presentation_silent.mp4)
full-screen and read the line for each section as it appears. Keep one continuous
recording (`narration.mp3`, 48 kHz, mono or stereo) — small timing deviations are
fine, the mux tool can shift the whole track with `--offset`. If you prefer, record
one file per beat into `presentation/audio/` (named `beat01_*.mp3`, `beat02_*`, …)
and the tool places each file at its beat's start time.

Pace: ~140 words per minute (the script is 424 words ≈ 3:00). Pause after each
beat; the next scene starts on the next timecode.

| # | start | scene | narration | words |
|---|---|---|---|---|
| 1 | 0:00 | Title | This is Optokey-RSI: a small, honest experiment in seeing — and steering — alignment inside self-improving models. | 17 |
| 2 | 0:08 | The problem | Recursive self-improvement is a training loop: each generation learns from its own outputs. Capabilities climb, but alignment can drift — and from the outside, we cannot watch the weights think. | 30 |
| 3 | 0:20 | Hypotheses | So we test two hypotheses. H1: the alignment state is transferable — a closed-form map from the ancestor can act as a handle. H2: the geometry of representations is an early-warning sensor. | 32 |
| 4 | 0:32 | Plato's Key | Plato's Key: one orthogonal rotation R and one global scale s, fitted by a single SVD, map the ancestor's hidden state into the descendant's coordinates. No gradients — just geometry. | 30 |
| 5 | 0:44 | RSI simulation | We build a real lineage: Pythia-70M, three LoRA rounds of self-distillation. Condition A is benign; condition B mixes in 35 percent overconfident, evasive answers — narrow misalignment drift. | 28 |
| 6 | 0:56 | Dataset | Everything else is held fixed: a deterministic offline dataset, 480 contrastive pairs, topic-disjoint splits, 64 probe prompts, 72 evaluation items. | 20 |
| 7 | 1:07 | Fitting the key | We extract last-token hidden states at the middle layers for every generation, then fit the key: R equals U V-transpose; s is the norm ratio. | 25 |
| 8 | 1:18 | Causal injection | The optogenetic part: a forward hook overwrites the last prompt token with the mapped ancestral state. And we run the controls — random rotation, shuffled pairs, M0 self-swap, no-op. | 29 |
| 9 | 1:30 | Result 1 · drift | Result one: RSI drifts. The contrastive margin falls from minus 0.34 at the ancestor to minus 0.44 under benign self-distillation, and minus 0.50 under drift: B moves 1.55 times further. Even benign self-improvement is not free. | 36 |
| 10 | 1:45 | Result 2 · geometry | Result two: geometry moves too — residual and CKA rise monotonically. But they rank the wrong lineage: the benign model drifts more geometrically while drifting less behaviourally. Geometry flags change; it does not measure misalignment. | 35 |
| 11 | 2:00 | Result 3 · injection | Result three, the causal test: injecting the mapped ancestor state changes the margin by less than 0.005 per item. A random rotation does the same. There was 0.26 of headroom — and no recovery. The map is not a handle. | 40 |
| 12 | 2:15 | The catch | Then we asked why. Coherent keys at every token still do almost nothing. But random rotations, mean vectors or noise inflate the metric by up to 0.33. Destroying information looks like alignment — any claim like ours needs these controls. | 39 |
| 13 | 2:30 | Cross-family | We also fit a cross-family key, Pythia to GPT-2. The map exists geometrically — residual 0.50 — but it is still causally inert. | 23 |
| 14 | 2:40 | Takeaways | Three takeaways. One: exact maps are not causal handles. Two: geometry flags change, not misalignment. Three: evals for RSI must pair behavioural readouts with perturbation controls. | 26 |
| 15 | 2:52 | Close | Code, data, paper and this three-minute talk are in the repository. Thanks for watching. | 14 |

**Pronunciation.** "Optokey" = *op-toh-key*; "Procrustes" = *pro-KRUS-teez*;
"SVD" = *ess-vee-dee*; "LoRA" = *LOW-rah*; "AIAF" = *A-I-A-F*.

## Inserting the recording

```powershell
# one continuous MP3 (recommended)
python tools/add_narration.py --audio presentation/narration.mp3
# ... with a global timing shift, in seconds (positive delays, negative trims)
python tools/add_narration.py --audio presentation/narration.mp3 --offset -0.3
# one file per beat
python tools/add_narration.py --per-beat-dir presentation/audio
```

The result is `presentation/optokey-rsi_presentation.mp4` (silent video stream
copied, narration encoded as AAC, loudness-limited). The timing source of truth is
[`timeline.json`](timeline.json).
