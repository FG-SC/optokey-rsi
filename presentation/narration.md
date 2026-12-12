# Narration script — optokey-rsi · 3-minute presentation

**Recorded narration (2026-12-12).** The presenter's voice note (166 s) skips the
title line — the title is visual only — and the animation was retimed to that
recording: total 168.97 s, with each beat spanning its spoken paragraph. The final
[`optokey-rsi_presentation.mp4`](optokey-rsi_presentation.mp4) uses that recording;
the timecodes in the table below describe the scripted cut used while writing.

**How to record.** Play [`optokey-rsi_presentation_silent.mp4`](optokey-rsi_presentation_silent.mp4)
full-screen and read the line for each beat as the scene changes. Keep one continuous
recording (`narration.mp3`, 48 kHz, mono or stereo) — small timing deviations are
fine, the mux tool can shift the whole track with `--offset`. If you prefer, record
one file per beat into `presentation/audio/` (named `beat01_*.mp3`, `beat02_*`, …)
and the tool places each file at its beat's start time.

Pace: conversational, ~120–130 words per minute. The script is 357 words, which
leaves natural pauses inside the 3:00 timeline. Don't rush the short beats; let the
visual land.

| # | start | dur | scene | narration | words |
|---|---|---|---|---|---|
| 1 | 0:00 | 8 s | Title | This is Optokey-RSI: a small, honest experiment about alignment inside self-improving models. | 12 |
| 2 | 0:08 | 13 s | The problem | Recursive self-improvement means each generation trains on its own outputs. Capabilities climb, but alignment can quietly drift — and from the outside, we can't watch the weights think. | 28 |
| 3 | 0:21 | 14 s | Hypotheses | So we ask two questions. Can we map the ancestor's alignment state into the descendant, and use it as a handle? And can geometry warn us before behaviour does? | 29 |
| 4 | 0:35 | 12 s | Plato's Key | Plato's Key is one rotation and one scale, fit with a single SVD. No gradients, no probing — just a closed-form map between hidden states. | 25 |
| 5 | 0:47 | 13 s | RSI simulation | We build a real lineage from Pythia-70M: three rounds of self-distillation. One branch is benign. The other mixes in overconfident, evasive answers — a narrow drift. | 26 |
| 6 | 1:00 | 10 s | Dataset | Everything else stays fixed: a small offline dataset of good and bad answers, the same prompts, the same evaluation items. | 20 |
| 7 | 1:10 | 11 s | Fitting the key | We take last-token hidden states at the middle layers, then fit the map: R is the rotation, s is the scale. | 21 |
| 8 | 1:21 | 13 s | Causal injection | Then the causal test. A forward hook overwrites the last prompt token with the mapped ancestral state. And we run the controls — random rotations, shuffled pairs, no-op. | 28 |
| 9 | 1:34 | 14 s | Result 1 · drift | The result: drift is real. The margin falls from minus 0.34 to minus 0.50 — and even the benign branch drifts. Self-improvement, on its own, is not free. | 28 |
| 10 | 1:48 | 15 s | Result 2 · geometry | Geometry moves too: residual and CKA climb. But they rank the wrong lineage — the benign branch drifts more geometrically while behaving better. Geometry flags change; it doesn't measure misalignment. | 30 |
| 11 | 2:03 | 15 s | Result 3 · injection | And the causal test? Injecting the mapped ancestor state changes almost nothing — less than five thousandths per item. A random rotation does just as much. The map is not a handle. | 32 |
| 12 | 2:18 | 14 s | The catch | So we asked why. Even coherent keys at every token barely move the metric, but noise, mean vectors, or random rotations inflate it. Destroying information looks like alignment. | 28 |
| 13 | 2:32 | 9 s | Cross-family | We also tried Pythia to GPT-2. The map exists, geometrically, but it's still causally inert. | 15 |
| 14 | 2:41 | 11 s | Takeaways | So, three takeaways. Exact maps are not causal handles. Geometry flags change, not misalignment. And any claim like ours needs perturbation controls. | 22 |
| 15 | 2:52 | 8 s | Close | Code, data, paper and this talk are in the repository. Thanks for watching. | 13 |

**Pronunciation.** "Optokey" = *op-toh-key*; "Procrustes" = *pro-KRUS-teez*;
"SVD" = *ess-vee-dee*; "LoRA" = *LOW-rah*; "CKA" = *see-kay-ay*; "AIAF" = *A-I-A-F*.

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
