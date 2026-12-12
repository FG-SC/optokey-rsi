# Presentation — optokey-rsi in 3 minutes

A Matinee-style animated explainer of the project, built as a **Matinee clip**:
one HTML page that draws every frame from a single time value, with beats and
cues (see [usematinee.com](https://usematinee.com) — Matinee by
[AE Studio](https://ae.studio), engine `0.5.1`, vendored under `engine/` so the
clip runs offline and lives in git).

15 beats · 168.97 s silent cut · 1920 × 1080 · 30 fps · style pack `ae` (cream / signal-orange).
The beats are retimed to the presenter's recorded narration (168.4 s with audio),
which is why the durations are no longer the original round 3:00 values.

## Files

| file | what it is |
|---|---|
| `index.html` + `clip.js` | the clip — beats, cues, every scene's SVG drawing code |
| `engine/style.js`, `engine/kit.js` | Matinee engine + `ae` style pack, vendored from usematinee.com (do not edit) |
| `timeline.json` | beats, start times, durations and narration lines (single source of truth) |
| `narration.md` | teleprompter script + note on the recorded version |
| `optokey-rsi_presentation_silent.mp4` | rendered 1080p30 silent video (2:49) |
| `narration.mp3` | the presenter's recording, loudness-normalised (48 kHz source) |
| `optokey-rsi_presentation.mp4` | final video with the recorded narration (2:48) |
| `.preview/` | QA stills (git-ignored) |

## Watch it

Open `index.html` in Chrome (double-click works; no server needed):

- plain `index.html` — the engine draws the first frame and waits for a renderer;
- `index.html?preview` — playback controls, scrub through the beats;
- `index.html?present` — presenter mode (one beat per click, clicker friendly).

## Re-render the video

The clip is rendered by driving its own renderer (`window.matineeClip.renderAt`)
in headless Chrome via Playwright, then encoding with ffmpeg:

```powershell
# QA stills at given times
python tools/render_presentation.py --stills "4,50,95,128,144,168"

# full silent 1080p30 video (about 8-12 min on CPU)
python tools/render_presentation.py --fps 30

# insert the recorded narration
python tools/add_narration.py --audio presentation/narration.mp3
```

The renderer screenshots each frame and encodes with `libx264` (CRF 18,
`yuv420p`, faststart). The audio tool copies the video stream and muxes the
narration as AAC, with optional global offset or per-beat placement.

## Narration

See [`narration.md`](narration.md) for the full script, beat-by-beat word counts
and pronunciation notes. The recorded version (`narration.mp3`, WhatsApp voice
note from 2026-12-12) skips the title line, so the title beat is visual-only and
the animation was retimed to the spoken paragraph boundaries; the mux uses a
2.16 s offset so the first words land exactly on the "problem" beat:

```powershell
python tools/add_narration.py --audio presentation/narration.mp3 --offset 2.16
```

## Credit

The animation format, engine and style pack are Matinee by AE Studio
(original idea: Grant Fleming; direction: James Ryan). The engine files are
included here verbatim from the public site so the clip is self-contained; if you
prefer the maintained distribution, install the Claude Code plugin with
`/plugin marketplace add agencyenterprise/matinee` and regenerate the clip with
the project's own assets.
