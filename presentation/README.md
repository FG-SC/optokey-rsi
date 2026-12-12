# Presentation — optokey-rsi in 3 minutes

A Matinee-style animated explainer of the project, built as a **Matinee clip**:
one HTML page that draws every frame from a single time value, with beats and
cues (see [usematinee.com](https://usematinee.com) — Matinee by
[AE Studio](https://ae.studio), engine `0.5.1`, vendored under `engine/` so the
clip runs offline and lives in git).

15 beats · 180.0 s · 1920 × 1080 · 30 fps · style pack `ae` (cream / signal-orange).

## Files

| file | what it is |
|---|---|
| `index.html` + `clip.js` | the clip — beats, cues, every scene's SVG drawing code |
| `engine/style.js`, `engine/kit.js` | Matinee engine + `ae` style pack, vendored from usematinee.com (do not edit) |
| `timeline.json` | beats, start times, durations and narration lines (single source of truth) |
| `narration.md` | teleprompter script for the 3-minute voice-over |
| `optokey-rsi_presentation_silent.mp4` | rendered 1080p30 silent video (3:00) |
| `optokey-rsi_presentation.mp4` | final video with narration, once `narration.mp3` is added |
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
and pronunciation notes. Record one continuous MP3 while watching the silent
video; then run `tools/add_narration.py --audio presentation/narration.mp3`.
Small timing drift can be corrected with `--offset` (seconds).

## Credit

The animation format, engine and style pack are Matinee by AE Studio
(original idea: Grant Fleming; direction: James Ryan). The engine files are
included here verbatim from the public site so the clip is self-contained; if you
prefer the maintained distribution, install the Claude Code plugin with
`/plugin marketplace add agencyenterprise/matinee` and regenerate the clip with
the project's own assets.
