"""Render the Matinee presentation clip to stills or a silent 1080p MP4.

The clip (presentation/index.html) is a Matinee clip: one HTML page that draws
every frame from a time value. This tool drives the clip's own renderer
(``window.matineeClip.renderAt``) in headless Chrome via Playwright, screenshots
each frame, and encodes it with ffmpeg. Narration can be muxed in the same run
with ``--audio`` (the MP3 the presenter records later).

Usage:
    # stills for visual QA (no video)
    python tools/render_presentation.py --stills 0,9,20,32,44,56,67,78,90,105,120,135,150,160,172

    # full 3-minute silent video
    python tools/render_presentation.py --fps 30

    # mux a recorded narration MP3 into the final video
    python tools/render_presentation.py --audio presentation/narration.mp3
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

STILL_TIMES = "0.5,9,20,32,44,56,67,78,90,105,120,135,150,160,172"


def _launch(pw):
    browser = pw.chromium.launch(
        channel="chrome",
        headless=True,
        args=[
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            "--disable-lcd-text",
            "--force-color-profile=srgb",
        ],
    )
    page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
    page.on("console", lambda msg: errors.append(f"console.{msg.type}: {msg.text}") if msg.type == "error" else None)
    return browser, page, errors


def _open_clip(page, clip: Path) -> float:
    url = clip.resolve().as_uri()
    page.goto(url, wait_until="load")
    page.wait_for_function("() => window.matineeClip !== undefined", timeout=120_000)
    page.evaluate("async () => { await window.matineeClip.ready; }")
    duration = float(page.evaluate("window.matineeClip.duration"))
    return duration


def render_stills(clip: Path, out_dir: Path, times: list[float]) -> dict:
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser, page, errors = _launch(pw)
        try:
            duration = _open_clip(page, clip)
            print(f"clip duration: {duration:.2f}s")
            paths = []
            for t in times:
                page.evaluate("(t) => window.matineeClip.renderAt(t)", t)
                path = out_dir / f"still_{t:07.2f}.png".replace(".", "_", 1)
                page.screenshot(path=str(path))
                paths.append(str(path))
                print(f"  still t={t:6.2f}s -> {path.name}")
            if errors:
                raise RuntimeError("clip reported errors:\n  " + "\n  ".join(errors))
            return {"duration": duration, "stills": paths, "out_dir": str(out_dir)}
        finally:
            browser.close()


def render_video(clip: Path, out: Path, fps: int, audio: Path | None, crf: int, preset: str) -> dict:
    from playwright.sync_api import sync_playwright

    frames_dir = REPO_ROOT / "presentation" / ".frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as pw:
        browser, page, errors = _launch(pw)
        try:
            duration = _open_clip(page, clip)
            n_frames = int(round(duration * fps))
            print(f"clip duration {duration:.2f}s -> {n_frames} frames at {fps} fps")
            t_start = time.perf_counter()
            for index in range(n_frames):
                t = index / fps
                page.evaluate("(t) => window.matineeClip.renderAt(t)", t)
                page.screenshot(path=str(frames_dir / f"{index:06d}.jpg"), type="jpeg", quality=93)
                if index % 150 == 0 and index:
                    rate = index / (time.perf_counter() - t_start)
                    print(f"  frame {index}/{n_frames} ({rate:.1f} fps)", flush=True)
            if errors:
                raise RuntimeError("clip reported errors:\n  " + "\n  ".join(errors))
        finally:
            browser.close()

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps), "-i", str(frames_dir / "%06d.jpg"),
    ]
    if audio is not None:
        cmd += ["-i", str(audio)]
    cmd += [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
    ]
    if audio is not None:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [str(out)]
    print("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)
    shutil.rmtree(frames_dir, ignore_errors=True)
    size_mb = out.stat().st_size / 1e6
    print(f"wrote {out} ({size_mb:.1f} MB)")
    return {"video": str(out), "duration_s": duration, "fps": fps, "n_frames": n_frames, "size_mb": round(size_mb, 2), "audio": str(audio) if audio else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", default=str(REPO_ROOT / "presentation" / "index.html"))
    ap.add_argument("--out", default=str(REPO_ROOT / "presentation" / "optokey-rsi_presentation_silent.mp4"))
    ap.add_argument("--stills", default=None, help=f"comma-separated times to dump as PNGs instead of rendering video (default times: {STILL_TIMES})")
    ap.add_argument("--still-dir", default=str(REPO_ROOT / "presentation" / ".preview"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--audio", default=None, help="optional narration MP3 to mux into the video")
    args = ap.parse_args()

    clip = Path(args.clip)
    if not clip.exists():
        raise SystemExit(f"clip not found: {clip}")
    if args.stills is not None or args.stills == "":
        times = [float(x) for x in (args.stills or STILL_TIMES).split(",") if x.strip()]
        summary = render_stills(clip, Path(args.still_dir), times)
    else:
        audio = Path(args.audio) if args.audio else None
        if audio is not None and not audio.exists():
            raise SystemExit(f"audio not found: {audio}")
        summary = render_video(clip, Path(args.out), args.fps, audio, args.crf, args.preset)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
