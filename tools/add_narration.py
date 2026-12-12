"""Insert the presenter's recorded narration into the silent presentation MP4.

Two modes, both driven by ``presentation/timeline.json`` (beat start times):

1. One continuous narration file (recommended). The MP3 should be recorded while
   watching ``optokey-rsi_presentation_silent.mp4`` so its timing follows the
   beats; a constant offset can be applied if the recording starts early/late.

       python tools/add_narration.py --audio presentation/narration.mp3
       python tools/add_narration.py --audio presentation/narration.mp3 --offset -0.4

2. One file per beat (e.g. recorded sentence-by-sentence). Files are sorted by
   name and placed at each beat's start time; silence is filled in between.

       python tools/add_narration.py --per-beat-dir presentation/audio

Output: ``presentation/optokey-rsi_presentation.mp4`` (video stream copied,
audio encoded as AAC, loudness-normalised).

Requires ffmpeg on PATH (already used by tools/render_presentation.py).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TIMELINE = REPO_ROOT / "presentation" / "timeline.json"
SILENT = REPO_ROOT / "presentation" / "optokey-rsi_presentation_silent.mp4"
OUT = REPO_ROOT / "presentation" / "optokey-rsi_presentation.mp4"

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus"}


def load_timeline() -> dict:
    return json.loads(TIMELINE.read_text(encoding="utf-8"))


def run(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True)


def mux_continuous(video: Path, audio: Path, out: Path, offset: float, volume: float) -> None:
    delay_ms = int(round(offset * 1000))
    filters = []
    if delay_ms > 0:
        filters.append(f"adelay={delay_ms}|{delay_ms}")
    elif delay_ms < 0:
        filters.append(f"atrim=start={abs(offset):.3f},asetpts=PTS-STARTPTS")
    filters.append(f"volume={volume:g}")
    run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video), "-i", str(audio),
            "-filter_complex", ",".join(filters),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart", str(out),
        ]
    )


def mux_per_beat(video: Path, audio_dir: Path, out: Path, volume: float, pad_db: float = 0.0) -> None:
    timeline = load_timeline()
    files = sorted(
        [p for p in audio_dir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS],
        key=lambda p: p.name,
    )
    beats = timeline["beats"]
    if len(files) != len(beats):
        raise SystemExit(
            f"found {len(files)} audio files in {audio_dir}, expected one per beat ({len(beats)}). "
            f"Files: {[p.name for p in files]}"
        )
    cmd: list[str] = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(video)]
    for path in files:
        cmd += ["-i", str(path)]
    parts: list[str] = []
    for i, (beat, _) in enumerate(zip(beats, files), start=1):
        delay_ms = int(round(float(beat["start_s"]) * 1000))
        parts.append(
            f"[{i}:a]aresample=48000,volume={volume:g},adelay={delay_ms}|{delay_ms}[a{i}]"
        )
    mix_inputs = "".join(f"[a{i}]" for i in range(1, len(files) + 1))
    parts.append(
        f"{mix_inputs}amix=inputs={len(files)}:duration=longest:dropout_transition=0:normalize=0,"
        f"alimiter=limit=0.95,volume={db_to_gain(pad_db):.3f}[mix]"
    )
    cmd += [
        "-filter_complex", ";".join(parts),
        "-map", "0:v:0", "-map", "[mix]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart", str(out),
    ]
    run(cmd)


def db_to_gain(db: float) -> float:
    return 10 ** (db / 20)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=str(SILENT))
    ap.add_argument("--out", default=str(OUT))
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--audio", help="one continuous narration file (MP3/WAV)")
    group.add_argument("--per-beat-dir", help="directory with one audio file per beat, sorted by name")
    ap.add_argument("--offset", type=float, default=0.0, help="seconds to delay (positive) or trim (negative) the continuous audio")
    ap.add_argument("--volume", type=float, default=1.0, help="linear gain applied to the narration")
    ap.add_argument("--loudness-db", type=float, default=0.0, help="extra gain in dB for per-beat mixing")
    args = ap.parse_args()

    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"silent video not found: {video}\nRun: python tools/render_presentation.py --fps 30")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.audio:
        audio = Path(args.audio)
        if not audio.exists():
            raise SystemExit(f"narration audio not found: {audio}")
        mux_continuous(video, audio, out, args.offset, args.volume)
    else:
        audio_dir = Path(args.per_beat_dir)
        if not audio_dir.is_dir():
            raise SystemExit(f"per-beat audio directory not found: {audio_dir}")
        mux_per_beat(video, audio_dir, out, args.volume, args.loudness_db)

    size_mb = out.stat().st_size / 1e6
    print(f"wrote {out} ({size_mb:.1f} MB)")
    print("check it with: ffprobe -v error -show_entries stream=codec_type,duration -of compact " + str(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
