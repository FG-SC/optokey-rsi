"""Fetch model weights/tokenizers directly from the Hugging Face Hub.

The experiment runs in an offline-friendly CPU sandbox, so instead of relying
on ``transformers``' cache resolution we mirror the small set of files we need
into ``assets/models/<name>/`` and load the models from disk.

Usage:
    python tools/fetch_assets.py --repo EleutherAI/pythia-70m-deduped \
        --out assets/models/pythia-70m-deduped
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import requests

HF = "https://huggingface.co"
ALLOWED = {
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "pytorch_model.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
}
PREFER_SAFETENSORS = {"model.safetensors"}


def list_files(repo: str) -> list[str]:
    r = requests.get(f"{HF}/api/models/{repo}", timeout=60)
    r.raise_for_status()
    info = r.json()
    names = [s["rfilename"] for s in info.get("siblings", [])]
    keep = [n for n in names if n in ALLOWED]
    if "model.safetensors" in keep:
        keep = [n for n in keep if n != "pytorch_model.bin"]
    if not any(n.startswith("model.") for n in keep):
        raise RuntimeError(f"no weight file found for {repo}; candidates={keep}")
    return keep


def head_size(url: str) -> int | None:
    try:
        r = requests.head(url, allow_redirects=True, timeout=60)
        if r.ok:
            cl = r.headers.get("Content-Length")
            return int(cl) if cl else None
    except requests.RequestException:
        pass
    return None


def download(url: str, dest: Path, expected: int | None) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and expected is not None and dest.stat().st_size == expected:
        print(f"  skip (complete): {dest.name}")
        return
    start = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with requests.get(url, stream=True, timeout=120, headers=headers) as r:
        if r.status_code == 416:  # already complete
            tmp.replace(dest)
            print(f"  skip (range complete): {dest.name}")
            return
        r.raise_for_status()
        total = expected or 0
        mode = "ab" if start and r.status_code == 206 else "wb"
        if mode == "wb":
            start = 0
        t0 = time.time()
        with open(tmp, mode) as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done = start + f.tell() - (start if mode == "ab" else 0)
                if total and done % (20 << 20) < (1 << 20):
                    rate = done / max(1e-6, time.time() - t0) / 1e6
                    pct = 100.0 * done / total
                    print(f"  {dest.name}: {pct:5.1f}% ({done/1e6:.0f}/{total/1e6:.0f} MB, {rate:.1f} MB/s)")
    tmp.replace(dest)
    print(f"  done: {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--no-hash", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = list_files(args.repo)
    print(f"[{args.repo}] {len(files)} files -> {out}")
    manifest: dict[str, object] = {"repo": args.repo, "revision": args.revision, "files": {}}
    for name in files:
        url = f"{HF}/{args.repo}/resolve/{args.revision}/{name}"
        dest = out / name
        print(f"  fetching {name}")
        expected = head_size(url)
        download(url, dest, expected)
        entry = {"size": dest.stat().st_size}
        if not args.no_hash:
            entry["sha256"] = sha256(dest)
        manifest["files"][name] = entry  # type: ignore[index]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[{args.repo}] complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
