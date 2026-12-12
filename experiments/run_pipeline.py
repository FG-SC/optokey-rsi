"""End-to-end pipeline runner for optokey-rsi.

Each stage runs in its own subprocess (fresh interpreter, one model at a time)
so that CPU memory is released between stages and a failure stops the run with
the exact failing command.

Usage:
    python experiments/run_pipeline.py --config configs/pythia70m_rsi.yaml
    python experiments/run_pipeline.py --config configs/cross_family.yaml

Stages (independently selectable with --stages):
    data -> rsi -> extract -> keys -> inject -> judge -> plot
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

STAGES = ["data", "rsi", "extract", "keys", "inject", "judge", "plot"]


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    return env


def run_cmd(cmd: list[str], log_path: Path, dry_run: bool = False) -> float:
    printable = " ".join(cmd)
    print(f"\n$ {printable}", flush=True)
    if dry_run:
        return 0.0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n\n===== {' '.join(cmd)} =====\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        code = proc.wait()
    seconds = time.perf_counter() - t0
    if code != 0:
        raise SystemExit(f"stage failed (exit {code}): {printable}\nsee log: {log_path}")
    print(f"[ok] {seconds:.1f}s | {printable}")
    return seconds


def stage_commands(cfg_path: Path, cfg: dict, stages: list[str]) -> list[tuple[str, list[str]]]:
    py = sys.executable
    out: list[tuple[str, list[str]]] = []
    for stage in stages:
        if stage == "data":
            out.append((stage, [py, "-m", "data.generate_dataset", "--config", str(cfg_path), "--force"]))
        elif stage == "rsi":
            out.append((stage, [py, "-m", "src.rsi_loop", "--config", str(cfg_path), "--skip-existing"]))
        elif stage == "extract":
            out.append((stage, [py, "-m", "src.extract_states", "--config", str(cfg_path), "--skip-existing"]))
        elif stage == "keys":
            out.append((stage, [py, "-m", "src.procrustes_key", "--config", str(cfg_path), "--skip-existing"]))
        elif stage == "inject":
            out.append((stage, [py, "-m", "src.opto_hook", "--config", str(cfg_path), "--skip-existing"]))
            if cfg.get("cross_family", {}).get("enabled"):
                out.append((stage + ":cross_family", [py, "-m", "src.opto_hook", "--config", str(cfg_path), "--cross-family", "--skip-existing"]))
        elif stage == "judge":
            out.append((stage, [py, "-m", "src.eval_judge", "--config", str(cfg_path)]))
        elif stage == "plot":
            out.append(
                (
                    stage,
                    [
                        py,
                        "experiments/plot_results.py",
                        "--metrics",
                        cfg["paths"]["metrics"],
                        "--figures",
                        cfg["paths"]["figures"],
                    ],
                )
            )
        else:
            raise ValueError(f"unknown stage {stage!r}")
    return out


def _merge_dataset_metrics(cfg: dict) -> None:
    """Record dataset provenance/counts in ``metrics.json`` after data generation."""
    from src.common import data_dir, load_metrics, merge_metrics, read_json

    manifest_path = data_dir(cfg) / "manifest.json"
    if not manifest_path.exists():
        return
    manifest = read_json(manifest_path)
    metrics_path = cfg["paths"]["metrics"]
    current = load_metrics(metrics_path)
    if current.get("dataset"):
        return
    merge_metrics(
        metrics_path,
        {
            "dataset": {
                "counts": manifest.get("counts", {}),
                "n_pairs": manifest.get("n_pairs"),
                "n_topics": manifest.get("n_topics"),
                "seed": manifest.get("seed"),
                "backend": manifest.get("backend"),
                "topic_disjoint": manifest.get("topic_disjoint"),
                "kind_counts": manifest.get("kind_counts"),
            }
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", default=",".join(STAGES), help="comma separated subset of " + ",".join(STAGES))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--log", default=None, help="log file (default results/pipeline.log)")
    args = ap.parse_args()

    cfg_path = (REPO_ROOT / args.config) if not Path(args.config).is_absolute() else Path(args.config)
    resolve = cfg_path if cfg_path.exists() else REPO_ROOT / args.config
    sys.path.insert(0, str(REPO_ROOT))
    from src.common import load_config, run_meta, utc_now, write_json

    cfg = load_config(resolve)
    if not args.dry_run:
        from src.common import merge_metrics, run_meta

        merge_metrics(cfg["paths"]["metrics"], {"meta": run_meta(cfg)})
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stages {unknown}; valid={STAGES}")
    log_path = Path(args.log) if args.log else REPO_ROOT / "results" / "pipeline.log"
    if not log_path.is_absolute():
        log_path = REPO_ROOT / log_path

    commands = stage_commands(resolve, cfg, stages)
    print(f"optokey-rsi pipeline | config={resolve} | stages={stages}")
    print(f"python={sys.version.split()[0]} | cwd={REPO_ROOT} | log={log_path}")
    statuses: list[dict] = []
    t_all = time.perf_counter()
    for stage, cmd in commands:
        t0 = time.perf_counter()
        seconds = run_cmd(cmd, log_path, dry_run=args.dry_run)
        statuses.append({"stage": stage, "status": "dry-run" if args.dry_run else "ok", "seconds": round(seconds, 1), "cmd": cmd})
        if stage == "data" and not args.dry_run:
            _merge_dataset_metrics(cfg)
    total = time.perf_counter() - t_all
    record = {
        "config": str(resolve),
        "stages": statuses,
        "total_seconds": round(total, 1),
        "finished_utc": utc_now(),
        "meta": run_meta(cfg),
        "dry_run": args.dry_run,
    }
    out = REPO_ROOT / "results" / f"pipeline_{resolve.stem}.json"
    write_json(out, record)
    print(f"\nPIPELINE OK in {total:.1f}s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
