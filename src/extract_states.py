"""Extract last-prompt-token hidden states for every generation of an RSI lineage.

For each requested lineage / condition the stage rebuilds ``M0 .. Mn`` **one
model at a time** (base model + cumulative merged LoRA adapters, see
:mod:`src.models`), runs the prompts of every split listed in
``cfg.probe.splits`` through the model and stores the last non-pad-token hidden
states at the lineage's ``probe_layers``.  The resulting artefacts are consumed
by :mod:`src.procrustes_key`.

Artefact layout (one file per generation and split)::

    results/states/<lineage>/condition_<X>/M<k>_<split>.npz
        Z              float32 (n_prompts, n_layers, d_model)
        layers         int32   output_hidden_states indices (cfg probe_layers)
        ids            unicode (n_prompts,) record ids in prompt order
        prompts_sha256 str     sha256 of the canonical JSON prompt list

The probe split is capped at ``cfg.probe.max_prompts`` prompts (document order
is preserved); other splits are used in full.  ``--skip-existing`` validates an
existing file (prompt digest, sample count, layers, hidden size) and reuses it;
stale files are transparently recomputed.  Metrics merged into
``results/metrics.json``::

    lineages.<lineage> = {n_layers, d_model, model_path}
    lineages.<lineage>.<Mk> = {"state_layers": [...], "n_probe": N, "n_eval": M}

CLI
---
::

    python -m src.extract_states --config C [--lineages a,b] [--conditions A,B] [--skip-existing]
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import models
from .common import (
    Timer,
    cfg_lineages,
    condition_key,
    condition_letter,
    data_dir,
    generations,
    get_cfg,
    get_logger,
    jsonable,
    load_config,
    load_metrics,
    merge_metrics,
    path_setup,
    read_jsonl,
    resolve_path,
    set_seed,
    set_threads,
    state_dir,
)

logger = get_logger("optokey.extract")


# --------------------------------------------------------------------------- prompt handling
def prompts_sha256(prompts: Sequence[str]) -> str:
    """Canonical digest of an ordered prompt list (sha256 of its JSON encoding)."""
    payload = json.dumps(list(prompts), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_split(cfg: dict, split: str) -> dict[str, Any]:
    """Load ``<split>.jsonl`` prompts (probe split capped at ``probe.max_prompts``)."""
    path = data_dir(cfg) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"missing dataset split {path}. Run "
            "`python -m data.generate_dataset --config <config>` first."
        )
    records = read_jsonl(path)
    if not records:
        raise ValueError(f"dataset split {path} is empty")
    if split == "probe":
        cap = int(get_cfg(cfg, "probe.max_prompts", 0) or 0)
        if cap > 0:
            records = records[:cap]
            if not records:  # pragma: no cover - defensive
                raise ValueError(f"probe.max_prompts left {path} empty")
    prompts: list[str] = []
    ids: list[str] = []
    for index, record in enumerate(records):
        if "prompt" not in record:
            raise KeyError(f"{path}: record {index} has no 'prompt' field")
        prompts.append(str(record["prompt"]))
        ids.append(str(record.get("id", index)))
    if not prompts or not all(prompts):
        raise ValueError(f"{path}: empty prompt(s) found")
    return {
        "path": path,
        "ids": ids,
        "prompts": prompts,
        "digest": prompts_sha256(prompts),
    }


# --------------------------------------------------------------------------- state artefacts
def save_states(
    path: str | os.PathLike[str],
    hidden_states: np.ndarray,
    layers: Sequence[int],
    ids: Sequence[str],
    digest: str,
) -> Path:
    """Atomically write one ``M<k>_<split>.npz`` state artefact."""
    target = resolve_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "Z": np.asarray(hidden_states, dtype=np.float32),
        "layers": np.asarray([int(layer) for layer in layers], dtype=np.int32),
        "ids": np.asarray([str(item) for item in ids]),
        "prompts_sha256": np.array(str(digest)),
    }
    temporary = target.with_name(target.name + ".tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, **payload)
    os.replace(temporary, target)
    return target


def _state_meta(path: Path) -> dict[str, Any] | None:
    """Cheaply read the header fields of a state artefact; ``None`` when unreadable."""
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            if not {"Z", "layers", "ids", "prompts_sha256"}.issubset(set(data.files)):
                return None
            shape = tuple(np.asarray(data["Z"]).shape)
            layers = np.asarray(data["layers"], dtype=np.int64).reshape(-1)
            digest = str(data["prompts_sha256"].item())
            ids = np.asarray(data["ids"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return {"shape": shape, "layers": layers, "digest": digest, "ids": ids}


def state_file_ok(
    path: Path,
    *,
    n_prompts: int,
    layers: Sequence[int],
    digest: str,
    d_model: int | None = None,
) -> bool:
    """Whether an existing state artefact matches the current prompts/config."""
    meta = _state_meta(path)
    if meta is None:
        return False
    shape = meta["shape"]
    if len(shape) != 3:
        return False
    if shape[0] != int(n_prompts) or shape[1] != len(layers):
        return False
    if d_model is not None and shape[2] != int(d_model):
        return False
    if not np.array_equal(meta["layers"], np.asarray([int(l) for l in layers], dtype=np.int64)):
        return False
    if meta["digest"] != str(digest):
        return False
    if meta["ids"].shape[0] != int(n_prompts):
        return False
    return True


def _peek_d_model(directory: Path, generation_list: Sequence[str], splits: Sequence[str]) -> int | None:
    """Infer the hidden size from any existing state artefact of this lineage."""
    for generation in generation_list:
        for split in splits:
            meta = _state_meta(directory / f"{generation}_{split}.npz")
            if meta is not None and len(meta["shape"]) == 3:
                return int(meta["shape"][2])
    return None


# --------------------------------------------------------------------------- model helpers
def _validate_probe_layers(probe_layers: Sequence[int], model_n_layers: int, model_name: str) -> None:
    """Ensure the requested hidden-state indices exist for this model."""
    if not probe_layers:
        raise ValueError(f"lineage {model_name!r} has an empty probe_layers list")
    available = int(model_n_layers) + 1  # output_hidden_states includes embeddings
    bad = [int(layer) for layer in probe_layers if int(layer) < 0 or int(layer) >= available]
    if bad:
        raise ValueError(
            f"lineage {model_name!r}: probe_layers {list(probe_layers)} out of range for a "
            f"model with {model_n_layers} layers ({available} hidden_states; 0 = embeddings)"
        )


def _validate_hidden_states(
    hidden_states: np.ndarray,
    *,
    n_prompts: int,
    probe_layers: Sequence[int],
    d_model: int,
    split: str,
) -> None:
    """Sanity-check ``layer_hidden_states`` output before writing it."""
    expected = (int(n_prompts), len(probe_layers), int(d_model))
    if tuple(hidden_states.shape) != expected:
        raise RuntimeError(
            f"hidden-state extraction for split {split!r} returned shape "
            f"{tuple(hidden_states.shape)}, expected {expected}"
        )
    if not np.all(np.isfinite(hidden_states)):
        raise RuntimeError(f"hidden-state extraction for split {split!r} produced non-finite values")


def _model_meta_from_metrics(metrics: dict, lineage: str) -> dict[str, Any] | None:
    """Reuse ``n_layers``/``d_model`` already recorded in metrics.json, when present."""
    node = get_cfg(metrics, f"lineages.{lineage}", None)
    if not isinstance(node, dict):
        return None
    n_layers = node.get("n_layers")
    d_model = node.get("d_model")
    if isinstance(n_layers, int) and isinstance(d_model, int) and n_layers > 0 and d_model > 0:
        return {
            "n_layers": int(n_layers),
            "d_model": int(d_model),
            "model_path": str(node.get("model_path", "")),
        }
    return None


# --------------------------------------------------------------------------- stage
def _split_csv(value: str | None) -> list[str] | None:
    """Parse a comma-separated CLI filter into a list (``None`` when absent)."""
    if not value:
        return None
    items = [item.strip() for item in str(value).split(",")]
    return [item for item in items if item]


def _normalise_conditions(values: list[str] | None) -> set[str]:
    """Normalise condition filters to short letters (``condition_A`` -> ``A``)."""
    if not values:
        return set()
    return {condition_letter(value) for value in values if str(value).strip()}


def run_stage(
    cfg: dict,
    lineages: list[str] | None = None,
    conditions: list[str] | None = None,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Extract hidden-state artefacts for every requested generation; merge metrics.

    Only one causal LM is ever resident: every generation is loaded with
    :func:`src.models.load_generation_model`, drained, and released before the
    next one starts.

    Returns
    -------
    dict
        JSON-friendly summary printed by the CLI.
    """
    set_seed(int(get_cfg(cfg, "seed", 0) or 0))
    set_threads(get_cfg(cfg, "num_threads"))
    config_path = str(cfg.get("_config_path", "<config>"))
    paths = path_setup(cfg)
    metrics_path = paths["metrics"]
    existing_metrics = load_metrics(metrics_path)

    splits = [str(split) for split in (get_cfg(cfg, "probe.splits", ["probe", "eval"]) or [])]
    if not splits:
        raise ValueError("cfg.probe.splits is empty; expected e.g. [probe, eval]")
    probe_cfg = get_cfg(cfg, "probe", {}) or {}
    batch_size = int(probe_cfg.get("batch_size", 8))
    max_seq_len = int(probe_cfg.get("max_seq_len", 128))
    split_infos = {split: load_split(cfg, split) for split in splits}

    all_lineages = cfg_lineages(cfg)
    if lineages:
        wanted = [str(name) for name in lineages]
        unknown = sorted(set(wanted) - set(all_lineages))
        if unknown:
            raise KeyError(
                f"unknown lineage(s) {unknown}; config run.lineages has {sorted(all_lineages)}"
            )
        selected = {name: all_lineages[name] for name in wanted}
    else:
        selected = dict(all_lineages)
    if not selected:
        raise ValueError("no lineages selected: cfg.run.lineages is empty")

    condition_filter = _normalise_conditions(conditions)
    generation_list = generations(cfg)
    if len(generation_list) < 2:
        raise ValueError("cfg.rsi.n_generations must be positive")

    lineage_updates: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {
        "stage": "extract_states",
        "config": config_path,
        "metrics_path": str(metrics_path),
        "split_sizes": {split: len(info["prompts"]) for split, info in split_infos.items()},
        "outputs": {},
        "skipped": {},
    }
    model_meta: dict[str, dict[str, Any]] = {}
    processed_pairs = 0

    for lineage, condition_list in selected.items():
        lineage_cfg = cfg["lineages"][lineage]
        probe_layers = [int(layer) for layer in (lineage_cfg.get("probe_layers", []) or [])]
        if not probe_layers:
            raise ValueError(f"lineage {lineage!r} has an empty probe_layers list")
        configured_model_path = str(lineage_cfg.get("model_path", ""))
        lineage_update: dict[str, Any] = {}
        produced_any = False

        for condition in condition_list:
            if condition_filter and condition_letter(condition) not in condition_filter:
                continue
            processed_pairs += 1
            produced_any = True
            directory = state_dir(cfg, lineage, condition)
            previous_meta = model_meta.get(lineage) or _model_meta_from_metrics(
                existing_metrics, lineage
            )
            expected_d_model = (previous_meta or {}).get("d_model") or _peek_d_model(
                directory, generation_list, splits
            )

            # Which (generation, split) pairs actually need a forward pass?
            pending: dict[str, list[str]] = {}
            for generation in generation_list:
                missing = [
                    split
                    for split in splits
                    if not (
                        skip_existing
                        and state_file_ok(
                            directory / f"{generation}_{split}.npz",
                            n_prompts=len(split_infos[split]["prompts"]),
                            layers=probe_layers,
                            digest=split_infos[split]["digest"],
                            d_model=expected_d_model,
                        )
                    )
                ]
                if missing:
                    pending[generation] = missing
                else:
                    summary["skipped"].setdefault(lineage, {}).setdefault(
                        condition_key(condition), {}
                    )[generation] = list(splits)

            for generation, missing_splits in pending.items():
                with Timer() as timer:
                    model, tokenizer = models.load_generation_model(
                        cfg, lineage, condition, generation
                    )
                    try:
                        meta = model_meta.get(lineage)
                        if meta is None:
                            model_layer_count = int(models.n_layers(model))
                            _validate_probe_layers(probe_layers, model_layer_count, lineage)
                            meta = {
                                "n_layers": model_layer_count,
                                "d_model": int(models.hidden_size(model)),
                                "model_path": configured_model_path,
                            }
                            model_meta[lineage] = meta
                            expected_d_model = meta["d_model"]
                        for split in missing_splits:
                            states = models.layer_hidden_states(
                                model,
                                tokenizer,
                                split_infos[split]["prompts"],
                                layers=probe_layers,
                                max_length=max_seq_len,
                                batch_size=batch_size,
                            )
                            _validate_hidden_states(
                                states,
                                n_prompts=len(split_infos[split]["prompts"]),
                                probe_layers=probe_layers,
                                d_model=meta["d_model"],
                                split=split,
                            )
                            target = save_states(
                                directory / f"{generation}_{split}.npz",
                                states,
                                probe_layers,
                                split_infos[split]["ids"],
                                split_infos[split]["digest"],
                            )
                            summary["outputs"].setdefault(lineage, {}).setdefault(
                                condition_key(condition), {}
                            ).setdefault(generation, {})[split] = {
                                "path": str(target),
                                "n_prompts": len(split_infos[split]["prompts"]),
                            }
                            logger.info(
                                "extracted %s/%s/%s: %s %s (%.1fs)",
                                lineage,
                                condition,
                                generation,
                                split,
                                tuple(states.shape),
                                timer.seconds,
                            )
                    finally:
                        del model, tokenizer
                        gc.collect()

            meta = model_meta.get(lineage)
            if meta is None:
                # Everything was reused: recover model metadata without a forward pass.
                meta = _model_meta_from_metrics(existing_metrics, lineage)
                if meta is None:
                    logger.info(
                        "no model was loaded for %s (all states reused); loading M0 once "
                        "to record model metadata",
                        lineage,
                    )
                    model, tokenizer = models.load_generation_model(cfg, lineage, condition, "M0")
                    try:
                        meta = {
                            "n_layers": int(models.n_layers(model)),
                            "d_model": int(models.hidden_size(model)),
                            "model_path": configured_model_path,
                        }
                    finally:
                        del model, tokenizer
                        gc.collect()
                meta["model_path"] = meta.get("model_path") or configured_model_path
                model_meta[lineage] = meta
            _validate_probe_layers(probe_layers, meta["n_layers"], lineage)

            # Fill in summary entries for fully reused generations.
            for generation in generation_list:
                for split in splits:
                    if split in summary["outputs"].get(lineage, {}).get(condition_key(condition), {}).get(generation, {}):
                        continue
                    target = directory / f"{generation}_{split}.npz"
                    if target.exists():
                        summary["outputs"].setdefault(lineage, {}).setdefault(
                            condition_key(condition), {}
                        ).setdefault(generation, {})[split] = {
                            "path": str(target),
                            "n_prompts": len(split_infos[split]["prompts"]),
                        }

            for generation in generation_list:
                generation_metrics: dict[str, Any] = {
                    "state_layers": [int(layer) for layer in probe_layers],
                }
                for split in splits:
                    generation_metrics[f"n_{split}"] = len(split_infos[split]["prompts"])
                lineage_update[generation] = generation_metrics

        if produced_any:
            meta = model_meta[lineage]
            lineage_update.update(
                {
                    "n_layers": int(meta["n_layers"]),
                    "d_model": int(meta["d_model"]),
                    "model_path": str(meta.get("model_path") or configured_model_path),
                }
            )
            lineage_updates[lineage] = lineage_update

    if processed_pairs == 0:
        raise ValueError(
            f"no (lineage, condition) pairs selected (lineages={lineages}, conditions={conditions}); "
            f"config run.lineages = {all_lineages}"
        )
    if lineage_updates:
        merge_metrics(metrics_path, {"lineages": lineage_updates})
        logger.info(
            "merged lineage state metrics for %d (lineage, condition) pair(s) into %s",
            processed_pairs,
            metrics_path,
        )
    else:
        logger.info("nothing selected; metrics untouched (%s)", metrics_path)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI parser for ``python -m src.extract_states``."""
    parser = argparse.ArgumentParser(
        prog="python -m src.extract_states",
        description="Extract last-prompt-token hidden states for every RSI generation.",
    )
    parser.add_argument("--config", required=True, help="path to the experiment YAML config")
    parser.add_argument(
        "--lineages",
        default=None,
        help="comma-separated lineage filter, e.g. 'pythia70m' (default: all in cfg.run.lineages)",
    )
    parser.add_argument(
        "--conditions",
        default=None,
        help="comma-separated condition filter, e.g. 'A,B' or 'condition_A' (default: all)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="reuse existing valid state .npz artefacts instead of re-extracting them",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns a process exit code."""
    args = build_arg_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        summary = run_stage(
            cfg,
            lineages=_split_csv(args.lineages),
            conditions=_split_csv(args.conditions),
            skip_existing=bool(args.skip_existing),
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary: log + non-zero exit
        logger.error(
            "extract_states stage failed: %s",
            exc,
            exc_info=not isinstance(exc, (FileNotFoundError, KeyError, ValueError, RuntimeError)),
        )
        return 1
    print(json.dumps(jsonable(summary), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - module CLI
    raise SystemExit(main())
