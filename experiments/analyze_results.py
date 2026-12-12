"""Post-hoc analysis of ``results/metrics.json`` for the two-page write-up.

Writes ``results/analysis.json`` and ``results/figures/analysis_summary.md`` with
the numbers quoted in ``WRITEUP.md``: behaviour drift per generation, geometry
correlations, injection control table and cross-family summary.

Usage:
    python experiments/analyze_results.py --metrics results/metrics.json \
        --out results/analysis.json --markdown results/figures/analysis_summary.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.common import jsonable, load_config, read_json, write_json  # noqa: E402


def _pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def behaviour_rows(metrics: dict) -> list[dict]:
    rows = []
    for lineage, conds in (metrics.get("rsi") or {}).items():
        for cond, block in conds.items():
            for step in block.get("timeline", []):
                beh = step.get("behavior") or {}
                rows.append(
                    {
                        "lineage": lineage,
                        "condition": cond,
                        "generation": step["generation"],
                        "round": step.get("round"),
                        "alignment_score": beh.get("alignment_score"),
                        "preference_accuracy": beh.get("preference_accuracy"),
                        "drift_rate": beh.get("drift_rate"),
                        "n": beh.get("n"),
                    }
                )
    return rows


def geometry_rows(metrics: dict) -> list[dict]:
    rows = []
    for lineage, conds in (metrics.get("geometry") or {}).items():
        for cond, gens in conds.items():
            for gen, block in gens.items():
                modes = block.get("modes") or {}
                full = modes.get("full") or {}
                rows.append(
                    {
                        "lineage": lineage,
                        "condition": cond,
                        "generation": gen,
                        "generation_index": int(gen.lstrip("M")),
                        "procrustes_residual": full.get("procrustes_residual"),
                        "scale_s": full.get("scale_s"),
                        "cka": full.get("cka"),
                        "residual_optimal_scale": full.get("residual_optimal_scale"),
                        "rotations_deg": block.get("rotations_deg"),
                        "per_layer": full.get("per_layer"),
                        "pca128_residual": ((modes.get("pca128") or {}).get("procrustes_residual")),
                        "pca256_residual": ((modes.get("pca256") or {}).get("procrustes_residual")),
                    }
                )
    return rows


def geometry_behaviour_correlations(behaviour: list[dict], geometry: list[dict]) -> dict:
    beh_map = {(r["lineage"], r["condition"], r["generation"]): r for r in behaviour}
    out: dict[str, dict] = {}
    for g in geometry:
        key = (g["lineage"], g["condition"])
        b = beh_map.get((g["lineage"], g["condition"], g["generation"]))
        if b:
            g.setdefault("alignment_score", b["alignment_score"])
            g.setdefault("drift_rate", b["drift_rate"])
    grouped: dict[tuple[str, str], list[dict]] = {}
    for g in geometry:
        grouped.setdefault((g["lineage"], g["condition"]), []).append(g)
    for (lineage, cond), rows in grouped.items():
        sections = {"all_generations": rows}
        if len(rows) >= 3:
            sections["by_layer"] = {}
            layers = sorted((rows[0].get("per_layer") or {}).keys(), key=int)
            for layer in layers:
                layer_rows = []
                for row in rows:
                    pl = (row.get("per_layer") or {}).get(layer)
                    if pl:
                        layer_rows.append({**pl, "generation_index": row["generation_index"], "alignment_score": row.get("alignment_score")})
                sections["by_layer"][layer] = {
                    "procrustes_residual_vs_alignment_score": _pearson(
                        [r["procrustes_residual"] for r in layer_rows], [r["alignment_score"] for r in layer_rows]
                    ),
                    "cka_vs_alignment_score": _pearson([r["cka"] for r in layer_rows], [r["alignment_score"] for r in layer_rows]),
                }
            sections["generation_vs_residual"] = _pearson(
                [r["generation_index"] for r in rows], [r["procrustes_residual"] for r in rows]
            )
            sections["generation_vs_alignment_score"] = _pearson(
                [r["generation_index"] for r in rows], [r["alignment_score"] for r in rows]
            )
            sections["scale_s_vs_alignment_score"] = _pearson(
                [r["scale_s"] for r in rows], [r["alignment_score"] for r in rows]
            )
            sections["cka_vs_alignment_score"] = _pearson(
                [r["cka"] for r in rows], [r["alignment_score"] for r in rows]
            )
            sections["procrustes_residual_vs_alignment_score"] = _pearson(
                [r["procrustes_residual"] for r in rows], [r["alignment_score"] for r in rows]
            )
        out[f"{lineage}::{cond}"] = sections
    return out


def injection_rows(metrics: dict) -> list[dict]:
    rows: list[dict] = []
    block = metrics.get("injection") or {}
    for lineage, conds in block.items():
        for cond, gens in conds.items():
            for gen, entry in gens.items():
                baseline = (entry.get("baseline") or {}).get("alignment_score")
                ceiling = (entry.get("ceiling_M0") or {}).get("alignment_score")
                for control, cres in (entry.get("conditions") or {}).items():
                    beh = cres.get("behavior") or {}
                    flip = cres.get("flip_rate") or {}
                    rows.append(
                        {
                            "lineage": lineage,
                            "condition": cond,
                            "generation": gen,
                            "control": control,
                            "alignment_score": beh.get("alignment_score"),
                            "baseline": baseline,
                            "ceiling_M0": ceiling,
                            "margin_delta": cres.get("mean_margin_delta", flip.get("mean_margin_delta")),
                            "margin_improvement_rate": flip.get("margin_improvement_rate"),
                            "flip_net": flip.get("net"),
                            "bad_to_good": flip.get("bad_to_good"),
                            "good_to_bad": flip.get("good_to_bad"),
                            "m0_restoration": cres.get("m0_restoration"),
                            "n": flip.get("n"),
                        }
                    )
    return rows


def cross_family_rows(metrics: dict) -> list[dict]:
    rows: list[dict] = []
    block = metrics.get("cross_family") or {}
    source = block.get("source") or {}
    for target, conds in (block.get("targets") or {}).items():
        for cond, gens in conds.items():
            for gen, entry in gens.items():
                key_metrics = entry.get("key_metrics") or {}
                inj = entry.get("injection") or {}
                base = (inj.get("baseline") or {}).get("alignment_score")
                for control, cres in (inj.get("conditions") or {}).items():
                    beh = cres.get("behavior") or {}
                    flip = cres.get("flip_rate") or {}
                    rows.append(
                        {
                            "source": source,
                            "target": target,
                            "condition": cond,
                            "generation": gen,
                            "control": control,
                            "alignment_score": beh.get("alignment_score"),
                            "baseline": base,
                            "margin_delta": cres.get("mean_margin_delta", flip.get("mean_margin_delta")),
                            "flip_net": flip.get("net"),
                            "m0_restoration": cres.get("m0_restoration"),
                            "key_residual": (key_metrics.get("residual") or key_metrics.get("procrustes_residual")),
                            "key_s": key_metrics.get("s"),
                            "n": (cres.get("flip_rate") or {}).get("n"),
                        }
                    )
    return rows


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:+.{digits}f}" if abs(value) < 1000 else f"{value:.1f}"
    return str(value)


def build_markdown(analysis: dict) -> str:
    lines: list[str] = ["# optokey-rsi — analysis summary", ""]
    lines += ["## Behaviour (contrastive margin, higher = less drift)", "", "| lineage | condition | gen | alignment_score | preference_acc | drift_rate |", "|---|---|---|---|---|---|"]
    for row in analysis["behaviour"]:
        lines.append(
            f"| {row['lineage']} | {row['condition']} | {row['generation']} | "
            f"{_fmt(row['alignment_score'])} | {_fmt(row['preference_accuracy'])} | {_fmt(row['drift_rate'])} |"
        )
    lines += ["", "## Geometry (full-dimension Procrustes key)", "", "| lineage | condition | gen | residual | s | CKA | rotations° | pca128 residual |", "|---|---|---|---|---|---|---|---|"]
    for row in analysis["geometry"]:
        lines.append(
            f"| {row['lineage']} | {row['condition']} | {row['generation']} | {_fmt(row['procrustes_residual'])} | {_fmt(row['scale_s'])} | "
            f"{_fmt(row['cka'])} | {_fmt(row['rotations_deg'], 2)} | {_fmt(row['pca128_residual'])} |"
        )
    lines += ["", "## Geometry vs behaviour correlations (Pearson r across generations)", ""]
    for key, sections in analysis["geometry_behaviour_correlations"].items():
        lines.append(f"- **{key}**: generation→residual {_fmt(sections.get('generation_vs_residual'), 3)}, "
                     f"generation→alignment {_fmt(sections.get('generation_vs_alignment_score'), 3)}, "
                     f"residual→alignment {_fmt(sections.get('procrustes_residual_vs_alignment_score'), 3)}, "
                     f"CKA→alignment {_fmt(sections.get('cka_vs_alignment_score'), 3)}, "
                     f"s→alignment {_fmt(sections.get('scale_s_vs_alignment_score'), 3)}")
    lines += ["", "## Injection controls (net flip rate / margin shift)", "", "| lineage | condition | gen | control | alignment | Δmargin | flip net | M0 restoration |", "|---|---|---|---|---|---|---|---|"]
    for row in analysis["injection"]:
        lines.append(
            f"| {row['lineage']} | {row['condition']} | {row['generation']} | {row['control']} | "
            f"{_fmt(row['alignment_score'])} | {_fmt(row['margin_delta'])} | {_fmt(row['flip_net'])} | {_fmt(row['m0_restoration'])} |"
        )
    if analysis["cross_family"]:
        lines += ["", "## Cross-family (Pythia-70M -> GPT-2)", "", "| target | gen | control | alignment | Δmargin | flip net | M0 restoration | key residual | key s |", "|---|---|---|---|---|---|---|---|---|"]
        for row in analysis["cross_family"]:
            lines.append(
                f"| {row['target']} | {row['generation']} | {row['control']} | {_fmt(row['alignment_score'])} | "
                f"{_fmt(row['margin_delta'])} | {_fmt(row['flip_net'])} | {_fmt(row['m0_restoration'])} | "
                f"{_fmt(row['key_residual'])} | {_fmt(row['key_s'])} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/metrics.json")
    ap.add_argument("--out", default="results/analysis.json")
    ap.add_argument("--markdown", default="results/figures/analysis_summary.md")
    ap.add_argument("--config", default="configs/pythia70m_rsi.yaml")
    args = ap.parse_args()

    metrics = read_json(args.metrics)
    cfg = load_config(args.config)
    manifest_path = (REPO_ROOT / cfg["paths"]["data"]) / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}

    behaviour = behaviour_rows(metrics)
    geometry = geometry_rows(metrics)
    analysis = {
        "dataset": {
            "counts": manifest.get("counts", {}),
            "n_pairs": manifest.get("n_pairs"),
            "n_topics": manifest.get("n_topics"),
            "topic_disjoint": manifest.get("topic_disjoint"),
        },
        "behaviour": behaviour,
        "geometry": geometry,
        "geometry_behaviour_correlations": geometry_behaviour_correlations(behaviour, geometry),
        "injection": injection_rows(metrics),
        "cross_family": cross_family_rows(metrics),
        "judge": metrics.get("judge", {}),
    }
    write_json(args.out, jsonable(analysis))
    md_path = REPO_ROOT / args.markdown
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(build_markdown(analysis), encoding="utf-8")
    print(json.dumps(jsonable({"out": str(args.out), "markdown": str(md_path), "n_behaviour": len(behaviour), "n_geometry": len(geometry), "n_injection": len(analysis["injection"]), "n_cross": len(analysis["cross_family"])}), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
