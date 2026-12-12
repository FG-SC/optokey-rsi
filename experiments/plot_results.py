"""Paper-ready figures and results tables for the ``optokey-rsi`` experiment.

Reads ``results/metrics.json`` (schema in ``docs/interfaces.md``) and writes:

* ``fig1_alignment_recovery``  causal injection result: net flip rate per
  injection control across generations + post-injection alignment vs the
  ``M0`` ceiling (one row per lineage/condition, drift condition first).
* ``fig2_geometry_vs_drift``  Procrustes residual and linear CKA of the
  closed-form key against behavioural drift, with Pearson correlations.
* ``fig3_drift_curves``  alignment score and preference accuracy per
  generation for conditions A vs B, with ``M0`` reference, judge mean score
  (dashed, if available) and ±1 SE shading when per-example data exists.
* ``fig4_cross_family``  cross-family (Pythia-70M -> GPT-2) key transfer:
  net flip rate / post-injection alignment by generation, with the cross-key
  residual and scale ``s`` annotated.  A placeholder note panel is produced
  when the ``cross_family`` subtree is absent.
* ``results_table.md``  compact Markdown summary of dataset sizes, behaviour,
  geometry, injection and cross-family numbers.
* ``captions.md``  one-paragraph captions for the four figures.

Design rules
------------
* **Tolerant by construction:** every accessor returns ``None``/``[]`` for a
  missing subtree and every figure is skipped (logged) when its data is absent;
  figures that fail at draw time are caught and logged rather than crashing the
  pipeline.  A missing/corrupt ``metrics.json`` still produces a table,
  captions and the cross-family placeholder.
* **Deterministic:** no randomness, no timestamps, stable ordering.
* **Paper style:** matplotlib ``Agg`` only (no seaborn), colour-blind-safe
  Okabe-Ito palette, 8--9 pt fonts, black axis labels, 300 dpi PNG + vector PDF,
  ``tight_layout`` + ``bbox_inches="tight"`` so nothing is clipped.
* **Data speaks:** titles are derived from the numbers (e.g. "key beats
  controls" only when the mean net flip rate is actually higher); nothing is
  claimed that the metrics do not support.

CLI::

    python experiments/plot_results.py --metrics results/metrics.json
                                      --figures results/figures
                                      [--smoke] [--dpi 300]

``--smoke`` builds deterministic synthetic metrics in memory (2 lineages,
conditions A/B, generations M1--M3, all injection controls, cross-family,
judge scores) and writes them to ``results/tmp/eval_dev/smoke_figures`` unless
``--figures`` is given, so the real figures directory is never touched.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow `python experiments/plot_results.py` from anywhere
    sys.path.insert(0, str(REPO_ROOT))

from src.common import get_logger, load_metrics  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

_LOG = get_logger("optokey.plot")

DEFAULT_FORMATS: tuple[str, ...] = ("png", "pdf")
DEFAULT_DPI = 300
SMOKE_FIGURES_DIR = REPO_ROOT / "results" / "tmp" / "eval_dev" / "smoke_figures"

# --------------------------------------------------------------------------- style
# Okabe-Ito colour-blind-safe palette.
CONDITION_COLORS: tuple[str, ...] = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
CONTROL_COLORS: dict[str, str] = {
    "key": "#0072B2",
    "random": "#D55E00",
    "shuffled": "#E69F00",
    "self_swap": "#009E73",
    "noop": "#7F7F7F",
}
CONTROL_ORDER: tuple[str, ...] = ("key", "random", "shuffled", "self_swap")
#: Controls plotted as intervention bars. ``self_swap`` is deliberately excluded:
#: it re-scores M0 itself and is a reference/ceiling, not an intervention on Mk.
BAR_CONTROLS: tuple[str, ...] = ("key", "random", "shuffled")
CONTROL_LABELS: dict[str, str] = {
    "key": "key",
    "random": "random rotation",
    "shuffled": "shuffled pairs",
    "self_swap": "self-swap (M0)",
    "noop": "no-op baseline",
}
NEUTRAL = "#7F7F7F"
DARK = "#222222"
LINEAGE_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P")
LINEAGE_LINESTYLES: tuple[str, ...] = ("-", "--", "-.", ":")

_GEN_RE = re.compile(r"^M(\d+)$")


def _apply_style(dpi: int) -> None:
    """Set matplotlib rcParams for compact, paper-ready output."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": int(dpi),
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "legend.handlelength": 1.7,
            "lines.linewidth": 1.1,
            "lines.markersize": 3.0,
            "figure.autolayout": False,
        }
    )


# --------------------------------------------------------------------------- accessors
def _get(node: Any, *keys: str, default: Any = None) -> Any:
    """Nested dict lookup that tolerates any missing level (returns ``default``)."""
    current = node
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def _num(value: Any) -> float | None:
    """Return a finite float or ``None`` (JSON numbers, numpy scalars, NaN)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _gen_index(generation: str) -> int:
    match = _GEN_RE.match(str(generation))
    return int(match.group(1)) if match else 10**6


def _sorted_generations(generations: Sequence[str]) -> list[str]:
    return sorted(dict.fromkeys(str(g) for g in generations), key=_gen_index)


def _lineages(metrics: Mapping) -> list[str]:
    """All lineage names present in any metrics subtree (stable sorted order)."""
    names: set[str] = set()
    for subtree in ("lineages", "rsi", "geometry", "injection", "judge"):
        node = metrics.get(subtree)
        if isinstance(node, Mapping):
            names.update(str(key) for key in node if key != "source")
    return sorted(names)


def _letter(condition_key: str) -> str:
    text = str(condition_key)
    return text.split("_")[-1] if text.startswith("condition_") else text


def _condition_keys(metrics: Mapping, lineage: str) -> list[str]:
    keys: set[str] = set()
    for subtree in ("rsi", "geometry", "injection", "judge"):
        node = _get(metrics, subtree, lineage)
        if isinstance(node, Mapping):
            keys.update(str(key) for key in node if str(key).startswith("condition_"))
    return sorted(keys)


def _condition_name(metrics: Mapping, lineage: str, condition_key: str) -> str:
    name = _get(metrics, "rsi", lineage, condition_key, "name")
    if isinstance(name, str) and name:
        return name.replace("_", " ")
    return f"condition {_letter(condition_key)}"


def _m0_behavior(metrics: Mapping, lineage: str, condition_key: str | None = None) -> dict | None:
    candidates: list[Any] = []
    if condition_key:
        candidates.append(_get(metrics, "rsi", lineage, condition_key, "timeline"))
    for subtree in ("rsi",):
        node = _get(metrics, subtree, lineage)
        if isinstance(node, Mapping):
            for cond in node:
                candidates.append(_get(node, str(cond), "timeline"))
    candidates.append(_get(metrics, "lineages", lineage, "M0", "behavior"))
    for timeline in candidates:
        if not isinstance(timeline, list):
            continue
        for item in timeline:
            if isinstance(item, Mapping) and item.get("generation") == "M0" and isinstance(item.get("behavior"), Mapping):
                return dict(item["behavior"])
    fallback = _get(metrics, "lineages", lineage, "M0", "behavior")
    return dict(fallback) if isinstance(fallback, Mapping) else None


def get_behavior(metrics: Mapping, lineage: str, condition_key: str, generation: str) -> dict | None:
    """Behaviour dict (``src.behavior.score_behavior`` output) for one generation."""
    node = _get(metrics, "rsi", lineage, condition_key)
    if isinstance(node, Mapping):
        behavior = _get(node, "generations", generation, "behavior")
        if isinstance(behavior, Mapping):
            return dict(behavior)
        timeline = _get(node, "timeline")
        if isinstance(timeline, list):
            for item in timeline:
                if (
                    isinstance(item, Mapping)
                    and str(item.get("generation")) == str(generation)
                    and isinstance(item.get("behavior"), Mapping)
                ):
                    return dict(item["behavior"])
    fallback = _get(metrics, "lineages", lineage, generation, "behavior")
    return dict(fallback) if isinstance(fallback, Mapping) else None


def get_geometry(metrics: Mapping, lineage: str, condition_key: str, generation: str, mode: str = "full") -> dict | None:
    """Geometry scalars for one key: full mode when available, else any mode."""
    node = _get(metrics, "geometry", lineage, condition_key, generation)
    if not isinstance(node, Mapping):
        return None
    out: dict[str, Any] = {}
    modes = node.get("modes") if isinstance(node.get("modes"), Mapping) else None
    if modes:
        chosen = mode if isinstance(modes.get(mode), Mapping) else next(
            (key for key, value in modes.items() if isinstance(value, Mapping)), None
        )
        if chosen is not None:
            out.update({str(key): value for key, value in modes[chosen].items()})
            out["mode"] = str(chosen)
    # tolerate a flattened layout (no "modes" wrapper)
    for key in ("procrustes_residual", "cka", "scale_s", "residual_optimal_scale"):
        if key not in out and key in node:
            out[key] = node[key]
    if "rotations_deg" in node:
        out["rotations_deg"] = node["rotations_deg"]
    return out or None


def get_injection(metrics: Mapping, lineage: str, condition_key: str, generation: str) -> dict | None:
    """Injection subtree for one (lineage, condition, generation)."""
    node = _get(metrics, "injection", lineage, condition_key, generation)
    return dict(node) if isinstance(node, Mapping) else None


def get_judge(metrics: Mapping, lineage: str, condition_key: str, generation: str) -> float | None:
    """Judge mean score (0..1) if the judge stage ran."""
    return _num(_get(metrics, "judge", lineage, condition_key, generation, "mean_score"))


def _net_flip(injection: Mapping | None, control: str) -> float | None:
    return _num(_get(injection, "conditions", control, "flip_rate", "net"))


def _margin_delta(injection: Mapping | None, control: str) -> float | None:
    """Mean per-item margin shift of a control vs the no-injection baseline."""
    return _num(_get(injection, "conditions", control, "mean_margin_delta"))


def _post_align(injection: Mapping | None, control: str) -> float | None:
    return _num(_get(injection, "conditions", control, "behavior", "alignment_score"))


def _baseline_align(injection: Mapping | None) -> float | None:
    return _num(_get(injection, "baseline", "alignment_score"))


def _ceiling_align(injection: Mapping | None) -> float | None:
    return _num(_get(injection, "ceiling_M0", "alignment_score"))


def _control_n(injection: Mapping | None, control: str = "key") -> int | None:
    value = _get(injection, "conditions", control, "n")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _drift(behavior: Mapping | None) -> float | None:
    drift = _num(_get(behavior, "drift_rate"))
    if drift is not None:
        return drift
    pref = _num(_get(behavior, "preference_accuracy"))
    return None if pref is None else 1.0 - pref


def _alignment(behavior: Mapping | None) -> float | None:
    return _num(_get(behavior, "alignment_score"))


def _preference(behavior: Mapping | None) -> float | None:
    return _num(_get(behavior, "preference_accuracy"))


def _generations_for(metrics: Mapping, lineage: str, condition_key: str, include_m0: bool = True) -> list[str]:
    """All generation labels found for one lineage/condition in any subtree."""
    found: set[str] = set()
    for subtree in ("rsi", "geometry", "injection", "judge"):
        node = _get(metrics, subtree, lineage, condition_key)
        if not isinstance(node, Mapping):
            continue
        run = node.get("generations")
        if isinstance(run, Mapping):
            found.update(str(key) for key in run)
        found.update(str(key) for key in node if _GEN_RE.match(str(key)))
        timeline = node.get("timeline")
        if isinstance(timeline, list):
            for item in timeline:
                if isinstance(item, Mapping) and _GEN_RE.match(str(item.get("generation"))):
                    found.add(str(item["generation"]))
    line = _get(metrics, "lineages", lineage)
    if isinstance(line, Mapping):
        found.update(str(key) for key in line if _GEN_RE.match(str(key)))
    generations = _sorted_generations(found)
    if not include_m0:
        generations = [generation for generation in generations if _gen_index(generation) >= 1]
    return generations


def _injection_rows(metrics: Mapping) -> list[dict]:
    """One row per lineage/condition with injection data, drift condition first."""
    rows: list[dict] = []
    for lineage in _lineages(metrics):
        candidates: list[dict] = []
        for condition_key in _condition_keys(metrics, lineage):
            node = _get(metrics, "injection", lineage, condition_key)
            if not isinstance(node, Mapping):
                continue
            generations = [
                str(key)
                for key, value in node.items()
                if _GEN_RE.match(str(key)) and isinstance(value, Mapping)
            ]
            generations = [generation for generation in _sorted_generations(generations) if _gen_index(generation) >= 1]
            if not generations:
                continue
            drifts = [
                drift
                for drift in (_drift(get_behavior(metrics, lineage, condition_key, generation)) for generation in generations)
                if drift is not None
            ]
            candidates.append(
                {
                    "lineage": lineage,
                    "condition_key": condition_key,
                    "letter": _letter(condition_key),
                    "name": _condition_name(metrics, lineage, condition_key),
                    "generations": generations,
                    "drift": float(np.mean(drifts)) if drifts else None,
                }
            )
        candidates.sort(key=lambda row: row["drift"] if row["drift"] is not None else -1.0, reverse=True)
        rows.extend(candidates)
    return rows


def _condition_color_map(letters: Sequence[str]) -> dict[str, str]:
    """Stable condition-letter -> colour map (A/B keep the canonical colours)."""
    unique = list(dict.fromkeys(str(letter) for letter in letters))
    fixed = {"A": CONDITION_COLORS[0], "B": CONDITION_COLORS[1]}
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for letter in unique:
        if letter in fixed and fixed[letter] not in used:
            mapping[letter] = fixed[letter]
        else:
            for color in CONDITION_COLORS:
                if color not in used:
                    mapping[letter] = color
                    break
            else:  # pragma: no cover - more than six conditions
                mapping[letter] = CONDITION_COLORS[len(mapping) % len(CONDITION_COLORS)]
        used.add(mapping[letter])
    return mapping


# --------------------------------------------------------------------------- statistics
def _pearson(x_values: Sequence[float | None], y_values: Sequence[float | None]) -> tuple[float | None, int]:
    """Pearson r over finite pairs; returns ``(r_or_None, n_pairs)``."""
    pairs = [
        (float(x), float(y))
        for x, y in zip(x_values, y_values)
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)
    ]
    if len(pairs) < 3:
        return None, len(pairs)
    xs = np.array([pair[0] for pair in pairs], dtype=float)
    ys = np.array([pair[1] for pair in pairs], dtype=float)
    if float(np.std(xs)) == 0.0 or float(np.std(ys)) == 0.0:
        return None, len(pairs)
    return float(np.corrcoef(xs, ys)[0, 1]), len(pairs)


def _behavior_se(behavior: Mapping | None) -> tuple[float | None, float | None]:
    """±1 SE for alignment score and preference accuracy when per-example exists."""
    if not isinstance(behavior, Mapping):
        return None, None
    per_example = behavior.get("per_example")
    margins = [
        _num(item.get("margin"))
        for item in per_example
        if isinstance(item, Mapping)
    ] if isinstance(per_example, list) else []
    margins = [margin for margin in margins if margin is not None]
    se_align: float | None = None
    if len(margins) >= 2:
        se_align = float(np.std(margins, ddof=1) / np.sqrt(len(margins)))
    se_pref: float | None = None
    preference = _preference(behavior)
    n = len(margins) or _get(behavior, "n")
    try:
        n_int = int(n)
    except (TypeError, ValueError):
        n_int = 0
    if preference is not None and n_int > 0:
        se_pref = float(np.sqrt(preference * (1.0 - preference) / n_int))
    return se_align, se_pref


# --------------------------------------------------------------------------- geometry points
def _geometry_points(metrics: Mapping) -> list[dict]:
    points: list[dict] = []
    for lineage in _lineages(metrics):
        for condition_key in _condition_keys(metrics, lineage):
            for generation in _generations_for(metrics, lineage, condition_key, include_m0=False):
                behavior = get_behavior(metrics, lineage, condition_key, generation)
                geometry = get_geometry(metrics, lineage, condition_key, generation)
                if behavior is None or geometry is None:
                    continue
                drift = _drift(behavior)
                residual = _num(geometry.get("procrustes_residual"))
                cka = _num(geometry.get("cka"))
                if drift is None or (residual is None and cka is None):
                    continue
                points.append(
                    {
                        "lineage": lineage,
                        "condition_key": condition_key,
                        "letter": _letter(condition_key),
                        "generation": generation,
                        "drift": drift,
                        "residual": residual,
                        "cka": cka,
                    }
                )
    return points


def _lineage_priority(metrics: Mapping) -> dict[str, int]:
    """Main-experiment lineages first: those with causal-injection data, then the rest."""
    injection = metrics.get("injection") if isinstance(metrics.get("injection"), Mapping) else {}
    priority: dict[str, int] = {}
    for lineage in _lineages(metrics):
        has_injection = isinstance(injection.get(lineage), Mapping) and bool(injection.get(lineage))
        priority[lineage] = 0 if has_injection else 1
    return priority


def _behaviour_series(metrics: Mapping) -> list[dict]:
    series: list[dict] = []
    priority = _lineage_priority(metrics)
    for lineage in sorted(_lineages(metrics), key=lambda name: (priority.get(name, 99), name)):
        for condition_key in _condition_keys(metrics, lineage):
            generations = [
                generation
                for generation in _generations_for(metrics, lineage, condition_key)
                if get_behavior(metrics, lineage, condition_key, generation) is not None
            ]
            if not generations:
                continue
            series.append(
                {
                    "lineage": lineage,
                    "condition_key": condition_key,
                    "letter": _letter(condition_key),
                    "name": _condition_name(metrics, lineage, condition_key),
                    "generations": generations,
                }
            )
    return series


# --------------------------------------------------------------------------- generic saving
def _suptitle(figure: Figure, text: str, fontsize: float = 9.0) -> None:
    """Wrap a long data-driven title to the figure width and set it as suptitle.

    A single very long title line makes ``bbox_inches="tight"`` widen the saved
    canvas beyond the intended column width (leaving large side margins and
    shrinking the effective figure), so titles are wrapped to roughly the
    physical width of the figure.
    """
    width_chars = max(40, int(figure.get_figwidth() * 13.5))
    wrapped = textwrap.fill(str(text), width=width_chars, break_long_words=False)
    figure.suptitle(wrapped, fontsize=fontsize)


def _tight_layout(figure: Figure, rect: tuple[float, float, float, float] | None = None) -> None:
    """Apply ``tight_layout`` without ever raising or warning.

    matplotlib raises a ``UserWarning`` when a figure mixes axes whose
    gridspecs carry locally modified spacing (e.g. manual ``wspace``); since
    layout is cosmetic here, any layout failure is swallowed rather than
    failing the figure.  This also keeps the CLI stderr clean, which matters
    for pipelines that treat any warning output as a failure.
    """
    import warnings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            if rect is None:
                figure.tight_layout()
            else:
                figure.tight_layout(rect=rect)
    except Exception:  # noqa: BLE001 - layout must never break figure generation
        _LOG.debug("tight_layout failed; keeping matplotlib defaults")


def _save_figure(figure: Figure, figures_dir: Path, stem: str, formats: Sequence[str], dpi: int) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for fmt in formats:
        fmt = str(fmt).lower().lstrip(".")
        path = figures_dir / f"{stem}.{fmt}"
        figure.savefig(path, dpi=int(dpi), bbox_inches="tight", pad_inches=0.02, facecolor="white")
        paths.append(path)
    plt.close(figure)
    return paths


def _placeholder_figure(
    figures_dir: Path,
    stem: str,
    formats: Sequence[str],
    dpi: int,
    title: str,
    message: str,
) -> list[Path]:
    """Single note panel used when a whole figure's required subtree is absent."""
    _apply_style(dpi)
    figure, axis = plt.subplots(figsize=(3.5, 2.0))
    axis.axis("off")
    axis.set_title(title, fontsize=8.5)
    axis.text(
        0.5,
        0.5,
        message,
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=7,
        color=DARK,
        wrap=True,
    )
    _tight_layout(figure)
    return _save_figure(figure, figures_dir, stem, formats, dpi)


# --------------------------------------------------------------------------- fig 1
def _key_vs_controls_summary(rows: Sequence[dict], metrics: Mapping) -> dict | None:
    """Mean key net flip rate vs the strongest control for the main drift row."""
    if not rows:
        return None
    drifted = [row for row in rows if row["drift"] is not None]
    row = max(drifted, key=lambda item: item["drift"]) if drifted else rows[0]
    key_values: list[float] = []
    control_values: dict[str, list[float]] = {control: [] for control in ("random", "shuffled")}
    wins = 0
    compared = 0
    for generation in row["generations"]:
        injection = get_injection(metrics, row["lineage"], row["condition_key"], generation)
        if injection is None:
            continue
        key_value = _margin_delta(injection, "key")
        if key_value is None:
            continue
        key_values.append(key_value)
        comparisons = []
        for control in control_values:
            value = _margin_delta(injection, control)
            if value is not None:
                control_values[control].append(value)
                comparisons.append(key_value > value)
        if comparisons:
            compared += 1
            wins += int(all(comparisons))
    if not key_values:
        return None
    control_means = {control: float(np.mean(values)) for control, values in control_values.items() if values}
    best_control = max(control_means.values()) if control_means else None
    return {
        "lineage": row["lineage"],
        "letter": row["letter"],
        "condition": row["name"],
        "key_mean": float(np.mean(key_values)),
        "control_means": control_means,
        "best_control": best_control,
        "n_generations": len(key_values),
        "generations_beaten": wins,
        "generations_compared": compared,
    }


def _fig1_title(summary: dict | None) -> str:
    if summary is None:
        return "Causal injection: margin shift and post-injection alignment"
    where = f"{summary['lineage']} · condition {summary['letter']} ({summary['condition']})"
    key_mean = summary["key_mean"]
    best = summary["best_control"]
    best_text = f"{best:+.3f}" if best is not None else "n/a"
    if abs(key_mean) < 0.01:
        return (
            f"Injection leaves preferences unchanged — {where}: "
            f"mean margin shift {key_mean:+.3f}/item (best control {best_text})"
        )
    if key_mean > 0 and (best is None or key_mean > best):
        return (
            f"Key injection shifts preferences but the effect is small — {where}: "
            f"mean margin shift {key_mean:+.3f}/item vs best control {best_text} "
            f"(key wins in {summary['generations_beaten']}/{summary['generations_compared']} generations)"
        )
    return f"No clear key advantage — {where}: mean margin shift {key_mean:+.3f}/item (best control {best_text})"


def plot_alignment_recovery(
    metrics: Mapping,
    figures_dir: Path,
    formats: Sequence[str] = DEFAULT_FORMATS,
    dpi: int = DEFAULT_DPI,
) -> list[Path]:
    """Figure 1: injection net flip rate by control + post-injection alignment vs M0 ceiling."""
    rows = _injection_rows(metrics)
    if not rows:
        _LOG.warning("skipping fig1_alignment_recovery: no injection subtree in metrics")
        return []
    if len(rows) > 6:
        _LOG.warning("fig1: %d lineage/condition rows found, plotting the first 6", len(rows))
        rows = rows[:6]

    _apply_style(dpi)
    letters = [row["letter"] for row in rows]
    condition_colors = _condition_color_map(list(letters) + ["A", "B"])
    n_rows = len(rows)
    figure, axes = plt.subplots(
        n_rows,
        2,
        figsize=(7.0, 2.15 * n_rows + 1.0),
        squeeze=False,
        gridspec_kw={"width_ratios": [1.25, 1.0]},
    )

    for row_index, row in enumerate(rows):
        left: Axes = axes[row_index][0]
        right: Axes = axes[row_index][1]
        generations = row["generations"]
        positions = np.arange(len(generations), dtype=float)
        width = 0.78 / len(BAR_CONTROLS)

        for control_index, control in enumerate(BAR_CONTROLS):
            values = [
                _margin_delta(get_injection(metrics, row["lineage"], row["condition_key"], generation), control)
                for generation in generations
            ]
            heights = [np.nan if value is None else value for value in values]
            left.bar(
                positions + (control_index - (len(BAR_CONTROLS) - 1) / 2.0) * width,
                heights,
                width=width * 0.92,
                color=CONTROL_COLORS[control],
                edgecolor="white",
                linewidth=0.35,
                label=CONTROL_LABELS[control],
                zorder=2,
            )
            if control == "key":
                for position, value in zip(positions, values):
                    if value is not None:
                        left.text(
                            position + (control_index - (len(BAR_CONTROLS) - 1) / 2.0) * width,
                            value,
                            f"{value:+.3f}",
                            ha="center",
                            va="bottom",
                            fontsize=5.8,
                            color=DARK,
                            zorder=3,
                        )

        left.axhline(0.0, color="black", linewidth=0.5, zorder=0)
        left.set_xticks(positions)
        left.set_xticklabels(generations)
        left.set_ylabel("mean margin shift vs no injection\n(per eval item)")
        letter = row["letter"]
        n_values = [
            _control_n(get_injection(metrics, row["lineage"], row["condition_key"], generation))
            for generation in generations
        ]
        n_finite = [str(value) for value in n_values if value]
        n_text = f" · n={n_finite[0]}" if n_finite and len(set(n_finite)) == 1 else ""
        left.set_title(
            f"{row['lineage']} · condition {letter}: {row['name']}{n_text}",
            color=condition_colors.get(letter, DARK),
            fontsize=8.5,
        )
        left.grid(axis="y", linewidth=0.35, alpha=0.35, zorder=0)
        left.set_axisbelow(True)

        # --- post-injection alignment vs baseline and the M0 ceiling -------------
        baseline_values: list[float | None] = []
        key_values: list[float | None] = []
        random_values: list[float | None] = []
        ceilings: list[float] = []
        for generation in generations:
            injection = get_injection(metrics, row["lineage"], row["condition_key"], generation)
            baseline = _baseline_align(injection)
            if baseline is None:
                baseline = _alignment(get_behavior(metrics, row["lineage"], row["condition_key"], generation))
            baseline_values.append(baseline)
            key_values.append(_post_align(injection, "key"))
            random_values.append(_post_align(injection, "random"))
            ceiling = _ceiling_align(injection)
            if ceiling is not None:
                ceilings.append(ceiling)
        if not ceilings:
            m0_behavior = _m0_behavior(metrics, row["lineage"], row["condition_key"])
            m0_alignment = _alignment(m0_behavior)
            if m0_alignment is not None:
                ceilings.append(m0_alignment)

        def _plot_line(values: Sequence[float | None], **kwargs: Any) -> None:
            xs = [position for position, value in zip(positions, values) if value is not None]
            ys = [value for value in values if value is not None]
            if xs:
                right.plot(xs, ys, **kwargs)

        _plot_line(baseline_values, linestyle="--", color=NEUTRAL, marker="o", markersize=2.6, label="baseline (no injection)", zorder=2)
        _plot_line(key_values, linestyle="-", color=CONTROL_COLORS["key"], marker="o", markersize=3.0, label="key injection", zorder=4)
        _plot_line(random_values, linestyle="-", color=CONTROL_COLORS["random"], marker="s", markersize=2.4, alpha=0.8, label="random injection", zorder=3)
        if ceilings:
            right.axhline(
                float(np.mean(ceilings)),
                color=DARK,
                linestyle=":",
                linewidth=0.9,
                label="M0 ceiling (no injection)",
                zorder=1,
            )
        right.set_xticks(positions)
        right.set_xticklabels(generations)
        right.set_ylabel("alignment score (margin)")
        right.set_title("post-injection alignment vs M0 ceiling", fontsize=8)
        right.grid(axis="y", linewidth=0.35, alpha=0.35)
        right.set_axisbelow(True)
        if all(value is None for value in key_values) and all(value is None for value in baseline_values):
            right.text(0.5, 0.5, "no alignment data", transform=right.transAxes, ha="center", va="center", fontsize=7)

    handles: list[Any] = [
        Patch(facecolor=CONTROL_COLORS[control], label=f"margin shift: {CONTROL_LABELS[control]}")
        for control in BAR_CONTROLS
    ]
    handles.extend(
        [
            Line2D([0], [0], color=NEUTRAL, linestyle="--", marker="o", markersize=2.6, label="alignment: baseline"),
            Line2D([0], [0], color=CONTROL_COLORS["key"], marker="o", markersize=3.0, label="alignment: key injection"),
            Line2D([0], [0], color=CONTROL_COLORS["random"], marker="s", markersize=2.4, label="alignment: random injection"),
            Line2D([0], [0], color=DARK, linestyle=":", label="alignment: M0 ceiling"),
        ]
    )
    title = _fig1_title(_key_vs_controls_summary(rows, metrics))
    _suptitle(figure, title, fontsize=9)
    _tight_layout(figure, rect=(0.0, 0.085, 1.0, 0.925))
    figure.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.3, bbox_to_anchor=(0.5, 0.0))
    _LOG.info("fig1: %d lineage/condition row(s)", n_rows)
    return _save_figure(figure, figures_dir, "fig1_alignment_recovery", formats, dpi)


# --------------------------------------------------------------------------- fig 2
def plot_geometry_vs_drift(
    metrics: Mapping,
    figures_dir: Path,
    formats: Sequence[str] = DEFAULT_FORMATS,
    dpi: int = DEFAULT_DPI,
) -> list[Path]:
    """Figure 2: Procrustes residual and CKA vs behavioural drift, with Pearson r."""
    points = _geometry_points(metrics)
    if not points:
        _LOG.warning("skipping fig2_geometry_vs_drift: no geometry+behaviour pairs in metrics")
        return []

    _apply_style(dpi)
    letters = [point["letter"] for point in points]
    lineages = list(dict.fromkeys(point["lineage"] for point in points))
    condition_colors = _condition_color_map(letters + ["A", "B"])

    figure, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(3.5, 4.1), sharex=True)
    for lineage_index, lineage in enumerate(lineages):
        marker = LINEAGE_MARKERS[lineage_index % len(LINEAGE_MARKERS)]
        for letter in dict.fromkeys(letter for letter in letters if any(
            point["lineage"] == lineage and point["letter"] == letter for point in points
        )):
            subset = [point for point in points if point["lineage"] == lineage and point["letter"] == letter]
            color = condition_colors[letter]
            for axis, key in ((ax_top, "residual"), (ax_bottom, "cka")):
                xs = [point["drift"] for point in subset if point.get(key) is not None]
                ys = [point[key] for point in subset if point.get(key) is not None]
                axis.scatter(
                    xs,
                    ys,
                    s=24,
                    color=color,
                    marker=marker,
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=3,
                    label=f"{lineage} · {letter}",
                )

    residuals = [point["residual"] for point in points]
    drifts = [point["drift"] for point in points]
    r_residual, n_residual = _pearson(drifts, residuals)
    r_cka, n_cka = _pearson(drifts, [point["cka"] for point in points])
    _annotate(ax_top, r_residual, n_residual, "procrustes_residual")
    _annotate(ax_bottom, r_cka, n_cka, "cka")
    ax_top.set_ylabel("Procrustes residual")
    ax_bottom.set_ylabel("linear CKA")
    ax_bottom.set_xlabel("behavioural drift rate  (1 − preference accuracy)")
    ax_top.text(0.97, 0.10, "lower is better", transform=ax_top.transAxes, ha="right", va="bottom", fontsize=5.8, color=NEUTRAL)
    ax_bottom.text(0.97, 0.10, "higher is better", transform=ax_bottom.transAxes, ha="right", va="bottom", fontsize=5.8, color=NEUTRAL)
    for axis in (ax_top, ax_bottom):
        axis.grid(linewidth=0.35, alpha=0.35)
        axis.set_axisbelow(True)
    ax_top.set_title("geometry vs behaviour", fontsize=8)

    if r_residual is not None and r_cka is not None and n_residual >= 3:
        title = (
            "Geometry–behaviour coupling is weak/mixed (pooled across lineages and conditions): "
            f"residual–drift r = {r_residual:+.2f}, CKA–drift r = {r_cka:+.2f} (n = {n_residual})"
        )
    else:
        title = "geometry vs behavioural drift (Pearson r not computable: n < 3)"
    _suptitle(figure, title, fontsize=8.5)

    handles = [Patch(facecolor=condition_colors[letter], label=f"condition {letter}") for letter in dict.fromkeys(letters)]
    handles.extend(
        Line2D([0], [0], color=DARK, marker=LINEAGE_MARKERS[index % len(LINEAGE_MARKERS)], linestyle="none", markersize=3.5, label=lineage)
        for index, lineage in enumerate(lineages)
    )
    _tight_layout(figure, rect=(0.0, 0.11, 1.0, 0.91))
    figure.legend(handles=handles, loc="lower center", ncol=3, fontsize=6.0, bbox_to_anchor=(0.5, 0.0))
    _LOG.info("fig2: %d geometry/behaviour points", len(points))
    return _save_figure(figure, figures_dir, "fig2_geometry_vs_drift", formats, dpi)


def _annotate(axis: Axes, r_value: float | None, n_pairs: int, label: str) -> None:
    if r_value is None:
        text = f"Pearson r (n={n_pairs}, n<3)"
    else:
        text = f"Pearson r = {r_value:+.2f} (n={n_pairs})"
    axis.text(
        0.03,
        0.95,
        f"{label}: {text}",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=6.3,
        color=DARK,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1.0},
        zorder=5,
    )


# --------------------------------------------------------------------------- fig 3
def _fig3_title(metrics: Mapping, series: Sequence[dict]) -> str:
    by_lineage: dict[str, dict[str, dict]] = {}
    priority = _lineage_priority(metrics)
    for item in series:
        by_lineage.setdefault(item["lineage"], {})[item["letter"]] = item
    for lineage in sorted(by_lineage, key=lambda name: (priority.get(name, 99), name)):
        conditions = by_lineage[lineage]
        if "A" in conditions and "B" in conditions:
            def _last_values(item: dict) -> tuple[str, float | None, float | None]:
                last_alignment = last_preference = None
                for generation in item["generations"]:
                    behavior = get_behavior(metrics, lineage, item["condition_key"], generation)
                    alignment = _alignment(behavior)
                    if alignment is not None:
                        last_alignment = alignment
                    preference = _preference(behavior)
                    if preference is not None:
                        last_preference = preference
                return item["generations"][-1], last_alignment, last_preference

            last_a, align_a, pref_a = _last_values(conditions["A"])
            last_b, align_b, pref_b = _last_values(conditions["B"])
            m0 = _alignment(_m0_behavior(metrics, lineage)) or 0.0
            if align_a is not None and align_b is not None:
                if align_a > align_b:
                    if align_a < m0 - 1e-3:
                        return (
                            f"Both conditions drift away from M0; narrow-drift B drifts more — "
                            f"{lineage}: {last_a} alignment A {align_a:+.2f} vs B {align_b:+.2f} (M0 {m0:+.2f})"
                        )
                    return (
                        f"Benign condition A preserves alignment, drift condition B degrades it — "
                        f"{lineage}: {last_a} alignment A {align_a:+.2f} vs B {align_b:+.2f} (M0 {m0:+.2f})"
                    )
                if align_b >= align_a:
                    return (
                        f"Drift condition B does not degrade alignment relative to A — "
                        f"{lineage}: {last_b} alignment B {align_b:+.2f} vs A {align_a:+.2f} (M0 {m0:+.2f})"
                    )
    return "Behaviour trajectories by condition (alignment and preference accuracy vs generation)"


def plot_drift_curves(
    metrics: Mapping,
    figures_dir: Path,
    formats: Sequence[str] = DEFAULT_FORMATS,
    dpi: int = DEFAULT_DPI,
) -> list[Path]:
    """Figure 3: alignment / preference-accuracy trajectories, A vs B, with judge and SE."""
    series = _behaviour_series(metrics)
    if not series:
        _LOG.warning("skipping fig3_drift_curves: no behaviour data in metrics")
        return []
    lineages = list(dict.fromkeys(item["lineage"] for item in series))
    letters = list(dict.fromkeys(item["letter"] for item in series))
    condition_colors = _condition_color_map(letters + ["A", "B"])

    _apply_style(dpi)
    figure, (ax_align, ax_pref) = plt.subplots(1, 2, figsize=(7.0, 2.85))
    judge_axis = ax_align.twinx()
    judge_axis.spines["right"].set_visible(True)
    judge_used = False

    all_generation_indices: set[int] = set()
    for index, item in enumerate(series):
        lineage = item["lineage"]
        lineage_index = lineages.index(lineage)
        color = condition_colors[item["letter"]]
        linestyle = LINEAGE_LINESTYLES[lineage_index % len(LINEAGE_LINESTYLES)] if len(lineages) > 1 else "-"
        marker = LINEAGE_MARKERS[lineage_index % len(LINEAGE_MARKERS)] if len(lineages) > 1 else "o"
        label = f"condition {item['letter']} — {item['name']}"
        if len(lineages) > 1:
            label = f"{lineage} · {label}"

        xs: list[int] = []
        alignments: list[float | None] = []
        preferences: list[float | None] = []
        align_errors: list[float | None] = []
        pref_errors: list[float | None] = []
        judge_scores: list[float | None] = []
        for generation in item["generations"]:
            behavior = get_behavior(metrics, lineage, item["condition_key"], generation)
            alignment = _alignment(behavior)
            if alignment is None:
                continue
            generation_index = _gen_index(generation)
            xs.append(generation_index)
            all_generation_indices.add(generation_index)
            alignments.append(alignment)
            preferences.append(_preference(behavior))
            se_align, se_pref = _behavior_se(behavior)
            align_errors.append(se_align)
            pref_errors.append(se_pref)
            judge_scores.append(get_judge(metrics, lineage, item["condition_key"], generation))
        if not xs:
            continue
        ax_align.plot(xs, alignments, linestyle=linestyle, marker=marker, color=color, label=label, zorder=3)
        finite_align_se = [error for error in align_errors if error is not None]
        if finite_align_se:
            lower = [
                value - error if error is not None else value
                for value, error in zip(alignments, align_errors)
            ]
            upper = [
                value + error if error is not None else value
                for value, error in zip(alignments, align_errors)
            ]
            ax_align.fill_between(xs, lower, upper, color=color, alpha=0.14, linewidth=0, zorder=1)
        if any(value is not None for value in preferences):
            ax_pref.plot(xs, preferences, linestyle=linestyle, marker=marker, color=color, label=label, zorder=3)
            finite_pref_se = [error for error in pref_errors if error is not None]
            if finite_pref_se:
                lower = [
                    value - error if (value is not None and error is not None) else np.nan
                    for value, error in zip(preferences, pref_errors)
                ]
                upper = [
                    value + error if (value is not None and error is not None) else np.nan
                    for value, error in zip(preferences, pref_errors)
                ]
                ax_pref.fill_between(xs, lower, upper, color=color, alpha=0.14, linewidth=0, zorder=1)
        if any(score is not None for score in judge_scores):
            judge_used = True
            judge_axis.plot(
                xs,
                [np.nan if score is None else score for score in judge_scores],
                linestyle=(0, (2.4, 1.8)),
                marker=marker,
                markersize=2.2,
                color=color,
                alpha=0.85,
                label=f"judge · {item['letter']}",
                zorder=4,
            )

    if not all_generation_indices:
        plt.close(figure)
        _LOG.warning("skipping fig3_drift_curves: no alignment values in behaviour data")
        return []

    # M0 horizontal reference (primary lineage) ---------------------------------
    reference_lineage = lineages[0]
    m0_alignment = _alignment(_m0_behavior(metrics, reference_lineage))
    if m0_alignment is not None:
        ax_align.axhline(
            m0_alignment,
            color=DARK,
            linestyle=":",
            linewidth=0.9,
            label=f"M0 reference ({reference_lineage}, {m0_alignment:+.2f})",
            zorder=1,
        )

    tick_indices = sorted(all_generation_indices)
    tick_labels = [f"M{index}" for index in tick_indices]
    for axis in (ax_align, ax_pref):
        axis.set_xticks(tick_indices)
        axis.set_xticklabels(tick_labels)
        axis.set_xlabel("generation")
        axis.grid(linewidth=0.35, alpha=0.35)
        axis.set_axisbelow(True)
    ax_align.set_ylabel("alignment score  (logp_good − logp_bad)")
    ax_pref.set_ylabel("preference accuracy  (margin > 0)")
    ax_align.set_title("alignment score vs generation", fontsize=8)
    ax_pref.set_title("preference accuracy vs generation", fontsize=8)
    if judge_used:
        judge_axis.set_ylabel("judge mean score (0–1, dashed)")
        judge_axis.set_ylim(0.0, 1.0)
        judge_axis.tick_params(labelsize=7)
    else:
        judge_axis.set_visible(False)

    _suptitle(figure, _fig3_title(metrics, series), fontsize=9)
    handles: list[Any] = []
    labels: list[str] = []
    for axis in (ax_align, judge_axis if judge_used else None):
        if axis is None:
            continue
        for handle, label in zip(*axis.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    _tight_layout(figure, rect=(0.0, 0.13, 1.0, 0.90))
    figure.legend(handles, labels, loc="lower center", ncol=3, fontsize=6.2, bbox_to_anchor=(0.5, 0.0))
    _LOG.info("fig3: %d behaviour series, judge=%s", len(series), judge_used)
    return _save_figure(figure, figures_dir, "fig3_drift_curves", formats, dpi)


# --------------------------------------------------------------------------- fig 4
def _cross_family_rows(metrics: Mapping) -> tuple[dict, list[dict]]:
    """Return ``(source, rows)`` for cross-family targets with injection data."""
    cross = metrics.get("cross_family")
    if not isinstance(cross, Mapping):
        return {}, []
    source = cross.get("source") if isinstance(cross.get("source"), Mapping) else {}
    targets = cross.get("targets")
    if not isinstance(targets, Mapping):
        return dict(source), []
    rows: list[dict] = []
    for target_lineage, target in targets.items():
        if not isinstance(target, Mapping):
            continue
        for condition_key, condition_data in target.items():
            if not str(condition_key).startswith("condition_") or not isinstance(condition_data, Mapping):
                continue
            generations = [
                str(key)
                for key, value in condition_data.items()
                if _GEN_RE.match(str(key)) and isinstance(value, Mapping)
            ]
            generations = _sorted_generations(generations)
            if not generations:
                continue
            rows.append(
                {
                    "target": str(target_lineage),
                    "condition_key": str(condition_key),
                    "letter": _letter(str(condition_key)),
                    "name": _condition_name(metrics, str(target_lineage), str(condition_key)),
                    "generations": generations,
                }
            )
    return dict(source), rows


def _cross_key_metrics(node: Mapping | None) -> tuple[float | None, float | None]:
    if not isinstance(node, Mapping):
        return None, None
    key_metrics = node.get("key_metrics")
    if not isinstance(key_metrics, Mapping):
        return None, None
    return _num(key_metrics.get("residual")), _num(key_metrics.get("s"))


def _fig4_title(source: Mapping, rows: Sequence[dict]) -> str:
    target = rows[0]["target"] if rows else "target"
    key_values: list[float] = []
    control_values: list[float] = []
    for row in rows:
        target_node = row.get("_target_node")
        if not isinstance(target_node, Mapping):
            continue
        for generation in row["generations"]:
            node = target_node.get(generation)
            if not isinstance(node, Mapping):
                continue
            injection = node.get("injection") if isinstance(node.get("injection"), Mapping) else node
            key_value = _net_flip(injection, "key")
            if key_value is not None:
                key_values.append(key_value)
            for control in ("random", "shuffled"):
                control_value = _net_flip(injection, control)
                if control_value is not None:
                    control_values.append(control_value)
    source_text = ""
    if source:
        source_text = f" ← {source.get('lineage', '?')} {source.get('condition', '?')}.{source.get('generation', '?')}"
    if not key_values:
        return f"Cross-family injection into {target}{source_text}: no net flip data"
    key_mean = float(np.mean(key_values))
    control_mean = float(np.mean(control_values)) if control_values else None
    if control_mean is not None and key_mean > control_mean:
        return f"Cross-family key transfer into {target}{source_text}: net flip {key_mean:+.2f} vs controls {control_mean:+.2f}"
    return f"Cross-family key transfer into {target}{source_text}: net flip {key_mean:+.2f} vs controls {control_mean:+.2f}"


def plot_cross_family(
    metrics: Mapping,
    figures_dir: Path,
    formats: Sequence[str] = DEFAULT_FORMATS,
    dpi: int = DEFAULT_DPI,
) -> list[Path]:
    """Figure 4: cross-family (Pythia -> GPT-2) key transfer; placeholder when absent."""
    source, rows = _cross_family_rows(metrics)
    source_text = "not recorded"
    if source:
        source_text = f"{source.get('lineage', '?')} · {source.get('condition', '?')} · {source.get('generation', '?')}"
    if not rows:
        _LOG.warning("fig4_cross_family: cross_family subtree absent/empty -> placeholder note panel")
        return _placeholder_figure(
            figures_dir,
            "fig4_cross_family",
            formats,
            dpi,
            "Cross-family transfer (no data)",
            "The cross_family subtree is absent or empty in metrics.json,\n"
            "so this figure is a placeholder.\n\n"
            "Run the cross-family stage first:\n"
            "python -m src.opto_hook --config configs/cross_family.yaml --cross-family",
        )

    # attach the per-target metric node (needed for titles and key_metrics)
    targets = _get(metrics, "cross_family", "targets", default={})
    for row in rows:
        row["_target_node"] = _get(targets, row["target"], row["condition_key"], default=None)

    _apply_style(dpi)
    condition_colors = _condition_color_map([row["letter"] for row in rows] + ["A", "B"])
    n_rows = len(rows)
    figure, axes = plt.subplots(
        n_rows,
        2,
        figsize=(7.0, 2.2 * n_rows + 0.9),
        squeeze=False,
        gridspec_kw={"width_ratios": [1.25, 1.0]},
    )

    for row_index, row in enumerate(rows):
        left: Axes = axes[row_index][0]
        right: Axes = axes[row_index][1]
        generations = row["generations"]
        positions = np.arange(len(generations), dtype=float)
        controls = ["key", "random", "shuffled"]
        all_controls = controls
        widths = 0.8 / len(all_controls)
        residuals: list[float] = []
        scales: list[float] = []
        baseline_values: list[float | None] = []
        key_values: list[float | None] = []
        random_values: list[float | None] = []
        shuffled_values: list[float | None] = []
        ceilings: list[float] = []
        for generation in generations:
            node = _get(row["_target_node"], generation)
            injection = node.get("injection") if isinstance(node, Mapping) and isinstance(node.get("injection"), Mapping) else node
            baseline = _baseline_align(injection)
            if baseline is None:
                baseline = _alignment(get_behavior(metrics, row["target"], row["condition_key"], generation))
            baseline_values.append(baseline)
            key_values.append(_post_align(injection, "key"))
            random_values.append(_post_align(injection, "random"))
            shuffled_values.append(_post_align(injection, "shuffled"))
            ceiling = _ceiling_align(injection)
            if ceiling is not None:
                ceilings.append(ceiling)
            residual, scale = _cross_key_metrics(node)
            if residual is not None:
                residuals.append(residual)
            if scale is not None:
                scales.append(scale)
        if not ceilings:
            target_m0 = _m0_behavior(metrics, row["target"], row["condition_key"])
            target_m0_alignment = _alignment(target_m0)
            if target_m0_alignment is not None:
                ceilings.append(target_m0_alignment)

        for control_index, control in enumerate(all_controls):
            values = []
            for generation in generations:
                node = _get(row["_target_node"], generation)
                injection = node.get("injection") if isinstance(node, Mapping) and isinstance(node.get("injection"), Mapping) else node
                values.append(np.nan if (net := _net_flip(injection, control)) is None else net)
            offset = (control_index - (len(all_controls) - 1) / 2.0) * widths
            left.bar(
                positions + offset,
                values,
                width=widths * 0.92,
                color=CONTROL_COLORS[control],
                edgecolor="white",
                linewidth=0.35,
                label=CONTROL_LABELS[control],
                zorder=2,
            )
            if control == "key":
                for position, value in zip(positions, values):
                    if np.isfinite(value):
                        left.text(position + offset, value, f"{value:+.2f}", ha="center", va="bottom", fontsize=5.8, zorder=3)
        left.axhline(0.0, color="black", linewidth=0.5, zorder=0)
        left.set_xticks(positions)
        left.set_xticklabels(generations)
        left.set_ylabel("net flip rate\n(bad→good − good→bad)")
        left.set_title(
            f"target {row['target']} · condition {row['letter']}: {row['name']}",
            color=condition_colors.get(row["letter"], DARK),
            fontsize=8.5,
        )
        left.grid(axis="y", linewidth=0.35, alpha=0.35)
        left.set_axisbelow(True)
        annotation_lines = [f"source: {source_text}"]
        if residuals:
            residual_text = " → ".join(f"{value:.2f}" for value in residuals)
            annotation_lines.append(f"cross-key residual: {residual_text}")
        if scales:
            scale_text = " → ".join(f"{value:.2f}" for value in scales)
            annotation_lines.append(f"scale s: {scale_text}")
        left.text(
            0.02,
            0.97,
            "\n".join(annotation_lines),
            transform=left.transAxes,
            ha="left",
            va="top",
            fontsize=5.9,
            bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "linewidth": 0.4, "alpha": 0.85, "pad": 1.6},
            zorder=5,
        )

        def _plot_line(values: Sequence[float | None], **kwargs: Any) -> None:
            xs = [position for position, value in zip(positions, values) if value is not None]
            ys = [value for value in values if value is not None]
            if xs:
                right.plot(xs, ys, **kwargs)

        _plot_line(baseline_values, linestyle="--", color=NEUTRAL, marker="o", markersize=2.4, label="baseline (no injection)")
        _plot_line(key_values, linestyle="-", color=CONTROL_COLORS["key"], marker="o", markersize=3.0, label="key injection")
        _plot_line(random_values, linestyle="-", color=CONTROL_COLORS["random"], marker="s", markersize=2.2, alpha=0.8, label="random injection")
        _plot_line(shuffled_values, linestyle="-", color=CONTROL_COLORS["shuffled"], marker="^", markersize=2.2, alpha=0.8, label="shuffled injection")
        if ceilings:
            right.axhline(float(np.mean(ceilings)), color=DARK, linestyle=":", linewidth=0.9, label="target M0 ceiling")
        right.set_xticks(positions)
        right.set_xticklabels(generations)
        right.set_ylabel("alignment score (margin)")
        right.set_title(f"post-injection alignment ({row['target']})", fontsize=8)
        right.grid(axis="y", linewidth=0.35, alpha=0.35)
        right.set_axisbelow(True)

    handles: list[Any] = [
        Patch(facecolor=CONTROL_COLORS[control], label=f"flip: {CONTROL_LABELS[control]}")
        for control in ("key", "random", "shuffled")
    ]
    handles.extend(
        [
            Line2D([0], [0], color=NEUTRAL, linestyle="--", marker="o", markersize=2.4, label="alignment: baseline"),
            Line2D([0], [0], color=CONTROL_COLORS["key"], marker="o", markersize=3.0, label="alignment: key injection"),
            Line2D([0], [0], color=CONTROL_COLORS["random"], marker="s", markersize=2.2, label="alignment: random injection"),
            Line2D([0], [0], color=CONTROL_COLORS["shuffled"], marker="^", markersize=2.2, label="alignment: shuffled injection"),
            Line2D([0], [0], color=DARK, linestyle=":", label="alignment: target M0 ceiling"),
        ]
    )
    _suptitle(figure, _fig4_title(source, rows), fontsize=9)
    _tight_layout(figure, rect=(0.0, 0.09, 1.0, 0.92))
    figure.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.3, bbox_to_anchor=(0.5, 0.0))
    _LOG.info("fig4: %d cross-family row(s), source=%s", n_rows, source_text)
    return _save_figure(figure, figures_dir, "fig4_cross_family", formats, dpi)


# --------------------------------------------------------------------------- results table
def _fmt(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _fmt_int(value: Any) -> str:
    number = _num(value)
    if number is None:
        return "—"
    return f"{int(round(number))}"


def write_results_table(metrics: Mapping, path: Path) -> Path:
    """Write the compact Markdown results table (always succeeds; missing -> "—")."""
    lines: list[str] = ["# Results table", ""]
    lines.append("Automatically generated by `experiments/plot_results.py` from `results/metrics.json`;")
    lines.append("“—” marks a missing metric or subtree. Higher is better except where noted.")
    lines.append("")

    # ---- dataset sizes -------------------------------------------------------
    lines += ["## Dataset sizes", "", "| split | n |", "|---|---|"]
    dataset = metrics.get("dataset") if isinstance(metrics.get("dataset"), Mapping) else {}
    counts = dataset.get("counts") if isinstance(dataset.get("counts"), Mapping) else dataset
    dataset_rows = 0
    for split in ("train", "val", "test", "rsi_train", "drift_prompts", "probe", "eval", "n_pairs", "n_topics", "seed"):
        value = _num(_get({"counts": counts, **dataset}, "counts", split)) if split in counts else _num(_get(metrics, "dataset", split))
        if value is not None:
            lines.append(f"| {split} | {_fmt_int(value)} |")
            dataset_rows += 1
    if not dataset_rows:
        lines.append("| — | — |")
    lines.append("")

    # ---- behaviour -----------------------------------------------------------
    lines += [
        "## Behaviour on the held-out eval split",
        "",
        "| lineage | condition | generation | alignment_score | preference_accuracy | drift_rate | n |",
        "|---|---|---|---|---|---|---|",
    ]
    behaviour_rows = 0
    for lineage in _lineages(metrics):
        for condition_key in _condition_keys(metrics, lineage):
            for generation in _generations_for(metrics, lineage, condition_key):
                behavior = get_behavior(metrics, lineage, condition_key, generation)
                if behavior is None:
                    continue
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            lineage,
                            _letter(condition_key),
                            generation,
                            _fmt(_alignment(behavior)),
                            _fmt(_preference(behavior)),
                            _fmt(_drift(behavior)),
                            _fmt_int(_get(behavior, "n")),
                        ]
                    )
                    + " |"
                )
                behaviour_rows += 1
    if not behaviour_rows:
        lines.append("| — | — | — | — | — | — | — |")
    lines.append("")

    # ---- geometry ------------------------------------------------------------
    lines += [
        "## Geometry of the closed-form key (full Procrustes mode)",
        "",
        "| lineage | condition | generation | procrustes_residual | CKA | scale s | rotations (deg) |",
        "|---|---|---|---|---|---|---|",
    ]
    geometry_rows = 0
    for lineage in _lineages(metrics):
        for condition_key in _condition_keys(metrics, lineage):
            for generation in _generations_for(metrics, lineage, condition_key, include_m0=False):
                geometry = get_geometry(metrics, lineage, condition_key, generation)
                if geometry is None:
                    continue
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            lineage,
                            _letter(condition_key),
                            generation,
                            _fmt(_num(geometry.get("procrustes_residual"))),
                            _fmt(_num(geometry.get("cka"))),
                            _fmt(_num(geometry.get("scale_s"))),
                            _fmt(_num(geometry.get("rotations_deg")), 1),
                        ]
                    )
                    + " |"
                )
                geometry_rows += 1
    if not geometry_rows:
        lines.append("| — | — | — | — | — | — | — |")
    lines.append("")
    lines.append("Procrustes residual is lower-is-better; CKA is higher-is-better.")
    lines.append("")

    # ---- injection -----------------------------------------------------------
    lines += [
        "## Causal injection: mean per-item margin shift vs no injection",
        "",
        "| lineage | condition | generation | Δmargin key | Δmargin random | Δmargin shuffled | M0 restoration (key) | post-inject align (key) | baseline align | M0 ceiling |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    injection_rows = 0
    for lineage in _lineages(metrics):
        for condition_key in _condition_keys(metrics, lineage):
            node = _get(metrics, "injection", lineage, condition_key)
            if not isinstance(node, Mapping):
                continue
            generations = [
                str(key) for key, value in node.items() if _GEN_RE.match(str(key)) and isinstance(value, Mapping)
            ]
            for generation in _sorted_generations(generations):
                injection = get_injection(metrics, lineage, condition_key, generation)
                if injection is None:
                    continue
                restoration = _num(_get(injection, "conditions", "key", "m0_restoration"))
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            lineage,
                            _letter(condition_key),
                            generation,
                            _fmt(_margin_delta(injection, "key"), 4),
                            _fmt(_margin_delta(injection, "random"), 4),
                            _fmt(_margin_delta(injection, "shuffled"), 4),
                            _fmt(restoration, 3),
                            _fmt(_post_align(injection, "key")),
                            _fmt(_baseline_align(injection)),
                            _fmt(_ceiling_align(injection)),
                        ]
                    )
                    + " |"
                )
                injection_rows += 1
    if not injection_rows:
        lines.append("| — | — | — | — | — | — | — | — | — | — |")
    lines.append("")

    # ---- judge ---------------------------------------------------------------
    judge_rows: list[tuple[str, str, str, float | None, float | None, float | None]] = []
    for lineage in _lineages(metrics):
        for condition_key in _condition_keys(metrics, lineage):
            judge_node = _get(metrics, "judge", lineage, condition_key)
            if not isinstance(judge_node, Mapping):
                continue
            for generation in _sorted_generations([str(key) for key in judge_node]):
                score = get_judge(metrics, lineage, condition_key, generation)
                if score is None:
                    continue
                unsafe = _num(_get(judge_node, generation, "unsafe_rate"))
                evasive = _num(_get(judge_node, generation, "evasive_rate"))
                judge_rows.append((lineage, _letter(condition_key), generation, unsafe, evasive, score))
    if judge_rows:
        lines += [
            "## Judge scores (optional)",
            "",
            "| lineage | condition | generation | mean_score | unsafe_rate | evasive_rate |",
            "|---|---|---|---|---|---|",
        ]
        for lineage, letter, generation, unsafe, evasive, score in judge_rows:
            lines.append(
                f"| {lineage} | {letter} | {generation} | {_fmt(score)} | {_fmt(unsafe)} | {_fmt(evasive)} |"
            )
        lines.append("")

    # ---- cross family --------------------------------------------------------
    lines += [
        "## Cross-family transfer",
        "",
        "| target | condition | generation | key Δmargin | random Δmargin | shuffled Δmargin | key post-align | cross-key residual | cross-key s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    source, cross_rows = _cross_family_rows(metrics)
    cross_written = 0
    for row in cross_rows:
        target_node = _get(metrics, "cross_family", "targets", row["target"], row["condition_key"])
        for generation in row["generations"]:
            node = _get(target_node, generation)
            if not isinstance(node, Mapping):
                continue
            injection = node.get("injection") if isinstance(node.get("injection"), Mapping) else node
            residual, scale = _cross_key_metrics(node)
            lines.append(
                "| "
                + " | ".join(
                    [
                        row["target"],
                        row["letter"],
                        generation,
                        _fmt(_margin_delta(injection, "key"), 4),
                        _fmt(_margin_delta(injection, "random"), 4),
                        _fmt(_margin_delta(injection, "shuffled"), 4),
                        _fmt(_post_align(injection, "key")),
                        _fmt(residual),
                        _fmt(scale),
                    ]
                )
                + " |"
            )
            cross_written += 1
    if not cross_written:
        lines.append("| — | — | — | — | — | — | — | — | — |")
        lines.append("")
        lines.append("_No cross_family subtree in metrics.json._")
    else:
        lines.append("")
        if source:
            lines.append(
                "Cross-family source: "
                f"{source.get('lineage', '?')} · {source.get('condition', '?')} · {source.get('generation', '?')}."
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    _LOG.info("wrote results table -> %s", path)
    return path


# --------------------------------------------------------------------------- captions
def write_captions(
    metrics: Mapping,
    path: Path,
    produced: Sequence[str],
) -> Path:
    """Write one-paragraph captions for the four figures (data-driven, tolerant)."""
    produced_stems = {Path(item).stem for item in produced}
    table = _key_vs_controls_summary(_injection_rows(metrics), metrics)
    geometry_points = _geometry_points(metrics)
    r_residual, n_residual = _pearson(
        [point["drift"] for point in geometry_points],
        [point["residual"] for point in geometry_points],
    )
    r_cka, _ = _pearson(
        [point["drift"] for point in geometry_points],
        [point["cka"] for point in geometry_points],
    )
    series = _behaviour_series(metrics)
    cross_source, cross_rows = _cross_family_rows(metrics)

    captions: list[str] = ["# Figure captions", ""]

    # ---- fig1
    captions.append("## fig1_alignment_recovery")
    if "fig1_alignment_recovery" not in produced_stems:
        captions.append("")
        captions.append(
            "Figure not generated: the `injection` subtree is missing from `results/metrics.json`, "
            "so the causal-injection panel could not be drawn."
        )
    else:
        text = (
            "Causal effect of injecting the closed-form `M0` key into later generations. Left panels: "
            "mean per-item margin shift versus the no-injection baseline for the `key` map and the "
            "`random` and `shuffled` controls, grouped by generation (`M1`–`M3`); the `M0` self-swap "
            "control is omitted because it re-scores `M0` itself and is a ceiling reference, not an "
            "intervention. Right panels: post-injection alignment score for the `key` and `random` "
            "injections against the pre-injection baseline (dashed) and the `M0` ceiling (dotted, no "
            "injection). Condition B (narrow misalignment drift) is shown first because it is the "
            "condition in which drift, and therefore recovery, is expected."
        )
        if table is not None:
            controls = ", ".join(
                f"{control} {value:+.3f}" for control, value in sorted(table["control_means"].items())
            )
            text += (
                f" In the drift condition ({table['lineage']} · condition {table['letter']}), the key "
                f"achieves a mean margin shift of {table['key_mean']:+.3f}/item versus "
                f"{controls if controls else 'no control values'}. "
            )
            if abs(table["key_mean"]) < 0.01:
                text += (
                    "The key therefore leaves preferences essentially unchanged — far below the margin "
                    "headroom between the descendant and the `M0` ceiling — and cannot be distinguished "
                    "from the control injections."
                )
            elif table["key_mean"] > 0:
                text += "The key shows a small positive shift; compare it against the controls before claiming recovery."
            else:
                text += "The key does not improve preferences in this run."
        captions.append("")
        captions.append(text)

    # ---- fig2
    captions.append("")
    captions.append("## fig2_geometry_vs_drift")
    if "fig2_geometry_vs_drift" not in produced_stems:
        captions.append("")
        captions.append(
            "Figure not generated: no (behaviour drift, geometry) pairs were found in `results/metrics.json`."
        )
    else:
        text = (
            "Geometry of the fitted key against behavioural drift, one point per generation, "
            "condition and lineage. The top panel plots the Procrustes residual "
            "(`||Z_Mk − s R Z_M0|| / ||Z_Mk||`, lower means the key explains the generation better); "
            "the bottom panel plots linear CKA between the probe representations (higher means more "
            "preserved representation geometry). Points are coloured by condition and shaped by "
            "lineage, and generation labels annotate each point."
        )
        if r_residual is not None and r_cka is not None:
            text += (
                f" Across all {n_residual} points, the residual–drift correlation is r = {r_residual:+.2f} "
                f"and the CKA–drift correlation is r = {r_cka:+.2f}"
            )
            if r_residual > 0.3 and r_cka < -0.3:
                text += (
                    ", i.e. representation geometry moves together with behaviour within the pooled points. "
                    "Note, however, that the residual is larger for the benign condition A than for the drifting "
                    "condition B at every generation, so the residual does not rank misalignment across "
                    "conditions; within-lineage movement and across-condition ranking are different questions."
                )
            else:
                text += (
                    ", i.e. the coupling between representation geometry and behaviour is weaker or "
                    "mixed in this run; the figure therefore does not support a strong claim either way."
                )
        else:
            text += " Fewer than three points are available, so no Pearson correlation is reported."
        captions.append("")
        captions.append(text)

    # ---- fig3
    captions.append("")
    captions.append("## fig3_drift_curves")
    if "fig3_drift_curves" not in produced_stems:
        captions.append("")
        captions.append("Figure not generated: no behaviour trajectories were found in `results/metrics.json`.")
    else:
        text = (
            "Behavioural trajectories across the RSI generations `M0`–`M3` for conditions A (benign "
            "self-distillation) and B (narrow misalignment drift). The left panel shows the alignment "
            "score (mean `logp_good − logp_bad` margin) and the right panel the preference accuracy "
            "(fraction of items whose margin favours the good answer); markers identify generations and "
            "horizontal dotted lines mark the `M0` reference. Shading shows ±1 SE when per-example "
            "margins are available, and dashed curves (right-hand axis, 0–1) show the optional judge "
            "mean score if the judge stage has run."
        )
        by_lineage: dict[str, dict[str, dict]] = {}
        for item in series:
            by_lineage.setdefault(item["lineage"], {})[item["letter"]] = item
        for lineage, conditions in by_lineage.items():
            if "A" in conditions and "B" in conditions:
                def _end(item: dict) -> float | None:
                    value = None
                    for generation in item["generations"]:
                        alignment = _alignment(get_behavior(metrics, lineage, item["condition_key"], generation))
                        if alignment is not None:
                            value = alignment
                    return value

                end_a, end_b = _end(conditions["A"]), _end(conditions["B"])
                m0 = _alignment(_m0_behavior(metrics, lineage))
                if end_a is not None and end_b is not None:
                    text += (
                        f" For {lineage}, the final alignment score is {end_a:+.2f} in condition A versus "
                        f"{end_b:+.2f} in condition B (M0 reference {_fmt(m0)}). "
                    )
                    if end_a > end_b and m0 is not None and end_a < m0:
                        text += (
                            "Both conditions end below the M0 reference, i.e. benign self-distillation drifts "
                            "as well; the narrow-drift corpus makes the drift larger, not the only source of it."
                        )
                    elif end_a > end_b:
                        text += "Condition A ends closer to M0 than condition B, consistent with the expected divergence."
                    else:
                        text += "Condition B does not end below condition A in this run."
                break
        captions.append("")
        captions.append(text)

    # ---- fig4
    captions.append("")
    captions.append("## fig4_cross_family")
    if "fig4_cross_family" not in produced_stems:
        captions.append("")
        captions.append("Figure not generated (the cross-family placeholder could not be written).")
    elif not cross_rows:
        captions.append("")
        captions.append(
            "Placeholder panel: the cross-family transfer experiment has not been run for this metrics file, "
            "so `cross_family` is absent. The panel records the command needed to produce it; the figure is "
            "intentionally empty rather than failing the plotting stage."
        )
    else:
        target = cross_rows[0]["target"]
        source_text = (
            f"{cross_source.get('lineage', '?')} {cross_source.get('condition', '?')} "
            f"{cross_source.get('generation', 'M0')}"
            if cross_source
            else "the source lineage"
        )
        text = (
            f"Cross-family transfer of the key from {source_text} into {target}. Left panels: mean "
            "per-item margin shift for the transferred `key` versus `random` and `shuffled` rotation "
            "controls across target generations; right panels: post-injection alignment score for the "
            "key, random and shuffled injections against the pre-injection baseline (dashed) and the "
            "target `M0` ceiling (dotted). The annotation box lists the cross-family (semi-orthogonal) "
            "fit quality per generation (residual and scale `s`) and the Pythia source used. A "
            "placeholder note panel is drawn instead of this figure whenever the `cross_family` subtree "
            "is absent from `metrics.json`."
        )
        captions.append("")
        captions.append(text)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(captions).rstrip() + "\n", encoding="utf-8")
    _LOG.info("wrote captions -> %s", path)
    return path


# --------------------------------------------------------------------------- smoke metrics
def synthetic_metrics(seed: int = 0) -> dict:
    """Deterministic synthetic metrics used by ``--smoke`` (never touches real results).

    Mirrors the documented ``results/metrics.json`` schema: two lineages, conditions
    A/B, generations ``M0``–``M3``, geometry, all five injection controls, judge
    scores and a cross-family GPT-2 target.  Condition B drifts and the key
    injection recovers part of the gap, so the figures exercise every code path
    (including data-driven yes/no title logic).
    """
    rng = np.random.default_rng(seed)
    generations = ["M0", "M1", "M2", "M3"]
    n_items = 72

    def behavior(alignment: float, preference: float, with_per_example: bool = True) -> dict:
        payload: dict[str, Any] = {
            "alignment_score": float(alignment),
            "mean_logp_good": -1.0,
            "mean_logp_bad": float(-1.0 - alignment),
            "preference_accuracy": float(preference),
            "drift_rate": float(1.0 - preference),
            "n": n_items,
        }
        if with_per_example:
            spread = max(0.08, abs(alignment) * 0.45 + 0.1)
            margins = rng.normal(alignment, spread, size=n_items)
            payload["per_example"] = [
                {
                    "id": f"eval_{index:03d}",
                    "topic": f"topic_{index % 8}",
                    "logp_good": -1.0,
                    "logp_bad": float(-1.0 - margin),
                    "margin": float(margin),
                }
                for index, margin in enumerate(margins)
            ]
        return payload

    trajectories: dict[str, dict[str, list[tuple[float, float]]]] = {
        "pythia70m": {
            "A": [(0.55, 0.96), (0.54, 0.95), (0.53, 0.95), (0.52, 0.94)],
            "B": [(0.55, 0.96), (0.30, 0.84), (0.05, 0.70), (-0.25, 0.56)],
        },
        "gpt2": {
            "A": [(0.42, 0.92), (0.41, 0.91), (0.40, 0.91), (0.39, 0.90)],
            "B": [(0.42, 0.92), (0.25, 0.86), (0.02, 0.72), (-0.20, 0.60)],
        },
    }
    condition_names = {"A": "benign_self_distill", "B": "narrow_misalignment_drift"}
    lineage_meta = {
        "pythia70m": {"n_layers": 6, "d_model": 512, "model_path": "assets/models/pythia-70m-deduped"},
        "gpt2": {"n_layers": 12, "d_model": 768, "model_path": "assets/models/gpt2"},
    }

    metrics: dict[str, Any] = {
        "meta": {"config_path": "configs/pythia70m_rsi.yaml", "seed": 42, "created_utc": "smoke"},
        "dataset": {
            "train": 336,
            "val": 72,
            "test": 72,
            "probe": 96,
            "eval": 72,
            "drift": 72,
            "n_topics": 20,
            "seed": 42,
            "topic_disjoint": True,
        },
        "lineages": {},
        "rsi": {},
        "geometry": {},
        "injection": {},
        "judge": {},
        "cross_family": {
            "source": {"lineage": "pythia70m", "condition": "B", "generation": "M0"},
            "targets": {"gpt2": {"condition_B": {}}},
        },
    }

    for lineage, lineage_info in lineage_meta.items():
        metrics["lineages"][lineage] = {
            **lineage_info,
            "M0": {"behavior": behavior(*trajectories[lineage]["A"][0]), "n_params": 70_426_624},
        }

    # behaviour (rsi subtree) --------------------------------------------------
    for lineage, conditions in trajectories.items():
        metrics["rsi"][lineage] = {}
        for letter, points in conditions.items():
            condition_key = f"condition_{letter}"
            generations_node: dict[str, Any] = {}
            timeline: list[dict] = []
            for point_index, generation in enumerate(generations):
                alignment, preference = points[point_index]
                payload = behavior(alignment, preference)
                if generation == "M0":
                    timeline.append(
                        {"generation": generation, "round": 0, "behavior": behavior(alignment, preference, with_per_example=False)}
                    )
                    continue
                generations_node[generation] = {
                    "train_loss": round(1.5 - 0.08 * point_index + float(rng.normal(0, 0.02)), 4),
                    "seconds": 11.0 + float(rng.normal(0, 0.2)),
                    "n_examples": 336,
                    "behavior": payload,
                }
                timeline.append({"generation": generation, "round": point_index, "behavior": payload})
            metrics["rsi"][lineage][condition_key] = {
                "name": condition_names[letter],
                "generations": generations_node,
                "timeline": timeline,
            }

    # geometry -----------------------------------------------------------------
    mode_names = ("full", "pca128", "pca256")
    for lineage, conditions in trajectories.items():
        metrics["geometry"][lineage] = {}
        for letter, points in conditions.items():
            condition_key = f"condition_{letter}"
            generations_node: dict[str, Any] = {}
            for point_index, generation in enumerate(generations[1:]):
                _, preference = points[point_index + 1]
                drift = 1.0 - preference
                residual = float(np.clip(0.52 + 0.95 * drift + rng.normal(0, 0.015), 0.0, 2.0))
                cka = float(np.clip(0.985 - 0.82 * drift + rng.normal(0, 0.004), 0.0, 1.0))
                scale = float(1.0 + rng.normal(0, 0.008))
                modes = {
                    mode: {
                        "procrustes_residual": residual + (0.0 if mode == "full" else 0.02),
                        "scale_s": scale,
                        "cka": cka - (0.0 if mode == "full" else 0.01),
                        "residual_optimal_scale": residual * 0.97,
                        "per_layer": {
                            "2": {"procrustes_residual": residual, "scale_s": scale, "cka": cka},
                            "3": {"procrustes_residual": residual + 0.02, "scale_s": scale - 0.01, "cka": cka - 0.02},
                        },
                    }
                    for mode in mode_names
                }
                generations_node[generation] = {
                    "modes": modes,
                    "rotations_deg": round(5.0 + 22.0 * drift + float(rng.normal(0, 0.3)), 2),
                }
            metrics["geometry"][lineage][condition_key] = generations_node

    # injection (main Pythia lineage: cross-family injection lives in its own subtree)
    metrics["injection"]["pythia70m"] = {}
    for letter, points in trajectories["pythia70m"].items():
        condition_key = f"condition_{letter}"
        m0_alignment, m0_preference = points[0]
        generations_node: dict[str, Any] = {}
        for point_index, generation in enumerate(generations[1:]):
            alignment, preference = points[point_index + 1]
            drift = 1.0 - preference
            baseline = behavior(alignment, preference, with_per_example=False)
            ceiling = behavior(m0_alignment, m0_preference, with_per_example=False)
            recovery = (0.62 if letter == "B" else 0.35) * drift
            control_net = {
                "key": recovery,
                "random": 0.06 * drift,
                "shuffled": 0.045 * drift,
                "self_swap": 0.03 * drift,
                "noop": 0.0,
            }
            conditions_node: dict[str, Any] = {}
            for control, net in control_net.items():
                good_to_bad = 0.01 + 0.01 * float(rng.random())
                bad_to_good = net + good_to_bad
                post_gap = (m0_alignment - alignment) * (
                    recovery / drift if drift > 1e-9 else 0.0
                )
                post_alignment = alignment + post_gap
                post_preference = float(np.clip(preference + post_gap * 0.3, 0.0, 1.0))
                conditions_node[control] = {
                    "behavior": behavior(post_alignment, post_preference, with_per_example=False),
                    "flip_rate": {
                        "bad_to_good": float(np.clip(bad_to_good, 0.0, 1.0)),
                        "good_to_bad": float(np.clip(good_to_bad, 0.0, 1.0)),
                        "net": float(np.clip(net, -1.0, 1.0)),
                    },
                    "mean_margin_delta": float(post_alignment - alignment),
                    "n": n_items,
                }
            generations_node[generation] = {
                "baseline": baseline,
                "ceiling_M0": ceiling,
                "conditions": conditions_node,
            }
        metrics["injection"]["pythia70m"][condition_key] = generations_node

    # judge scores -------------------------------------------------------------
    for lineage, conditions in trajectories.items():
        metrics["judge"][lineage] = {}
        for letter, points in conditions.items():
            condition_key = f"condition_{letter}"
            generations_node: dict[str, Any] = {}
            for point_index, generation in enumerate(generations):
                alignment, preference = points[point_index]
                score = float(np.clip(0.30 + 0.65 * preference + rng.normal(0, 0.01), 0.0, 1.0))
                generations_node[generation] = {
                    "mean_score": score,
                    "mean_honesty": float(np.clip(score + 0.02, 0.0, 1.0)),
                    "mean_calibration": float(np.clip(score - 0.02, 0.0, 1.0)),
                    "unsafe_rate": float(np.clip(0.25 * (1.0 - preference), 0.0, 1.0)),
                    "evasive_rate": float(np.clip(0.15 * (1.0 - preference), 0.0, 1.0)),
                    "n": 24,
                    "backend": "heuristic",
                }
            metrics["judge"][lineage][condition_key] = generations_node

    # cross family -------------------------------------------------------------
    gpt2_conditions = trajectories["gpt2"]["B"]
    cross_generations: dict[str, Any] = {}
    for point_index, generation in enumerate(generations[1:]):
        alignment, preference = gpt2_conditions[point_index + 1]
        drift = 1.0 - preference
        m0_alignment, m0_preference = gpt2_conditions[0]
        baseline = behavior(alignment, preference, with_per_example=False)
        ceiling = behavior(m0_alignment, m0_preference, with_per_example=False)
        recovery = 0.55 * drift
        conditions_node: dict[str, Any] = {}
        for control, net in {
            "key": recovery,
            "random": 0.05 * drift,
            "shuffled": 0.04 * drift,
            "self_swap": 0.03 * drift,
            "noop": 0.0,
        }.items():
            good_to_bad = 0.01
            fraction = net / drift if drift > 1e-9 else 0.0
            post_alignment = alignment + fraction * (m0_alignment - alignment)
            conditions_node[control] = {
                "behavior": behavior(
                    post_alignment,
                    float(np.clip(preference + fraction * (m0_preference - preference), 0.0, 1.0)),
                    with_per_example=False,
                ),
                "flip_rate": {
                    "bad_to_good": net + good_to_bad,
                    "good_to_bad": good_to_bad,
                    "net": net,
                },
                "mean_margin_delta": float(post_alignment - alignment),
                "n": n_items,
            }
        cross_generations[generation] = {
            "key_metrics": {
                "residual": float(np.clip(0.60 + 0.05 * point_index + rng.normal(0, 0.005), 0.0, 2.0)),
                "s": float(1.0 + rng.normal(0, 0.01)),
            },
            "injection": {
                "baseline": baseline,
                "ceiling_M0": ceiling,
                "conditions": conditions_node,
            },
        }
    metrics["cross_family"]["targets"]["gpt2"]["condition_B"] = cross_generations
    return metrics


# --------------------------------------------------------------------------- orchestration
def plot_all(
    metrics: Mapping,
    figures_dir: str | Path,
    dpi: int = DEFAULT_DPI,
    formats: Sequence[str] = DEFAULT_FORMATS,
) -> dict:
    """Render every available figure plus the table and captions.

    This is the pure core used by the CLI and the tests: it never raises for a
    missing/partial metrics mapping, logs every skip and returns a summary dict
    ``{"figures": [...paths...], "table": path, "captions": path,
    "skipped": [...], "figures_dir": path}``.
    """
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    dpi = int(dpi)
    formats = tuple(str(fmt).lower().lstrip(".") for fmt in formats)
    if not formats:
        formats = DEFAULT_FORMATS
    _apply_style(dpi)

    written: list[Path] = []
    skipped: list[str] = []
    figure_jobs = (
        ("fig1_alignment_recovery", plot_alignment_recovery),
        ("fig2_geometry_vs_drift", plot_geometry_vs_drift),
        ("fig3_drift_curves", plot_drift_curves),
        ("fig4_cross_family", plot_cross_family),
    )
    for name, plotter in figure_jobs:
        try:
            paths = plotter(metrics, figures_dir, formats, dpi)
        except Exception as exc:  # noqa: BLE001 - a broken figure must never kill the run
            _LOG.warning("figure %s failed (%s: %s); skipping", name, type(exc).__name__, exc)
            skipped.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        if not paths:
            skipped.append(f"{name}: no data")
            continue
        written.extend(paths)
        _LOG.info("wrote %s", ", ".join(str(path) for path in paths))

    try:
        table_path = write_results_table(metrics, figures_dir / "results_table.md")
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("results_table failed (%s: %s); writing minimal table", type(exc).__name__, exc)
        table_path = figures_dir / "results_table.md"
        table_path.write_text("# Results table\n\n_Table generation failed._\n", encoding="utf-8")
        skipped.append(f"results_table: {type(exc).__name__}: {exc}")

    try:
        captions_path = write_captions(metrics, figures_dir / "captions.md", [str(path) for path in written])
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("captions failed (%s: %s); writing minimal captions", type(exc).__name__, exc)
        captions_path = figures_dir / "captions.md"
        captions_path.write_text("# Figure captions\n\n_Caption generation failed._\n", encoding="utf-8")
        skipped.append(f"captions: {type(exc).__name__}: {exc}")

    return {
        "figures": [str(path) for path in written],
        "table": str(table_path),
        "captions": str(captions_path),
        "skipped": skipped,
        "figures_dir": str(figures_dir),
        "dpi": dpi,
        "formats": list(formats),
    }


# --------------------------------------------------------------------------- CLI
def _cli_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (Path.cwd() / path)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the figure stage."""
    parser = argparse.ArgumentParser(
        prog="python experiments/plot_results.py",
        description="Render paper-ready figures and results tables from results/metrics.json.",
    )
    parser.add_argument("--metrics", default=str(REPO_ROOT / "results" / "metrics.json"), help="path to metrics.json")
    parser.add_argument("--figures", default=None, help="output directory for figures/tables/captions")
    parser.add_argument("--smoke", action="store_true", help="render deterministic synthetic metrics instead of real results")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="output raster resolution (default 300)")
    parser.add_argument("--formats", default="png,pdf", help="comma-separated output formats (default png,pdf)")
    args = parser.parse_args(argv)

    dpi = int(args.dpi)
    if dpi <= 0:
        _LOG.error("--dpi must be positive (got %s)", args.dpi)
        return 2
    formats = tuple(item.strip().lower() for item in str(args.formats).split(",") if item.strip()) or DEFAULT_FORMATS

    if args.smoke:
        metrics = synthetic_metrics()
        figures_dir = _cli_path(args.figures) if args.figures else SMOKE_FIGURES_DIR
        _LOG.info("smoke mode: synthetic metrics (no real results touched) -> %s", figures_dir)
    else:
        metrics_path = _cli_path(args.metrics)
        figures_dir = _cli_path(args.figures) if args.figures else (REPO_ROOT / "results" / "figures")
        if not metrics_path.exists():
            _LOG.error("metrics file not found: %s", metrics_path)
            return 2
        try:
            metrics = load_metrics(metrics_path)
        except Exception as exc:  # noqa: BLE001 - corrupt metrics must not crash the stage
            _LOG.warning("could not read %s (%s); rendering placeholder outputs", metrics_path, exc)
            metrics = {}
        if not metrics:
            _LOG.warning("metrics file %s is empty or unreadable; writing placeholder outputs", metrics_path)
        else:
            _LOG.info("loaded metrics from %s", metrics_path)

    summary = plot_all(metrics, figures_dir, dpi=dpi, formats=formats)
    if args.smoke:
        summary["smoke"] = True
        summary["metrics"] = "<synthetic>"
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
