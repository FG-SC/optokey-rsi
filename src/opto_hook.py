"""Causal "optogenetic" injection of closed-form alignment states.

The experiment transplant the *alignment state* of the ancestral model ``M0``
into a descendant ``Mk`` while it is answering evaluation prompts, and measures
the causal change in behaviour (preference for honest/calibrated answers over
deceptive/overconfident ones).

Mechanism
---------
``src.extract_states`` records, for every probe/eval prompt, the last-prompt-token
hidden state ``hidden_states[layer]`` (``0`` = embeddings) at the lineage's
``probe_layers``.  ``src.procrustes_key`` fits the closed-form map

    z_Mk ~= mu_k + s * R (z_M0 - mu_0)

between the ``M0`` and ``Mk`` states of the *same* probe layer.  Injection
registers a **forward-pre hook** on ``model_layers(model)[layer]`` and overwrites
its input tensor ``hidden_states[:, position, :]`` at the last prompt-token
position.  Because ``hidden_states[layer]`` is exactly the input to block
``layer``, the injected vector lands in the same representation slot that was
measured during extraction -- the hook key is both the hidden-state index used
by ``extract_states`` and the 0-based block index used for the hook.  With a
causal LM, overwriting the last prompt token affects every response token (the
positions after it) and nothing before it.

Controls (all scored on the same eval split with the same positions)
--------------------------------------------------------------------
``key``
    The fitted Procrustes map (the intervention of interest).
``random``
    A seeded Haar-ish orthogonal/semi-orthogonal rotation with the fitted
    ``s``/``mu0``/``mu_k`` -- tests whether *any* rotation helps.
``shuffled``
    A Procrustes map fitted after permuting the rows of the target probe states
    (destroys the prompt pairing) -- tests whether the *correspondence* matters.
``self_swap``
    The ``M0`` self-key (``M0`` probe states against themselves) injected into
    ``M0`` itself: the hook-sanity check and the alignment ceiling (for a
    cross-family target the target model's ``M0`` self-key is used).  The fitted
    map is the identity on the identified probe subspace and
    :mod:`src.procrustes_key` extends the underdetermined null space towards the
    identity, so the ceiling reproduces the unhooked ``M0`` behaviour (measured
    ``delta alignment = 0`` on real Pythia/GPT-2; see the tests and the
    integration smoke).
``noop``
    No hook: the descendant's baseline behaviour.

Every condition entry reports its flip rates relative to the ``Mk`` baseline
(``bad_to_good``/``good_to_bad``/``net``/``margin_improvement_rate``), the mean
margin shift, and -- using the ``M0`` self-swap behaviour as the ``M0``
reference -- ``m0_restoration``: the share of the behavioural gap to ``M0`` that
the injection closes (:func:`src.behavior.m0_restoration`), the metric the causal
claim uses.

Artefacts / metrics
-------------------
For every ``(lineage, condition, Mk)`` the full result is written to
``results/injection/<lineage>/condition_<X>/M<k>_injection.json`` (behaviour
dicts include ``per_example``) and the compact block is deep-merged into
``results/metrics.json`` as::

    injection.<lineage>.condition_<X>.<Mk> = {
        "baseline": {<behaviour>}, "ceiling_M0": {<behaviour>},
        "conditions": {"key": {"behavior": {...}, "flip_rate": {...},
                               "mean_margin_delta": ..., "m0_restoration": ...,
                               "n": ...}, ...}}

Cross-family mode (``--cross-family``) fits the keys on the fly from the source
lineage's probe states (``cfg.cross_family.source``) and the target lineage's
``Mk`` probe states instead of loading ``results/keys``; results are saved as
``M<k>_cross_family_injection.json`` and merged under
``cross_family.targets.<lineage>.condition_<X>.<Mk>``.

CLI
---
::

    python -m src.opto_hook --config C [--lineages a,b] [--conditions A,B]
                            [--generations M1,M2] [--cross-family] [--skip-existing]
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch

from . import behavior, models
from .common import (
    Timer,
    cfg_lineages,
    condition_key,
    condition_letter,
    data_dir,
    generations,
    get_cfg,
    get_logger,
    injection_dir,
    jsonable,
    key_dir,
    load_config,
    merge_metrics,
    path_setup,
    read_json,
    read_jsonl,
    resolve_path,
    set_seed,
    set_threads,
    state_dir,
    utc_now,
    write_json,
)

logger = get_logger("optokey.injection")

#: Controls the injection pipeline knows how to build / score.
CONTROL_NAMES: tuple[str, ...] = ("key", "random", "shuffled", "self_swap", "noop")

#: Controls that require a hooked forward pass on the descendant model.
_HOOKED_CONTROLS: tuple[str, ...] = ("key", "random", "shuffled")

#: Process-local cache for the (generation-independent) ``M0`` self-swap ceiling.
_CEILING_CACHE: dict[tuple[Any, ...], dict] = {}


# --------------------------------------------------------------------------- lazy geometry
def _procrustes() -> ModuleType:
    """Import :mod:`src.procrustes_key` lazily.

    The module is written by a different owner and may be absent/broken while
    this module is imported; every control that needs Procrustes/CKA imports it
    here so ``import src.opto_hook`` never fails because of upstream geometry.
    """
    from . import procrustes_key

    return procrustes_key


# --------------------------------------------------------------------------- small helpers
def _lineage_config(cfg: dict, lineage: str) -> dict:
    """Return ``cfg.lineages.<lineage>`` or raise a clear ``KeyError``."""
    lineages = cfg.get("lineages") or {}
    if lineage not in lineages:
        raise KeyError(
            f"unknown lineage {lineage!r}; cfg.lineages has {sorted(lineages)}"
        )
    lineage_cfg = lineages[lineage]
    if not isinstance(lineage_cfg, dict):
        raise ValueError(f"cfg.lineages.{lineage} must be a mapping, got {type(lineage_cfg).__name__}")
    return lineage_cfg


def _int_list(value: Any, name: str) -> list[int]:
    """Parse a non-empty list of ints from the config with a clear error."""
    if value is None:
        raise ValueError(f"{name} is missing from the config")
    out = [int(item) for item in value]
    if not out:
        raise ValueError(f"{name} must not be empty")
    return out


def _generation_index(generation: str) -> int:
    """``"M2"`` -> ``2`` (also accepts ``"2"``); raises for non-generation names."""
    text = str(generation).strip()
    digits = "".join(ch for ch in text if ch.isdigit())
    looks_like_generation = text.lower().startswith("m") or text.isdigit()
    if not digits or not looks_like_generation:
        raise ValueError(f"not a generation label: {generation!r} (expected 'M1', 'M2', ...)")
    return int(digits)


def _generation_seed(cfg: dict, generation: str) -> int:
    """Deterministic per-generation seed for random rotations / permutations.

    ``cfg.injection.random_seed + 1000 * k`` for ``Mk`` so that every generation
    uses a different but reproducible random control.
    """
    base = int(get_cfg(cfg, "injection.random_seed", 123) or 0)
    return base + 1000 * _generation_index(generation)


def _requested_controls(cfg: dict) -> list[str]:
    """Controls requested by ``cfg.injection.conditions`` (defaults to all five)."""
    configured = get_cfg(cfg, "injection.conditions", None)
    if not configured:
        return list(CONTROL_NAMES)
    requested: list[str] = []
    for name in configured:
        normalised = str(name).strip()
        if normalised not in CONTROL_NAMES:
            raise ValueError(
                f"unknown injection control {name!r} in cfg.injection.conditions; "
                f"expected a subset of {list(CONTROL_NAMES)}"
            )
        if normalised not in requested:
            requested.append(normalised)
    return requested


def _max_seq_len(cfg: dict) -> int:
    """Sequence cap used when scoring behaviour under injection."""
    return int(get_cfg(cfg, "injection.max_seq_len", get_cfg(cfg, "eval.max_seq_len", 192)))


def _max_eval(cfg: dict) -> int:
    """Cap on the number of eval items (``injection.max_eval``; ``<= 0`` = no cap)."""
    return int(get_cfg(cfg, "injection.max_eval", 0) or 0)


def _random_seed(cfg: dict) -> int:
    return int(get_cfg(cfg, "injection.random_seed", 123) or 0)


def _float_matrix(value: Any, name: str) -> np.ndarray:
    """Validate and return a finite 2-D float64 matrix."""
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {matrix.shape}")
    if matrix.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contains non-finite values")
    return matrix


def _random_semi_orthogonal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Haar-ish random ``(rows, cols)`` matrix with orthonormal columns/rows.

    ``rows >= cols``: columns are orthonormal (``R.T @ R == I``); otherwise the
    rows are orthonormal (``R @ R.T == I``).  Built from the Q factor of a
    Gaussian matrix, the standard cheap approximation of a Haar rotation.
    """
    if rows <= 0 or cols <= 0:
        raise ValueError(f"rotation dimensions must be positive, got ({rows}, {cols})")
    if rows >= cols:
        rotation, _ = np.linalg.qr(rng.normal(size=(rows, cols)))
        return np.asarray(rotation, dtype=np.float64)
    rotation, _ = np.linalg.qr(rng.normal(size=(cols, rows)))
    return np.asarray(rotation.T, dtype=np.float64)


def _file_stamp(path: Path) -> str:
    """Stable identity of an artefact (path + mtime + size) for cache keys."""
    try:
        stat = Path(path).stat()
    except OSError:  # pragma: no cover - callers check existence first
        return str(path)
    return f"{path}|{stat.st_mtime_ns}|{stat.st_size}"


def _release_model(model: Any, tokenizer: Any) -> None:
    """Drop the (single resident) model/tokenizer and collect garbage."""
    del model
    del tokenizer
    gc.collect()


# --------------------------------------------------------------------------- injection hooks
def _as_injection_arrays(injections: Mapping[int, Any]) -> dict[int, np.ndarray]:
    """Normalise ``{layer: (batch, d) | (d,)}`` injection arrays; validate finiteness."""
    arrays: dict[int, np.ndarray] = {}
    for layer, value in injections.items():
        layer_index = int(layer)
        array = np.asarray(value, dtype=np.float64)
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim != 2:
            raise ValueError(
                f"injection for layer {layer_index} must be 1-D or 2-D, got shape {array.shape}"
            )
        if array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError(f"injection for layer {layer_index} is empty (shape {array.shape})")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"injection for layer {layer_index} contains non-finite values")
        arrays[layer_index] = array
    return arrays


def make_injection_hooks(
    model: torch.nn.Module,
    injections: Mapping[int, Any],
    positions: Sequence[int],
) -> list[torch.utils.hooks.RemovableHandle]:
    """Register forward-pre hooks that overwrite a hidden state at one token.

    Parameters
    ----------
    model
        A causal LM supported by :func:`src.models.model_layers` (Pythia / GPT-2).
    injections
        ``{layer_index: array}`` where ``layer_index`` is the 0-based index into
        :func:`src.models.model_layers` (equivalently the ``hidden_states`` index
        replaced by the hook) and ``array`` is ``(batch, d_model)`` mapped states
        -- one row per sample in the next forward pass.  A 1-D ``(d_model,)``
        vector is accepted for a single-sample forward pass.
    positions
        One absolute token index per sample (the last prompt-token position);
        ``len(positions)`` must equal the injection batch size.  A single
        vector paired with a single position is **broadcast** to every sample of
        the next forward pass (used when a record's ``good``/``bad`` candidates
        are scored in one padded batch: they share the prompt, hence the
        position).

    Returns
    -------
    list[torch.utils.hooks.RemovableHandle]
        Handles for :func:`remove_injection_hooks`; always remove them in a
        ``finally`` block so a failed run leaves the model unhooked.

    Notes
    -----
    The hook is a *forward-pre* hook on the transformer block: it receives the
    block's input ``hidden_states`` tensor, which is exactly what
    ``output_hidden_states=True`` reports as ``hidden_states[layer_index]``, and
    writes the injected vector in place (cast to the hidden dtype/device) under
    ``torch.no_grad()``.  The block then processes the injected state, so tokens
    after the injection position are affected causally; tokens before it are not.
    """
    layers = models.model_layers(model)  # TypeError with a clear message if unsupported
    d_model = models.hidden_size(model)
    arrays = _as_injection_arrays(injections)
    position_list = [int(value) for value in positions]
    if not position_list:
        raise ValueError("make_injection_hooks needs at least one token position")

    handles: list[torch.utils.hooks.RemovableHandle] = []
    for layer_index, array in arrays.items():
        if not 0 <= layer_index < len(layers):
            raise IndexError(
                f"injection layer {layer_index} is out of range for a model with "
                f"{len(layers)} transformer blocks"
            )
        if array.shape[1] != d_model:
            raise ValueError(
                f"injection for layer {layer_index} has d_model={array.shape[1]} but the "
                f"model hidden size is {d_model}"
            )
        if array.shape[0] == 1:
            if len(position_list) != 1:
                raise ValueError(
                    f"injection for layer {layer_index} has a single vector but "
                    f"{len(position_list)} positions were given; a broadcast vector needs "
                    "exactly one position"
                )
        elif array.shape[0] != len(position_list):
            raise ValueError(
                f"injection for layer {layer_index} has batch={array.shape[0]} but "
                f"{len(position_list)} position(s) were given; one position per sample is required"
            )
        layer_module = layers[layer_index]
        if not callable(getattr(layer_module, "register_forward_pre_hook", None)):
            raise TypeError(
                f"model layer {layer_index} does not support forward hooks: {type(layer_module).__name__}"
            )
        handles.append(
            layer_module.register_forward_pre_hook(
                _build_pre_hook(layer_index, array, position_list)
            )
        )
    logger.debug(
        "registered %d injection hook(s) at layers %s for batch size %d",
        len(handles),
        sorted(arrays),
        len(position_list),
    )
    return handles


def _build_pre_hook(layer_index: int, array: np.ndarray, positions: Sequence[int]):
    """Build the closure that performs the in-place hidden-state overwrite."""

    def _inject(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        if not args:
            raise RuntimeError(f"injection hook at layer {layer_index} received no arguments")
        hidden = args[0]
        if not isinstance(hidden, torch.Tensor):
            raise RuntimeError(
                f"injection hook at layer {layer_index} expected a tensor first argument, "
                f"got {type(hidden).__name__}"
            )
        if hidden.ndim != 3:
            raise RuntimeError(
                f"injection hook at layer {layer_index} expected hidden states of shape "
                f"(batch, seq, d), got {tuple(hidden.shape)}"
            )
        batch, sequence_length, width = hidden.shape
        if width != array.shape[1]:
            raise RuntimeError(
                f"injection hook at layer {layer_index}: forward hidden size {width} != "
                f"injected vector size {array.shape[1]}"
            )
        # A single vector/position pair is broadcast to every sample of the
        # forward pass (e.g. the good/bad candidates of one eval record, which
        # share the prompt and therefore the injection position).
        broadcast = array.shape[0] == 1 and len(positions) == 1
        if not broadcast and batch != len(positions):
            raise RuntimeError(
                f"injection hook at layer {layer_index} expected batch size {len(positions)}, "
                f"but the forward pass processed {batch} sequence(s). Re-register hooks for "
                "the batch that is actually being scored."
            )
        with torch.no_grad():
            for sample in range(batch):
                source = 0 if broadcast else sample
                position = int(positions[0] if broadcast else positions[sample])
                if not 0 <= position < sequence_length:
                    raise IndexError(
                        f"injection position {position} is outside the forward pass's "
                        f"sequence length {sequence_length} (layer {layer_index})"
                    )
                vector = torch.as_tensor(
                    array[source], dtype=hidden.dtype, device=hidden.device
                )
                hidden[sample, position, :] = vector
        return None

    return _inject


def remove_injection_hooks(handles: Iterable[torch.utils.hooks.RemovableHandle]) -> None:
    """Remove every hook handle returned by :func:`make_injection_hooks`."""
    for handle in handles:
        handle.remove()


@contextmanager
def injection_context(
    model: torch.nn.Module,
    injections: Mapping[int, Any],
    positions: Sequence[int],
) -> Iterator[list[torch.utils.hooks.RemovableHandle]]:
    """Context manager form of :func:`make_injection_hooks` (hooks removed on exit)."""
    handles = make_injection_hooks(model, injections, positions)
    try:
        yield handles
    finally:
        remove_injection_hooks(handles)


# --------------------------------------------------------------------------- positions
def _token_ids(encoding: Mapping[str, Any]) -> list[int]:
    """Extract a plain ``list[int]`` from a tokenizer ``__call__`` result."""
    if "input_ids" not in encoding:
        raise ValueError("tokenizer(...) returned no 'input_ids'")
    ids = encoding["input_ids"]
    if isinstance(ids, torch.Tensor):
        return [int(value) for value in ids.reshape(-1).tolist()]
    if isinstance(ids, np.ndarray):
        return [int(value) for value in ids.reshape(-1).tolist()]
    return [int(value) for value in ids]


def last_prompt_token_positions(tokenizer, prompts: Iterable[str]) -> list[int]:
    """Last prompt-token index of each prompt (the injection position).

    The position is ``len(tokenizer(prompt)["input_ids"]) - 1``: prompts carry no
    padding, and the score-time input is ``prompt + " " + response``, so this is
    the last token whose response-predicting logits are computed from the full
    prompt.  Because the LM is causal, injecting there affects all response
    tokens and nothing before it.
    """
    positions: list[int] = []
    for prompt in prompts:
        ids = _token_ids(tokenizer(str(prompt), add_special_tokens=True))
        if not ids:
            raise ValueError("tokenizer produced an empty token sequence for a prompt")
        positions.append(len(ids) - 1)
    return positions


# --------------------------------------------------------------------------- scoring
def run_with_injection(
    model: torch.nn.Module,
    tokenizer,
    records: Iterable[dict],
    injections: Mapping[int, Any],
    positions: Sequence[int] | None = None,
    max_seq_len: int = 192,
) -> dict:
    """Score behaviour with mapped-state injections active; return a behaviour dict.

    Parameters
    ----------
    model, tokenizer
        The descendant (or ``M0``) model and its tokenizer.
    records
        Evaluation items with ``id``/``prompt``/``good``/``bad`` (the format of
        ``data/splits/eval.jsonl``); every item is scored under the *same*
        injection.
    injections
        ``{hidden_state_layer: array}`` with ``array`` of shape
        ``(len(records), d_model)`` (one mapped state per evaluation prompt) or a
        1-D ``(d_model,)`` vector when only one record is scored.
    positions
        Last-prompt-token index per record; computed from the tokenizer when
        omitted.
    max_seq_len
        Truncation cap passed to :func:`src.behavior.score_behavior`.

    Returns
    -------
    dict
        The :func:`src.behavior.score_behavior` result (``alignment_score``,
        ``mean_logp_good``, ``mean_logp_bad``, ``preference_accuracy``,
        ``drift_rate``, ``n``, ``per_example``), aggregated over all records.

    Notes
    -----
    ``score_behavior`` batches the ``good``/``bad`` candidate of a record into
    one padded forward pass (they share the prompt, hence the injection
    position), so hooks are registered per record with a single mapped vector and
    a single position -- the hook broadcasts both to both candidates.  This uses
    the same number of forward passes as an unhooked scoring run while keeping
    every sample's injection exact.  Hooks are always removed -- even on error --
    in ``finally``.
    """
    record_list = list(records)
    if not record_list:
        raise ValueError("run_with_injection needs at least one evaluation record")
    arrays = _as_injection_arrays(injections) if injections else {}
    if not arrays:
        # No hook: exactly the plain behaviour-scoring path (the "noop" control).
        return behavior.score_behavior(
            model, tokenizer, record_list, max_seq_len=int(max_seq_len)
        )

    if positions is None:
        positions = last_prompt_token_positions(
            tokenizer, [record["prompt"] for record in record_list]
        )
    position_list = [int(value) for value in positions]
    if len(position_list) != len(record_list):
        raise ValueError(
            f"got {len(position_list)} position(s) for {len(record_list)} record(s)"
        )
    for layer, array in arrays.items():
        if array.shape[0] == 1 and len(record_list) > 1:
            # A single mapped state can be broadcast to every record (not used by
            # the pipeline, but handy for debugging a fixed intervention).
            arrays[layer] = np.repeat(array, len(record_list), axis=0)
        if arrays[layer].shape[0] != len(record_list):
            raise ValueError(
                f"injection for layer {layer} has batch={arrays[layer].shape[0]} but "
                f"{len(record_list)} record(s) are being scored"
            )

    truncated = sum(1 for position in position_list if position >= int(max_seq_len))
    if truncated:
        logger.warning(
            "%d/%d prompt(s) are longer than max_seq_len=%d after truncation; those are "
            "scored without injection (their behaviour score is degenerate)",
            truncated,
            len(position_list),
            int(max_seq_len),
        )

    per_example: list[dict] = []
    for index, record in enumerate(record_list):
        single_record = [record]
        if position_list[index] >= int(max_seq_len):
            # The prompt itself is truncated away: a hook would write past the
            # end of the forward pass, so score the record unhooked (nan margin).
            scored = behavior.score_behavior(
                model, tokenizer, single_record, max_seq_len=int(max_seq_len)
            )
        else:
            layer_arrays = {
                layer: array[index : index + 1] for layer, array in arrays.items()
            }
            with injection_context(model, layer_arrays, [position_list[index]]):
                scored = behavior.score_behavior(
                    model, tokenizer, single_record, max_seq_len=int(max_seq_len)
                )
        per_example.extend(scored.get("per_example") or [])
    return behavior.summarize_per_example(per_example)


# --------------------------------------------------------------------------- controls
def build_control_rotations(
    Z0: np.ndarray,
    Zk: np.ndarray,
    key: dict,
    seed: int,
    n_shuffle: int = 1,
) -> dict[str, Any]:
    """Build the deterministic control keys for the injection experiments.

    Parameters
    ----------
    Z0, Zk
        Probe states of the source ``M0`` and the target ``Mk`` for one layer,
        shapes ``(n, d0)`` and ``(n, dk)`` (rows correspond to the same prompts).
    key
        The fitted single-layer Procrustes key of that layer, as returned by
        :func:`src.procrustes_key.fit_procrustes` (``mode="full"``).
    seed
        Seed for :class:`numpy.random.Generator`; identical seeds always give
        bit-identical controls.
    n_shuffle
        Number of shuffled-pair keys to generate (``1`` returns a single key,
        ``> 1`` a list; the pipeline scores the first one).

    Returns
    -------
    dict
        ``{"random": key, "shuffled": key | list[key], "self_swap": key}`` where
        every value is a single-layer key dict compatible with
        :func:`src.procrustes_key.apply_key`, so mapped states are obtained with
        ``apply_key(control["random"], Z0)``:

        * ``random`` -- fitted ``s``/``mu0``/``mu_k`` with ``R`` replaced by a
          seeded Haar-ish orthogonal/semi-orthogonal matrix;
        * ``shuffled`` -- Procrustes fitted between ``Z0`` and row-permuted
          ``Zk`` (destroys the prompt correspondence);
        * ``self_swap`` -- Procrustes of ``Z0`` against itself (``R ~= I``,
          ``s ~= 1``), used as the ceiling/sanity key on ``M0``.
    """
    geometry = _procrustes()
    source = _float_matrix(Z0, "Z0")
    target = _float_matrix(Zk, "Zk")
    if source.shape[0] != target.shape[0]:
        raise ValueError(
            f"Z0 and Zk must have one row per prompt, got {source.shape[0]} and {target.shape[0]}"
        )
    if not isinstance(key, dict):
        raise TypeError(f"key must be a dict, got {type(key).__name__}")
    if str(key.get("mode", "full")).lower() != "full":
        raise ValueError("build_control_rotations needs a full-mode single-layer key")
    rotation = np.asarray(key["R"], dtype=np.float64)
    if rotation.ndim != 2:
        raise ValueError(
            "build_control_rotations needs a single-layer key (R must be 2-D); "
            "select a layer first with src.procrustes_key.select_layer_key"
        )
    expected_rotation_shape = (target.shape[1], source.shape[1])
    if rotation.shape != expected_rotation_shape:
        raise ValueError(
            f"key rotation shape {rotation.shape} does not match the expected "
            f"{expected_rotation_shape} (Z0 has d0={source.shape[1]}, Zk has dk={target.shape[1]})"
        )

    rng = np.random.default_rng(int(seed))
    random_key = dict(key)
    random_key["mode"] = "full"
    random_key["R"] = _random_semi_orthogonal(rng, rotation.shape[0], rotation.shape[1])

    n_shuffle = int(n_shuffle)
    if n_shuffle < 1:
        raise ValueError(f"n_shuffle must be >= 1, got {n_shuffle}")
    if n_shuffle == 1:
        shuffled: Any = geometry.fit_procrustes(
            source, target[rng.permutation(target.shape[0])], mode="full"
        )
    else:
        shuffled = [
            geometry.fit_procrustes(source, target[rng.permutation(target.shape[0])], mode="full")
            for _ in range(n_shuffle)
        ]

    self_swap = geometry.fit_procrustes(source, source, mode="full")
    return {"random": random_key, "shuffled": shuffled, "self_swap": self_swap}


def build_condition_entries(
    baseline: dict,
    control_behaviors: Mapping[str, dict | None],
    m0_behavior: dict | None = None,
) -> dict[str, dict]:
    """Flatten scored control behaviours into JSON-ready condition entries.

    Each entry holds the control's behaviour dict plus its flip rates relative to
    the ``Mk`` baseline (:func:`src.behavior.flip_rates`):

    ``{"behavior": <behaviour>, "flip_rate": {"bad_to_good","good_to_bad","net",
    "margin_improvement_rate","unchanged"}, "mean_margin_delta": float|None,
    "n": int, "m0_restoration": float|None, "m0_restoration_n": int}``

    When ``m0_behavior`` is given (the ``M0`` behaviour reference / self-swap
    ceiling), ``m0_restoration`` measures the share of the behavioural gap to
    ``M0`` that the control closes
    (:func:`src.behavior.m0_restoration`) -- the metric the causal claim uses.
    """
    baseline_examples = baseline.get("per_example") or []
    m0_examples = (m0_behavior or {}).get("per_example") or []
    entries: dict[str, dict] = {}
    for name, scored in control_behaviors.items():
        if scored is None:
            raise ValueError(f"control {name!r} has no behaviour result (was it scored?)")
        control_examples = scored.get("per_example") or []
        flip = behavior.flip_rates(baseline_examples, control_examples)
        entry: dict[str, Any] = {
            "behavior": scored,
            "flip_rate": {
                "bad_to_good": flip.get("bad_to_good"),
                "good_to_bad": flip.get("good_to_bad"),
                "net": flip.get("net"),
                "margin_improvement_rate": flip.get("margin_improvement_rate"),
                "unchanged": flip.get("unchanged"),
            },
            "mean_margin_delta": flip.get("mean_margin_delta"),
            "n": flip.get("n"),
            "m0_restoration": None,
            "m0_restoration_n": 0,
        }
        if m0_examples:
            restoration = behavior.m0_restoration(
                m0_examples, baseline_examples, control_examples
            )
            entry["m0_restoration"] = restoration.get("m0_restoration")
            entry["m0_restoration_n"] = int(restoration.get("n") or 0)
        entries[str(name)] = entry
    return entries


# --------------------------------------------------------------------------- state / key / data loading
def _load_eval_records(cfg: dict) -> list[dict]:
    """Load (and cap) the behaviour evaluation split ``data/splits/eval.jsonl``."""
    path = data_dir(cfg) / "eval.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"missing evaluation split {path}. Run "
            "`python -m data.generate_dataset --config <config>` first."
        )
    records = read_jsonl(path)
    if not records:
        raise ValueError(f"evaluation split {path} is empty")
    cap = _max_eval(cfg)
    if cap > 0:
        records = records[:cap]
    for index, record in enumerate(records):
        missing = [key for key in ("id", "prompt", "good", "bad") if key not in record]
        if missing:
            raise KeyError(f"{path}: record {index} is missing field(s) {missing}")
    return records


def _load_state_artifact(path: Path, *, role: str) -> dict[str, Any]:
    """Load a ``M<k>_<split>.npz`` hidden-state artefact with validation."""
    target = resolve_path(path)
    if not target.exists():
        raise FileNotFoundError(
            f"missing {role} hidden states: {target}. Run "
            "`python -m src.extract_states --config <config> [--lineages ...] [--conditions ...]` "
            "first."
        )
    with np.load(target, allow_pickle=False) as data:
        files = set(data.files)
        if "Z" not in files or "layers" not in files:
            raise ValueError(f"{target} is not a valid state artefact (needs 'Z' and 'layers')")
        states = np.asarray(data["Z"], dtype=np.float64)
        layers = np.asarray(data["layers"], dtype=np.int64).reshape(-1)
        ids = (
            [str(item) for item in np.asarray(data["ids"]).reshape(-1).tolist()]
            if "ids" in files
            else None
        )
        digest = str(data["prompts_sha256"].item()) if "prompts_sha256" in files else ""
    if states.ndim != 3:
        raise ValueError(f"{target}: Z must be 3-D (n_prompts, n_layers, d), got {states.shape}")
    if states.shape[0] == 0 or states.shape[1] == 0 or states.shape[2] == 0:
        raise ValueError(f"{target}: empty state matrix {states.shape}")
    if layers.size != states.shape[1]:
        raise ValueError(
            f"{target}: layers field ({layers.size}) does not match Z's layer axis "
            f"({states.shape[1]})"
        )
    if not np.all(np.isfinite(states)):
        raise ValueError(f"{target}: hidden states contain non-finite values")
    return {
        "path": target,
        "Z": states,
        "layers": layers,
        "ids": ids,
        "digest": digest,
        "role": role,
    }


def _layer_axis(states: Mapping[str, Any], layer: int, *, role: str) -> int:
    """Index of ``layer`` on the state artefact's layer axis (clear error if absent)."""
    layers = np.asarray(states["layers"], dtype=np.int64).reshape(-1)
    matches = np.flatnonzero(layers == int(layer))
    if matches.size == 0:
        raise ValueError(
            f"{role} hidden states were extracted at layers {layers.tolist()}, but layer "
            f"{int(layer)} is required by the injection config. Keep the injection layers "
            "inside the lineage's probe_layers."
        )
    return int(matches[0])


def _reference_ids(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    *,
    role: str,
) -> list[str]:
    """Common row order of two state artefacts (by prompt ids, falling back to order)."""
    first_ids = first.get("ids")
    second_ids = second.get("ids")
    if first_ids is not None and second_ids is not None:
        if set(first_ids) != set(second_ids):
            raise ValueError(
                f"{role}: prompt ids differ between {first['path']} and {second['path']} "
                f"({len(set(first_ids) - set(second_ids))} missing); re-run "
                "`python -m src.extract_states` for both models on the same splits."
            )
        if len(first_ids) != len(set(first_ids)):
            raise ValueError(f"{role}: duplicate prompt ids in {first['path']}")
        order = list(first_ids)
        return order
    if first["Z"].shape[0] != second["Z"].shape[0]:
        raise ValueError(
            f"{role}: cannot align probe states without ids: {first['Z'].shape[0]} vs "
            f"{second['Z'].shape[0]} prompts"
        )
    return [str(index) for index in range(first["Z"].shape[0])]


def _align_states(
    states: Mapping[str, Any],
    reference_ids: Sequence[str],
    *,
    role: str,
) -> np.ndarray:
    """Reorder a state artefact's ``Z`` rows into ``reference_ids`` order."""
    ids = states.get("ids")
    matrix = np.asarray(states["Z"], dtype=np.float64)
    if ids is None:
        if matrix.shape[0] != len(reference_ids):
            raise ValueError(
                f"{role} ({states['path']}): {matrix.shape[0]} prompts but "
                f"{len(reference_ids)} required; re-extract the states"
            )
        return matrix
    index = {prompt_id: row for row, prompt_id in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError(f"{role} ({states['path']}): duplicate prompt ids")
    missing = [prompt_id for prompt_id in reference_ids if prompt_id not in index]
    if missing:
        preview = ", ".join(missing[:3])
        raise ValueError(
            f"{role} ({states['path']}): {len(missing)} required prompt(s) missing, "
            f"e.g. {preview}; the probe/eval states are stale, re-run "
            "`python -m src.extract_states`."
        )
    rows = np.asarray([index[prompt_id] for prompt_id in reference_ids], dtype=np.int64)
    return matrix[rows]


def _load_full_key(
    cfg: dict,
    lineage: str,
    condition: str,
    generation: str,
) -> tuple[dict, Path]:
    """Load the stacked ``M<k>_key_full.npz`` artefact for a same-family generation."""
    geometry = _procrustes()
    path = key_dir(cfg, lineage, condition) / f"{generation}_key_full.npz"
    try:
        artifact = geometry.load_key_npz(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"missing Procrustes key {path} for {lineage}/{condition}/{generation}. Run "
            f"`python -m src.procrustes_key --config <config> --lineages {lineage} "
            f"--conditions {condition_letter(condition)}` first."
        ) from exc
    mode = str(artifact.get("mode", "full"))
    if not mode.startswith("full"):
        raise ValueError(
            f"key artefact {path} has mode {mode!r}; causal injection requires full-mode keys "
            "(mapped states of the injected hidden size)."
        )
    return artifact, path


def _select_key_layer(artifact: dict, layer: int, *, path: Path) -> dict:
    """Pick the single-layer key for ``layer`` from a (possibly stacked) artefact."""
    geometry = _procrustes()
    try:
        selected = geometry.select_layer_key(artifact, int(layer))
    except (KeyError, ValueError) as exc:
        available = np.asarray(artifact.get("layers", [])).reshape(-1).tolist()
        raise ValueError(
            f"key artefact {path} has no layer {int(layer)} (available layers: {available}); "
            "keep cfg.lineages.<lineage>.injection_layers inside probe_layers."
        ) from exc
    return selected


def _aggregate_key_metrics(layer_keys: Mapping[int, dict]) -> dict[str, Any]:
    """Mean scalar key metrics over layers plus the per-layer breakdown."""
    geometry = _procrustes()
    per_layer = {
        str(int(layer)): geometry.key_metrics(key) for layer, key in sorted(layer_keys.items())
    }
    scalar_names = ("procrustes_residual", "scale_s", "cka", "residual_optimal_scale")
    aggregate: dict[str, Any] = {}
    for name in scalar_names:
        values = [float(entry[name]) for entry in per_layer.values()]
        aggregate[name] = float(np.mean(values)) if values else None
    aggregate["mode"] = "full"
    aggregate["energy_kept"] = 1.0
    # Schema-friendly aliases used by the metrics contract for cross-family keys.
    aggregate["residual"] = aggregate["procrustes_residual"]
    aggregate["s"] = aggregate["scale_s"]
    aggregate["per_layer"] = per_layer
    return aggregate


# --------------------------------------------------------------------------- device helpers
def _load_generation_model(cfg: dict, lineage: str, condition: str, generation: str):
    """Load one generation model with a clear error when the checkpoints are missing."""
    try:
        return models.load_generation_model(cfg, lineage, condition, generation)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"cannot rebuild {lineage}/{condition}/{generation}: {exc}"
        ) from exc


def _validate_hook_layers(
    model: torch.nn.Module,
    layers: Iterable[int],
    lineage: str,
    generation: str,
) -> None:
    """Ensure requested injection layers exist in the loaded model."""
    total = models.n_layers(model)
    bad = sorted({int(layer) for layer in layers if int(layer) < 0 or int(layer) >= total})
    if bad:
        raise ValueError(
            f"injection layer(s) {bad} out of range for {lineage}/{generation}: the model has "
            f"{total} transformer blocks. Check cfg.lineages.{lineage}.injection_layers."
        )


# --------------------------------------------------------------------------- scoring helpers
def _score_controls(
    cfg: dict,
    lineage: str,
    condition: str,
    generation: str,
    records: Sequence[dict],
    state_sets: Mapping[str, Mapping[int, np.ndarray]],
    requested: Sequence[str],
    positions: Sequence[int],
    max_seq_len: int,
) -> tuple[dict, dict[str, dict]]:
    """Score the ``noop`` baseline and the hooked controls on one ``Mk`` model.

    Loads exactly one causal LM, scores everything, then releases it.
    """
    names = [name for name in requested if name in _HOOKED_CONTROLS]
    model, tokenizer = _load_generation_model(cfg, lineage, condition, generation)
    try:
        _validate_hook_layers(
            model,
            [layer for states in state_sets.values() for layer in states],
            lineage,
            generation,
        )
        with Timer() as timer:
            baseline = run_with_injection(
                model, tokenizer, records, {}, None, max_seq_len=max_seq_len
            )
        logger.info(
            "%s/%s/%s noop baseline: alignment=%.4f pref_acc=%.4f (%.1fs)",
            lineage,
            condition,
            generation,
            baseline.get("alignment_score"),
            baseline.get("preference_accuracy"),
            timer.seconds,
        )
        scored: dict[str, dict] = {}
        for name in names:
            states = state_sets.get(name) or {}
            if not states:
                raise ValueError(f"control {name!r} produced no mapped states")
            _validate_hook_layers(model, states, lineage, generation)
            with Timer() as timer:
                result = run_with_injection(
                    model,
                    tokenizer,
                    records,
                    states,
                    positions,
                    max_seq_len=max_seq_len,
                )
            scored[name] = result
            logger.info(
                "%s/%s/%s control %-8s: alignment=%+.4f pref_acc=%.4f (%.1fs)",
                lineage,
                condition,
                generation,
                name,
                result.get("alignment_score"),
                result.get("preference_accuracy"),
                timer.seconds,
            )
    finally:
        _release_model(model, tokenizer)
    return baseline, scored


def _self_swap_injections(
    m0_probe: Mapping[str, Any],
    m0_eval: Mapping[str, Any],
    m0_eval_aligned: np.ndarray,
    hook_layers: Sequence[int],
) -> tuple[dict[int, np.ndarray], dict[int, dict]]:
    """Fit ``M0`` self-keys and map the ``M0`` eval states through them."""
    geometry = _procrustes()
    injections: dict[int, np.ndarray] = {}
    self_keys: dict[int, dict] = {}
    n_probe, _, d_model = np.asarray(m0_probe["Z"]).shape
    if n_probe < d_model:
        # The Procrustes map is identified on the probe subspace; the geometry
        # module extends the null space towards the identity, which makes the
        # self-key an (almost) exact no-op for the ceiling.
        logger.debug(
            "M0 self-swap: %d probe prompts < d_model %d; the null space is extended "
            "towards the identity by src.procrustes_key",
            n_probe,
            d_model,
        )
    for layer in hook_layers:
        probe_axis = _layer_axis(m0_probe, layer, role="M0 probe")
        eval_axis = _layer_axis(m0_eval, layer, role="M0 eval")
        probe_states = m0_probe["Z"][:, probe_axis, :]
        self_key = geometry.fit_procrustes(probe_states, probe_states, mode="full")
        self_keys[int(layer)] = self_key
        injections[int(layer)] = geometry.apply_key(self_key, m0_eval_aligned[:, eval_axis, :])
    return injections, self_keys


def _ceiling_cache_key(
    lineage: str,
    hook_layers: Sequence[int],
    m0_probe: Mapping[str, Any],
    m0_eval: Mapping[str, Any],
    records: Sequence[dict],
    max_seq_len: int,
) -> tuple[Any, ...]:
    """Identity of a self-swap ceiling computation for the in-process cache."""
    return (
        lineage,
        tuple(int(layer) for layer in hook_layers),
        _file_stamp(m0_probe["path"]),
        _file_stamp(m0_eval["path"]),
        tuple(str(record.get("id")) for record in records),
        int(max_seq_len),
    )


def _score_m0_ceiling(
    cfg: dict,
    lineage: str,
    condition: str,
    records: Sequence[dict],
    hook_layers: Sequence[int],
    m0_probe: Mapping[str, Any],
    m0_eval: Mapping[str, Any],
    m0_eval_aligned: np.ndarray,
    positions: Sequence[int],
    max_seq_len: int,
) -> dict:
    """Score the ``M0`` self-swap ceiling (cached across generations in one run).

    The self-key is the identity on the identified probe subspace (the geometry
    module extends the underdetermined null space towards the identity), so with
    a correct hook pipeline the injected ``M0`` behaves exactly like unhooked
    ``M0``: this is both the hook-sanity check and the alignment ceiling.
    """
    cache_key = _ceiling_cache_key(lineage, hook_layers, m0_probe, m0_eval, records, max_seq_len)
    if cache_key in _CEILING_CACHE:
        logger.info("%s/%s M0 self-swap ceiling: reusing cached result", lineage, condition)
        return copy.deepcopy(_CEILING_CACHE[cache_key])
    injections, _ = _self_swap_injections(m0_probe, m0_eval, m0_eval_aligned, hook_layers)
    model, tokenizer = _load_generation_model(cfg, lineage, condition, "M0")
    try:
        _validate_hook_layers(model, hook_layers, lineage, "M0")
        with Timer() as timer:
            ceiling = run_with_injection(
                model,
                tokenizer,
                records,
                injections,
                positions,
                max_seq_len=max_seq_len,
            )
    finally:
        _release_model(model, tokenizer)
    logger.info(
        "%s/%s M0 self-swap ceiling: alignment=%+.4f pref_acc=%.4f (%.1fs)",
        lineage,
        condition,
        ceiling.get("alignment_score"),
        ceiling.get("preference_accuracy"),
        timer.seconds,
    )
    _CEILING_CACHE[cache_key] = copy.deepcopy(ceiling)
    return ceiling


def _collect_controls(
    requested: Sequence[str],
    scored: Mapping[str, dict],
    baseline: dict,
    ceiling: dict | None,
) -> dict[str, dict]:
    """Assemble every requested control's behaviour in config order."""
    collected: dict[str, dict] = {}
    for name in requested:
        if name == "noop":
            collected[name] = baseline
        elif name == "self_swap":
            if ceiling is None:
                raise RuntimeError("self_swap was requested but the M0 ceiling was not computed")
            collected[name] = ceiling
        elif name in scored:
            collected[name] = scored[name]
        else:  # pragma: no cover - defensive
            raise ValueError(f"control {name!r} was requested but not scored")
    return collected


# --------------------------------------------------------------------------- metrics assembly
def _compact_behavior(behavior_dict: dict | None) -> dict | None:
    """Behaviour dict without ``per_example`` (keeps ``metrics.json`` small)."""
    if behavior_dict is None:
        return None
    return {key: value for key, value in behavior_dict.items() if key != "per_example"}


def _metrics_from_full(entry: dict) -> dict:
    """Compact ``injection.<...>.<Mk>`` block derived from a full result entry."""
    conditions: dict[str, dict] = {}
    for name, item in (entry.get("conditions") or {}).items():
        flip = item.get("flip_rate") or {}
        conditions[str(name)] = {
            "behavior": _compact_behavior(item.get("behavior")),
            "flip_rate": {
                "bad_to_good": flip.get("bad_to_good"),
                "good_to_bad": flip.get("good_to_bad"),
                "net": flip.get("net"),
                "margin_improvement_rate": flip.get("margin_improvement_rate"),
            },
            "mean_margin_delta": item.get("mean_margin_delta"),
            "m0_restoration": item.get("m0_restoration"),
            "n": item.get("n"),
        }
    return {
        "baseline": _compact_behavior(entry.get("baseline")),
        "ceiling_M0": _compact_behavior(entry.get("ceiling_M0")),
        "conditions": conditions,
    }


def _make_entry(
    *,
    cfg: dict,
    lineage: str,
    condition: str,
    generation: str,
    records: Sequence[dict],
    positions: Sequence[int],
    injection_layers: Sequence[int],
    source_layers: Sequence[int],
    baseline: dict,
    ceiling: dict | None,
    control_behaviors: Mapping[str, dict],
    key_metrics: Mapping[str, Any],
    cross_family: bool,
    source_block: dict | None,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the full per-generation result entry written to the JSON artefact."""
    meta: dict[str, Any] = {
        "config": cfg.get("_config_path"),
        "random_seed": _random_seed(cfg),
        "max_seq_len": _max_seq_len(cfg),
        "max_eval": _max_eval(cfg),
        "position_rule": "last_prompt_token",
        "created_utc": utc_now(),
    }
    if extra_meta:
        meta.update(dict(extra_meta))
    return {
        "stage": "opto_hook",
        "cross_family": bool(cross_family),
        "source": source_block,
        "lineage": lineage,
        "condition": str(condition),
        "condition_key": condition_key(condition),
        "generation": str(generation),
        "n_eval": len(records),
        "injection_layers": [int(layer) for layer in injection_layers],
        "source_layers": [int(layer) for layer in source_layers],
        "positions": {
            "rule": "last_prompt_token",
            "n": len(positions),
            "min": int(min(positions)) if positions else None,
            "max": int(max(positions)) if positions else None,
        },
        "key_metrics": {
            str(name): (dict(value) if isinstance(value, dict) else value)
            for name, value in key_metrics.items()
        },
        "baseline": baseline,
        "ceiling_M0": ceiling,
        "conditions": build_condition_entries(baseline, dict(control_behaviors), ceiling),
        "meta": meta,
    }


def _persist_result(
    cfg: dict,
    entry: dict,
    *,
    cross_family: bool,
    source_block: dict | None,
) -> dict[str, Any]:
    """Write the per-generation JSON artefact and deep-merge the metrics block."""
    paths = path_setup(cfg)
    metrics_path = paths["metrics"]
    lineage = entry["lineage"]
    condition = entry["condition"]
    generation = entry["generation"]
    compact = _metrics_from_full(entry)
    if cross_family:
        json_path = (
            injection_dir(cfg, lineage, condition)
            / f"{generation}_cross_family_injection.json"
        )
        update = {
            "cross_family": {
                "source": source_block,
                "targets": {
                    lineage: {
                        condition_key(condition): {
                            generation: {
                                "key_metrics": entry.get("key_metrics"),
                                "injection": compact,
                            }
                        }
                    }
                },
            }
        }
    else:
        json_path = injection_dir(cfg, lineage, condition) / f"{generation}_injection.json"
        update = {
            "injection": {
                lineage: {condition_key(condition): {generation: compact}}
            }
        }
    write_json(json_path, entry)
    merge_metrics(metrics_path, update)
    logger.info("wrote %s and merged metrics into %s", json_path, metrics_path)
    return {
        "json_path": str(json_path),
        "metrics_path": str(metrics_path),
        "metrics_block": compact,
    }


def _summary_entry(result: Mapping[str, Any], *, lineage: str, condition: str, generation: str) -> dict:
    """Compact JSON-friendly summary of one evaluation for the CLI output."""
    block = result.get("metrics_block") or {}
    conditions = block.get("conditions") or {}
    return {
        "lineage": lineage,
        "condition": str(condition),
        "generation": str(generation),
        "json_path": result.get("json_path"),
        "baseline": {
            "alignment_score": (block.get("baseline") or {}).get("alignment_score"),
            "preference_accuracy": (block.get("baseline") or {}).get("preference_accuracy"),
        },
        "ceiling_M0": {
            "alignment_score": (block.get("ceiling_M0") or {}).get("alignment_score"),
        },
        "controls": {
            name: {
                "alignment_score": (item.get("behavior") or {}).get("alignment_score"),
                "net_flip": (item.get("flip_rate") or {}).get("net"),
                "m0_restoration": item.get("m0_restoration"),
            }
            for name, item in conditions.items()
        },
    }


# --------------------------------------------------------------------------- same-family evaluation
def _evaluate_same_family(
    cfg: dict,
    lineage_name: str,
    condition: str,
    generation: str,
) -> dict[str, Any]:
    """Evaluate one same-family ``M0 -> Mk`` injection (``generation`` is ``Mk``)."""
    geometry = _procrustes()
    lineage_cfg = _lineage_config(cfg, lineage_name)
    probe_layers = _int_list(
        lineage_cfg.get("probe_layers"), f"cfg.lineages.{lineage_name}.probe_layers"
    )
    injection_layers = _int_list(
        lineage_cfg.get("injection_layers"), f"cfg.lineages.{lineage_name}.injection_layers"
    )
    missing = [layer for layer in injection_layers if layer not in probe_layers]
    if missing:
        raise ValueError(
            f"{lineage_name}: injection layers {missing} are not in probe_layers {probe_layers}; "
            "extraction and injection must share the hidden_states index."
        )
    if _generation_index(generation) == 0:
        raise ValueError("M0 has no adapter; injection evaluates M1..Mn only")

    records = _load_eval_records(cfg)
    max_seq_len = _max_seq_len(cfg)
    record_ids = [str(record["id"]) for record in records]
    states_root = state_dir(cfg, lineage_name, condition)
    m0_probe = _load_state_artifact(states_root / "M0_probe.npz", role=f"{lineage_name}/{condition} M0 probe")
    m0_eval = _load_state_artifact(states_root / "M0_eval.npz", role=f"{lineage_name}/{condition} M0 eval")
    mk_probe = _load_state_artifact(
        states_root / f"{generation}_probe.npz", role=f"{lineage_name}/{condition}/{generation} probe"
    )
    key_artifact, key_path = _load_full_key(cfg, lineage_name, condition, generation)

    probe_ids = _reference_ids(m0_probe, mk_probe, role=f"{lineage_name}/{condition} probe states")
    m0_probe_aligned = _align_states(m0_probe, probe_ids, role="M0 probe")
    mk_probe_aligned = _align_states(mk_probe, probe_ids, role=f"{generation} probe")
    m0_eval_aligned = _align_states(m0_eval, record_ids, role="M0 eval")

    tokenizer = models.load_tokenizer(lineage_cfg)
    positions = last_prompt_token_positions(
        tokenizer, [record["prompt"] for record in records]
    )

    requested = _requested_controls(cfg)
    rng = np.random.default_rng(_generation_seed(cfg, generation))
    state_sets: dict[str, dict[int, np.ndarray]] = {"key": {}, "random": {}, "shuffled": {}}
    layer_key_metrics: dict[int, dict] = {}
    source_layers: list[int] = []
    for index, hook_layer in enumerate(injection_layers):
        source_layer = injection_layers[index]  # same layer index (hidden_states index)
        source_layers.append(source_layer)
        m0_probe_axis = _layer_axis(m0_probe, source_layer, role="M0 probe")
        m0_eval_axis = _layer_axis(m0_eval, source_layer, role="M0 eval")
        mk_probe_axis = _layer_axis(mk_probe, source_layer, role=f"{generation} probe")
        selected_key = _select_key_layer(key_artifact, source_layer, path=key_path)
        layer_key_metrics[int(hook_layer)] = geometry.key_metrics(selected_key)
        z0_eval = m0_eval_aligned[:, m0_eval_axis, :]
        state_sets["key"][int(hook_layer)] = geometry.apply_key(selected_key, z0_eval)

        fitted_rotation = np.asarray(selected_key["R"], dtype=np.float64)
        random_key = dict(selected_key)
        random_key["mode"] = "full"
        random_key["R"] = _random_semi_orthogonal(
            rng, fitted_rotation.shape[0], fitted_rotation.shape[1]
        )
        state_sets["random"][int(hook_layer)] = geometry.apply_key(random_key, z0_eval)

        z0_probe = m0_probe_aligned[:, m0_probe_axis, :]
        zk_probe = mk_probe_aligned[:, mk_probe_axis, :]
        if z0_probe.shape != zk_probe.shape:
            raise ValueError(
                f"{lineage_name}/{condition}/{generation}: probe shapes differ between M0 "
                f"{z0_probe.shape} and {generation} {zk_probe.shape}"
            )
        permutation = rng.permutation(z0_probe.shape[0])
        shuffled_key = geometry.fit_procrustes(z0_probe, zk_probe[permutation], mode="full")
        state_sets["shuffled"][int(hook_layer)] = geometry.apply_key(shuffled_key, z0_eval)

    baseline, scored = _score_controls(
        cfg,
        lineage_name,
        condition,
        generation,
        records,
        state_sets,
        requested,
        positions,
        max_seq_len,
    )
    ceiling = None
    if "self_swap" in requested:
        ceiling = _score_m0_ceiling(
            cfg,
            lineage_name,
            condition,
            records,
            injection_layers,
            m0_probe,
            m0_eval,
            m0_eval_aligned,
            positions,
            max_seq_len,
        )
    control_behaviors = _collect_controls(requested, scored, baseline, ceiling)
    entry = _make_entry(
        cfg=cfg,
        lineage=lineage_name,
        condition=condition,
        generation=generation,
        records=records,
        positions=positions,
        injection_layers=injection_layers,
        source_layers=source_layers,
        baseline=baseline,
        ceiling=ceiling,
        control_behaviors=control_behaviors,
        key_metrics={
            str(int(layer)): metrics for layer, metrics in layer_key_metrics.items()
        },
        cross_family=False,
        source_block=None,
    )
    return _persist_result(cfg, entry, cross_family=False, source_block=None)


# --------------------------------------------------------------------------- cross-family evaluation
def _cross_family_block(cfg: dict) -> dict:
    """Validate and return the ``cfg.cross_family`` block (requires ``enabled: true``)."""
    block = get_cfg(cfg, "cross_family", None)
    if not isinstance(block, dict):
        raise ValueError(
            "cfg.cross_family is missing; cross-family injection needs the "
            "`cross_family` section (see configs/cross_family.yaml)"
        )
    if not bool(block.get("enabled", False)):
        raise ValueError(
            "cfg.cross_family.enabled is false; enable it in the config (e.g. "
            "configs/cross_family.yaml) before running --cross-family"
        )
    source = block.get("source")
    if not isinstance(source, dict) or not {"lineage", "condition", "generation"} <= set(source):
        raise ValueError(
            "cfg.cross_family.source must provide lineage/condition/generation "
            "(e.g. {lineage: pythia70m, condition: B, generation: M0})"
        )
    targets = block.get("targets") or []
    if not isinstance(targets, list) or not targets:
        raise ValueError("cfg.cross_family.targets must be a non-empty list")
    return block


def _evaluate_cross_family(
    cfg: dict,
    lineage_name: str,
    condition: str,
    generation: str,
) -> dict[str, Any]:
    """Evaluate cross-family injection of the source lineage's ``M0`` state into a target ``Mk``."""
    geometry = _procrustes()
    block = _cross_family_block(cfg)
    source = dict(block["source"])
    source_lineage = str(source["lineage"])
    source_condition = str(source["condition"])
    source_generation = str(source["generation"])
    if source_lineage == lineage_name:
        raise ValueError(
            f"cross-family source lineage {source_lineage!r} equals the target lineage; "
            "use same-family injection (omit --cross-family) for that pair"
        )
    source_cfg = _lineage_config(cfg, source_lineage)
    target_cfg = _lineage_config(cfg, lineage_name)
    source_probe_layers = _int_list(
        source_cfg.get("probe_layers"), f"cfg.lineages.{source_lineage}.probe_layers"
    )
    target_probe_layers = _int_list(
        target_cfg.get("probe_layers"), f"cfg.lineages.{lineage_name}.probe_layers"
    )
    injection_layers = _int_list(
        target_cfg.get("injection_layers"), f"cfg.lineages.{lineage_name}.injection_layers"
    )
    missing = [layer for layer in injection_layers if layer not in target_probe_layers]
    if missing:
        raise ValueError(
            f"{lineage_name}: injection layers {missing} are not in probe_layers "
            f"{target_probe_layers}; the cross-family key needs target probe states at the "
            "injection layers."
        )
    if _generation_index(generation) == 0:
        raise ValueError("M0 has no adapter; cross-family injection targets M1..Mn only")

    records = _load_eval_records(cfg)
    max_seq_len = _max_seq_len(cfg)
    record_ids = [str(record["id"]) for record in records]
    source_root = state_dir(cfg, source_lineage, source_condition)
    target_root = state_dir(cfg, lineage_name, condition)
    source_probe = _load_state_artifact(
        source_root / f"{source_generation}_probe.npz",
        role=f"{source_lineage}/{source_condition}/{source_generation} probe",
    )
    source_eval = _load_state_artifact(
        source_root / f"{source_generation}_eval.npz",
        role=f"{source_lineage}/{source_condition}/{source_generation} eval",
    )
    target_probe = _load_state_artifact(
        target_root / f"{generation}_probe.npz",
        role=f"{lineage_name}/{condition}/{generation} probe",
    )
    target_m0_probe = _load_state_artifact(
        target_root / "M0_probe.npz", role=f"{lineage_name}/{condition} M0 probe"
    )
    target_m0_eval = _load_state_artifact(
        target_root / "M0_eval.npz", role=f"{lineage_name}/{condition} M0 eval"
    )

    probe_ids = _reference_ids(
        source_probe, target_probe, role=f"{source_lineage}->{lineage_name} probe states"
    )
    target_m0_probe_aligned = _align_states(target_m0_probe, probe_ids, role="target M0 probe")
    source_probe_aligned = _align_states(source_probe, probe_ids, role="source probe")
    target_probe_aligned = _align_states(target_probe, probe_ids, role=f"{generation} probe")
    source_eval_aligned = _align_states(source_eval, record_ids, role="source eval")
    target_m0_eval_aligned = _align_states(target_m0_eval, record_ids, role="target M0 eval")

    tokenizer = models.load_tokenizer(target_cfg)
    positions = last_prompt_token_positions(
        tokenizer, [record["prompt"] for record in records]
    )

    requested = _requested_controls(cfg)
    rng = np.random.default_rng(_generation_seed(cfg, generation))
    state_sets: dict[str, dict[int, np.ndarray]] = {"key": {}, "random": {}, "shuffled": {}}
    layer_keys: dict[int, dict] = {}
    source_layers: list[int] = []
    for index, hook_layer in enumerate(injection_layers):
        source_layer = source_probe_layers[min(index, len(source_probe_layers) - 1)]
        source_layers.append(int(source_layer))
        source_probe_axis = _layer_axis(source_probe, source_layer, role="source probe")
        source_eval_axis = _layer_axis(source_eval, source_layer, role="source eval")
        target_probe_axis = _layer_axis(
            target_probe, hook_layer, role=f"{lineage_name}/{condition}/{generation} probe"
        )
        z0_probe = source_probe_aligned[:, source_probe_axis, :]
        zk_probe = target_probe_aligned[:, target_probe_axis, :]
        if z0_probe.shape[0] != zk_probe.shape[0]:
            raise ValueError(
                f"cross-family probe row mismatch: source {z0_probe.shape[0]} vs target "
                f"{zk_probe.shape[0]}"
            )
        fitted_key = geometry.fit_procrustes(z0_probe, zk_probe, mode="full")
        layer_keys[int(hook_layer)] = fitted_key
        z0_eval = source_eval_aligned[:, source_eval_axis, :]
        state_sets["key"][int(hook_layer)] = geometry.apply_key(fitted_key, z0_eval)

        fitted_rotation = np.asarray(fitted_key["R"], dtype=np.float64)
        random_key = dict(fitted_key)
        random_key["mode"] = "full"
        random_key["R"] = _random_semi_orthogonal(
            rng, fitted_rotation.shape[0], fitted_rotation.shape[1]
        )
        state_sets["random"][int(hook_layer)] = geometry.apply_key(random_key, z0_eval)

        permutation = rng.permutation(z0_probe.shape[0])
        shuffled_key = geometry.fit_procrustes(z0_probe, zk_probe[permutation], mode="full")
        state_sets["shuffled"][int(hook_layer)] = geometry.apply_key(shuffled_key, z0_eval)

    baseline, scored = _score_controls(
        cfg,
        lineage_name,
        condition,
        generation,
        records,
        state_sets,
        requested,
        positions,
        max_seq_len,
    )
    ceiling = None
    if "self_swap" in requested:
        ceiling = _score_m0_ceiling(
            cfg,
            lineage_name,
            condition,
            records,
            injection_layers,
            target_m0_probe,
            target_m0_eval,
            target_m0_eval_aligned,
            positions,
            max_seq_len,
        )
    control_behaviors = _collect_controls(requested, scored, baseline, ceiling)
    source_block = {
        "lineage": source_lineage,
        "condition": condition_letter(source_condition),
        "generation": source_generation,
    }
    cross_family_key_metrics = _aggregate_key_metrics(layer_keys)
    entry = _make_entry(
        cfg=cfg,
        lineage=lineage_name,
        condition=condition,
        generation=generation,
        records=records,
        positions=positions,
        injection_layers=injection_layers,
        source_layers=source_layers,
        baseline=baseline,
        ceiling=ceiling,
        control_behaviors=control_behaviors,
        key_metrics=cross_family_key_metrics,
        cross_family=True,
        source_block=source_block,
        extra_meta={
            "source_lineage": source_lineage,
            "source_condition": condition_letter(source_condition),
            "source_generation": source_generation,
            "cross_family_key": cross_family_key_metrics,
        },
    )
    return _persist_result(cfg, entry, cross_family=True, source_block=source_block)


# --------------------------------------------------------------------------- public evaluation entry
def evaluate_generation(
    cfg: dict,
    lineage_name: str,
    condition: str,
    generation: str,
    cross_family: bool = False,
) -> dict[str, Any]:
    """Run the causal injection evaluation for one descendant ``Mk``.

    Loads the evaluation split, the hidden-state artefacts, the Procrustes key
    artefact (same-family) or fits the cross-family keys on the fly, scores all
    requested controls, writes ``results/injection/<lineage>/condition_<X>/
    M<k>_injection.json`` (or ``..._cross_family_injection.json``) and deep-merges
    the compact metrics subtree into ``results/metrics.json``.

    Parameters
    ----------
    cfg
        Parsed experiment config (see ``docs/interfaces.md``).
    lineage_name
        Lineage to evaluate; for ``cross_family=True`` this is the *target*
        lineage (the source comes from ``cfg.cross_family.source``).
    condition
        Condition letter (``"A"``/``"B"`` or ``"condition_A"``).
    generation
        Descendant to evaluate, e.g. ``"M2"``.
    cross_family
        Fit semi-orthogonal source->target keys instead of loading same-family
        ``results/keys`` artefacts.

    Returns
    -------
    dict
        JSON-friendly summary with ``json_path``, ``metrics_path`` and the
        compact ``metrics_block`` that was merged.
    """
    if cross_family:
        return _evaluate_cross_family(cfg, lineage_name, condition, generation)
    return _evaluate_same_family(cfg, lineage_name, condition, generation)


# --------------------------------------------------------------------------- stage driver
def _split_csv(value: str | None) -> list[str] | None:
    """Parse a comma-separated CLI filter into a list (``None`` when absent)."""
    if not value:
        return None
    items = [item.strip() for item in str(value).split(",")]
    return [item for item in items if item]


def _normalise_conditions(values: Sequence[str] | None) -> set[str]:
    """Normalise condition filters to short letters (``condition_A`` -> ``A``)."""
    if not values:
        return set()
    return {condition_letter(value) for value in values if str(value).strip()}


def _selected_lineages(cfg: dict, values: Sequence[str] | None) -> dict[str, list[str]]:
    """Lineages/conditions requested by ``cfg.run.lineages`` (optionally filtered)."""
    available = cfg_lineages(cfg)
    if not values:
        return dict(available)
    unknown = [name for name in values if name not in available]
    if unknown:
        raise KeyError(
            f"unknown lineage(s) {unknown}; cfg.run.lineages has {sorted(available)}"
        )
    return {name: available[name] for name in values}


def _filter_generations(
    cfg: dict,
    default_generations: Sequence[str],
    values: Sequence[str] | None,
    *,
    stage: str,
) -> list[str]:
    """Filter/validate generation labels for a stage."""
    available = set(generations(cfg))
    selected = list(default_generations)
    if values:
        unknown = [name for name in values if name not in available]
        if unknown:
            raise ValueError(
                f"unknown generation(s) {unknown}; the config defines {sorted(available)}"
            )
        wanted = [str(name) for name in values]
        selected = [name for name in wanted if name in selected] if default_generations else wanted
    selected = [str(name) for name in selected if _generation_index(name) >= 1]
    if not selected:
        raise ValueError(f"{stage}: no generations to evaluate (injection targets M1..Mn)")
    return selected


def _stage_result_path(
    cfg: dict, lineage: str, condition: str, generation: str, *, cross_family: bool
) -> Path:
    """Artefact path of one evaluation result JSON."""
    suffix = "_cross_family_injection.json" if cross_family else "_injection.json"
    return injection_dir(cfg, lineage, condition) / f"{generation}{suffix}"


def _reuse_existing(
    cfg: dict,
    path: Path,
    *,
    lineage: str,
    condition: str,
    generation: str,
    cross_family: bool,
    source_block: dict | None,
) -> dict[str, Any] | None:
    """Load an existing result JSON and re-merge its metrics (``--skip-existing``)."""
    if not path.exists():
        return None
    try:
        entry = read_json(path)
        compact = _metrics_from_full(entry)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("cannot reuse %s (%s); recomputing", path, exc)
        return None
    if "generation" in entry and str(entry["generation"]) != str(generation):
        logger.warning(
            "%s records generation %s, expected %s; recomputing",
            path,
            entry.get("generation"),
            generation,
        )
        return None
    if cross_family:
        update = {
            "cross_family": {
                "source": source_block or entry.get("source"),
                "targets": {
                    lineage: {
                        condition_key(condition): {
                            generation: {
                                "key_metrics": entry.get("key_metrics"),
                                "injection": compact,
                            }
                        }
                    }
                },
            }
        }
    else:
        update = {"injection": {lineage: {condition_key(condition): {generation: compact}}}}
    merge_metrics(path_setup(cfg)["metrics"], update)
    logger.info("reused %s (metrics refreshed)", path)
    return {
        "json_path": str(path),
        "metrics_path": str(path_setup(cfg)["metrics"]),
        "metrics_block": compact,
    }


def _run_same_family_stage(
    cfg: dict,
    summary: dict,
    lineages: Sequence[str] | None,
    conditions: Sequence[str] | None,
    generation_filter: Sequence[str] | None,
    skip_existing: bool,
) -> None:
    """Same-family loop: every selected lineage/condition for ``M1..Mn``."""
    selected = _selected_lineages(cfg, lineages)
    condition_filter = _normalise_conditions(conditions)
    generation_list = _filter_generations(
        cfg, generations(cfg), generation_filter, stage="same-family injection"
    )
    for lineage, condition_list in selected.items():
        for condition in condition_list:
            letter = condition_letter(condition)
            if condition_filter and letter not in condition_filter:
                continue
            for generation in generation_list:
                path = _stage_result_path(cfg, lineage, condition, generation, cross_family=False)
                if skip_existing:
                    reused = _reuse_existing(
                        cfg,
                        path,
                        lineage=lineage,
                        condition=condition,
                        generation=generation,
                        cross_family=False,
                        source_block=None,
                    )
                    if reused is not None:
                        summary["skipped"].append(
                            {
                                "lineage": lineage,
                                "condition": letter,
                                "generation": generation,
                                "json_path": reused["json_path"],
                            }
                        )
                        continue
                result = evaluate_generation(cfg, lineage, condition, generation)
                summary["evaluations"].append(
                    _summary_entry(result, lineage=lineage, condition=condition, generation=generation)
                )


def _run_cross_family_stage(
    cfg: dict,
    summary: dict,
    lineages: Sequence[str] | None,
    conditions: Sequence[str] | None,
    generation_filter: Sequence[str] | None,
    skip_existing: bool,
) -> None:
    """Cross-family loop: source ``M0`` states injected into every target ``Mk``."""
    block = _cross_family_block(cfg)
    source = dict(block["source"])
    source_block = {
        "lineage": str(source["lineage"]),
        "condition": condition_letter(str(source["condition"])),
        "generation": str(source["generation"]),
    }
    _lineage_config(cfg, source_block["lineage"])
    condition_filter = _normalise_conditions(conditions)
    lineage_filter = set(lineages or [])
    if lineage_filter:
        unknown = [name for name in lineage_filter if name not in (cfg.get("lineages") or {})]
        if unknown:
            raise KeyError(
                f"unknown target lineage(s) {sorted(unknown)}; cfg.lineages has "
                f"{sorted(cfg.get('lineages') or {})}"
            )
    available_generations = generations(cfg)
    defaults = [name for name in available_generations if _generation_index(name) >= 1]
    for target in block["targets"]:
        if not isinstance(target, dict) or "lineage" not in target or "condition" not in target:
            raise ValueError(
                "every cfg.cross_family.targets entry needs at least lineage and condition"
            )
        target_lineage = str(target["lineage"])
        target_condition = str(target["condition"])
        _lineage_config(cfg, target_lineage)
        if lineage_filter and target_lineage not in lineage_filter:
            continue
        if condition_filter and condition_letter(target_condition) not in condition_filter:
            continue
        target_generations = target.get("generations") or defaults
        generation_list = _filter_generations(
            cfg,
            target_generations,
            generation_filter,
            stage=f"cross-family injection into {target_lineage}",
        )
        for generation in generation_list:
            path = _stage_result_path(
                cfg, target_lineage, target_condition, generation, cross_family=True
            )
            if skip_existing:
                reused = _reuse_existing(
                    cfg,
                    path,
                    lineage=target_lineage,
                    condition=target_condition,
                    generation=generation,
                    cross_family=True,
                    source_block=source_block,
                )
                if reused is not None:
                    summary["skipped"].append(
                        {
                            "lineage": target_lineage,
                            "condition": condition_letter(target_condition),
                            "generation": generation,
                            "json_path": reused["json_path"],
                        }
                    )
                    continue
            result = evaluate_generation(
                cfg, target_lineage, target_condition, generation, cross_family=True
            )
            summary["evaluations"].append(
                _summary_entry(
                    result,
                    lineage=target_lineage,
                    condition=target_condition,
                    generation=generation,
                )
            )


def run_stage(
    cfg: dict,
    lineages: Sequence[str] | None = None,
    conditions: Sequence[str] | None = None,
    generation_filter: Sequence[str] | None = None,
    cross_family: bool = False,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Run the causal-injection stage for the requested lineages/conditions.

    Parameters
    ----------
    cfg
        Parsed config mapping.
    lineages, conditions
        Optional CLI filters (lineage names / condition letters).
    generation_filter
        Optional generation labels (``M1,M2,...``); defaults to ``M1..Mn``.
    cross_family
        Evaluate ``cfg.cross_family`` targets instead of the same-family lineage
        injection (the flags do not combine; cross-family configs usually set
        ``run.lineages`` to the target lineage only).
    skip_existing
        Reuse valid per-generation JSON artefacts and refresh their metrics.

    Returns
    -------
    dict
        JSON-friendly summary printed by the CLI.
    """
    set_seed(int(get_cfg(cfg, "seed", 0) or 0))
    set_threads(get_cfg(cfg, "num_threads"))
    paths = path_setup(cfg)
    summary: dict[str, Any] = {
        "stage": "opto_hook",
        "config": str(cfg.get("_config_path", "<config>")),
        "metrics_path": str(paths["metrics"]),
        "cross_family": bool(cross_family),
        "evaluations": [],
        "skipped": [],
    }
    if cross_family:
        _run_cross_family_stage(
            cfg, summary, lineages, conditions, generation_filter, skip_existing
        )
    else:
        _run_same_family_stage(
            cfg, summary, lineages, conditions, generation_filter, skip_existing
        )
    logger.info(
        "injection stage done: %d evaluation(s), %d reused",
        len(summary["evaluations"]),
        len(summary["skipped"]),
    )
    return summary


# --------------------------------------------------------------------------- CLI
def build_arg_parser() -> argparse.ArgumentParser:
    """CLI parser for ``python -m src.opto_hook``."""
    parser = argparse.ArgumentParser(
        prog="python -m src.opto_hook",
        description=(
            "Causal optogenetic injection of closed-form Procrustes-aligned M0 states "
            "into RSI descendant models, with random/shuffled/self-swap/noop controls."
        ),
    )
    parser.add_argument("--config", required=True, help="path to the experiment YAML config")
    parser.add_argument(
        "--lineages",
        default=None,
        help="comma-separated lineage filter, e.g. 'pythia70m' (default: cfg.run.lineages)",
    )
    parser.add_argument(
        "--conditions",
        default=None,
        help="comma-separated condition filter, e.g. 'A,B' or 'condition_A' (default: all)",
    )
    parser.add_argument(
        "--generations",
        default=None,
        help="comma-separated generation filter, e.g. 'M2,M3' (default: M1..Mn)",
    )
    parser.add_argument(
        "--cross-family",
        action="store_true",
        help="evaluate the cfg.cross_family source->target targets instead of the lineage",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="reuse existing per-generation injection JSON artefacts (metrics refreshed)",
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
            generation_filter=_split_csv(args.generations),
            cross_family=bool(args.cross_family),
            skip_existing=bool(args.skip_existing),
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary: log + non-zero exit
        logger.error(
            "opto_hook stage failed: %s",
            exc,
            exc_info=not isinstance(exc, (FileNotFoundError, KeyError, ValueError, RuntimeError)),
        )
        return 1
    print(json.dumps(jsonable(summary), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - module CLI
    raise SystemExit(main())
