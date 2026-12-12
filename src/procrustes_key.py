"""Closed-form "Plato's Key" geometry: orthogonal Procrustes, CKA, PCA modes.

This module is **pure NumPy** (it never imports torch) so its core can be unit
tested on synthetic arrays.  The command line wrapper reads the per-generation
hidden-state artefacts written by :mod:`src.extract_states` and writes the key
artefacts consumed by :mod:`src.opto_hook`.

Map
---
Given source states ``Z0`` (n, d0) and target states ``Zk`` (n, dk) collected on
the same n prompts, column-centre them (``Z0c = Z0 - mu0``,
``Zkc = Zk - muk``) and fit the closed-form linear map

    z_Mk ~= mu_k + s * R (z_M0 - mu_0)

``full`` mode (any d0, dk -- used for the same-family lineage and for
cross-family transfer)
    ``C = Zkc.T @ Z0c`` (dk, d0); ``U, S, Vt = svd(C, full_matrices=False)``;
    ``R = U @ Vt`` is the orthogonal polar factor, a (dk, d0) semi-orthogonal
    matrix: ``R @ R.T == I`` when ``dk <= d0`` and ``R.T @ R == I`` when
    ``d0 <= dk`` (square orthogonal when ``d0 == dk``).
    **Underdetermined regime:** with fewer prompts than features (``n`` <
    ``min(d0, dk)``, e.g. 96 probe prompts in a 512-dim space) ``C`` has rank at
    most n, so ``R`` is only identified on the observed prompt subspace.  The
    free orthogonal extension is fixed deterministically as the one closest (in
    Frobenius norm) to the identity embedding ``eye(dk, d0)``; this leaves the
    fit on the probe states exactly unchanged while avoiding an arbitrary
    (SVD-implementation-dependent) rotation of the unconstrained directions, so
    ``rotations_deg`` and injector generalisation stay meaningful.  The fit is
    evaluated with an exact ``n x n`` SVD after complete QR factorisations
    instead of a rank-deficient ``dk x d0`` SVD (faster and better conditioned).
    ``s = ||Zkc||_F / ||Z0c||_F`` and the reported residual is
    ``||Zkc - s R Z0c||_F / ||Zkc||_F``.  ``residual_optimal_scale`` uses the
    least-squares scale for the fixed R produced by the fit,
    ``s_opt = sum(S) / ||Z0c||_F^2`` (exactly optimal for square orthogonal R;
    kept to the documented contract for rectangular R, where it is exact for
    the Pythia(512) -> GPT-2(768) orientation because ``R.T R = I`` there).

``pca`` mode (requires ``d0 == dk``; raises for cross-family)
    A shared orthonormal basis ``P`` (d, k) holds the top-k right singular
    vectors of the centred concatenated matrix ``vstack([Z0c, Zkc])`` (both
    spaces use the *same* basis, signs oriented deterministically so that the
    largest-|.| component of every column is positive; when ``k`` exceeds the
    numerical rank of the concatenated data the basis is completed with
    null-space right singular vectors, so ``P.shape == (d, k)`` always holds for
    ``k <= d``).  ``A = Z0c @ P``, ``B = Zkc @ P`` are related by a k x k
    full-mode Procrustes map ``(s, R_pca)``; the reported residual and scale
    are measured in the k-dimensional projection (column means of A/B are zero
    by construction).  ``energy_kept = sum_{i<k} sigma_i^2 / sum_i sigma_i^2``
    is the PCA explained-variance ratio.

Artefacts
---------
``python -m src.procrustes_key`` writes one ``M<k>_key_<mode>.npz`` per
generation into ``results/keys/<lineage>/condition_<X>/`` with one key **per
probe layer**, stacked along a leading axis of length ``L = len(layers)``:

    mode, layers (int32, L), d0, dk, pca_dim (pca only)
    full: R (L,dk,d0), s (L), mu0 (L,d0), muk (L,dk),
          residual (L), residual_optimal_scale (L), cka (L), energy_kept (L)
    pca:  P0 (L,d,k), Pk (L,d,k), R_pca (L,k,k), s (L), mu0 (L,d), muk (L,d),
          residual (L), residual_optimal_scale (L), cka (L), energy_kept (L)

``fit_procrustes`` and ``apply_key`` operate on **single-layer** keys; use
:func:`select_layer_key` to pick one layer out of a stacked artefact before
applying it (``python -m src.opto_hook`` needs exactly that).  ``key_metrics``
and :func:`rotations_deg` accept either form (stacked scalars are averaged).

CLI
---
::

    python -m src.procrustes_key --config C [--lineages a,b] [--conditions A,B] [--skip-existing]

For every requested lineage / condition and generation ``M1..Mn`` it fits the
full-dimensional key plus one PCA key per ``cfg.probe.pca_dims`` entry (PCA
modes only when source and target share a hidden size), saves the artefacts,
and deep-merges

    geometry.<lineage>.condition_<X>.<Mk> = {
        "modes": {"full": {...key_metrics, "per_layer": {layer: {...}}}, ...},
        "rotations_deg": <mean full-mode rotation angle in degrees>}

into ``results/metrics.json``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .common import (
    cfg_lineages,
    condition_key,
    condition_letter,
    get_cfg,
    get_logger,
    jsonable,
    key_dir,
    load_config,
    load_metrics,
    merge_metrics,
    path_setup,
    resolve_path,
    set_seed,
    set_threads,
    state_dir,
)

logger = get_logger("optokey.procrustes")

#: Threshold below which a Frobenius norm is treated as numerically zero.
_TINY = 1e-12

#: Scalar key fields consumed by :func:`key_metrics`.
_METRIC_KEY_FIELDS = (
    "s",
    "residual",
    "residual_optimal_scale",
    "cka",
    "energy_kept",
)

#: Fields stacked along the leading layer axis when building a key artefact.
_STACKABLE_FIELDS = (
    "R",
    "s",
    "mu0",
    "muk",
    "residual",
    "residual_optimal_scale",
    "cka",
    "energy_kept",
    "P0",
    "Pk",
    "R_pca",
)


# --------------------------------------------------------------------------- numeric helpers
def _as_float_matrix(value: Any, name: str) -> np.ndarray:
    """Return ``value`` as a non-empty 2-D float64 matrix."""
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {matrix.shape}")
    if matrix.size == 0:
        raise ValueError(f"{name} must be non-empty, got shape {matrix.shape}")
    return matrix


def _finite(value: float) -> float:
    """Clamp non-finite floats to 0.0 so metrics.json always stays valid JSON."""
    value = float(value)
    return value if np.isfinite(value) else 0.0


def _relative_residual(
    target: np.ndarray,
    source: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    target_norm: float,
) -> float:
    """``||target - scale * source @ rotation.T||_F / target_norm`` with guards."""
    predicted = scale * (source @ rotation.T)
    numerator = float(np.linalg.norm(target - predicted, ord="fro"))
    if target_norm > _TINY:
        return _finite(numerator / target_norm)
    # A zero-energy target: the map is exact iff it reproduces the zero matrix.
    return 0.0 if numerator <= _TINY else 1.0


def _polar_factor(matrix: np.ndarray) -> np.ndarray:
    """Orthogonal polar factor of a matrix (``U @ Vt`` from its SVD)."""
    u, _, vt = np.linalg.svd(matrix, full_matrices=False)
    return u @ vt


def _cross_svd(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(R, singular_values)`` for the cross-covariance ``target.T @ source``.

    Identified action
        ``R`` is the (dk, d0) orthogonal Procrustes factor, i.e. the polar factor
        of ``target.T @ source`` (the feature-major ``Zk_c Z0_c^T`` of the
        interface contract), with ``singular_values`` its singular values.

    Underdetermined regime (``n < min(d0, dk)``, e.g. 96 probe prompts in a
    512-dim hidden space)
        The cross matrix has rank at most ``r = rank(Z0c) <= n - 1`` (column
        centring removes one dimension), so the polar factor is only identified
        on the r-dimensional subspace spanned by the observed prompts; its
        action on the orthogonal complement is a free orthogonal extension.
        The extension is chosen deterministically as the one with the minimum
        Frobenius distance to the identity embedding ``eye(dk, d0)``, which
        (a) leaves the fit on the probe data exactly unchanged and (b) makes the
        reported rotation angles and the mapped states outside the probe
        subspace as close to the source as possible.  Concretely, with complete
        QR factorisations ``source.T = Qa Ra``, ``target.T = Qb Rb`` and the
        ``n x n`` SVD ``Rb[:n] Ra[:n].T = Um Sm Vm.T`` (numerical rank r), the
        identified part is ``P = Qb[:r] Um[:, :r] Vm[:r, :].T Qa[:r].T`` and the
        null blocks are joined by
        ``polar(Qb[:, r:].T @ eye(dk, d0) @ Qa[:, r:])``.

    Direct regime
        When ``n >= min(d0, dk)`` the cross matrix is (generically) full rank and
        the textbook SVD-based polar factor is unique; a plain (dk, d0) SVD is
        used.  The underdetermined path is much faster (an ``n x n`` instead of a
        ``dk x d0 x min(dk, d0)`` decomposition) and better conditioned.
    """
    n_samples, d0 = source.shape
    dk = target.shape[1]
    if n_samples < min(d0, dk):
        qa, ra = np.linalg.qr(source.T, mode="complete")  # (d0, d0), (d0, n)
        qb, rb = np.linalg.qr(target.T, mode="complete")  # (dk, dk), (dk, n)
        reduced = rb[:n_samples, :] @ ra[:n_samples, :].T  # (n, n)
        um, singular_values, vmt = np.linalg.svd(reduced, full_matrices=False)
        # The identified subspace has the numerical rank of the centred data,
        # which is at most n - 1 (column centring already removes one dimension).
        if singular_values.size:
            tolerance = (
                max(reduced.shape) * np.finfo(np.float64).eps * float(singular_values[0])
            )
            rank = int(np.sum(singular_values > tolerance))
        else:  # pragma: no cover - n >= 1 always
            rank = 0
        identified = (qb[:, :n_samples] @ um[:, :rank]) @ (
            vmt[:rank, :] @ qa[:, :n_samples].T
        )
        null_in = qa[:, rank:]  # (d0, d0 - rank): orthogonal to the observed subspace
        null_out = qb[:, rank:]  # (dk, dk - rank): orthogonal to the target subspace
        if null_in.shape[1] and null_out.shape[1]:
            embedding = np.eye(dk, d0)
            null_block = _polar_factor(null_out.T @ embedding @ null_in)  # (dk-r, d0-r)
            rotation = identified + null_out @ null_block @ null_in.T
        else:  # pragma: no cover - rank full (cannot happen in this branch)
            rotation = identified
        return rotation, singular_values
    cross = target.T @ source  # (dk, d0): Zk_c Z0_c^T (feature-major convention)
    u, singular_values, vt = np.linalg.svd(cross, full_matrices=False)
    return u @ vt, singular_values


def _fit_centred(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Full-mode Procrustes between already column-centred source/target matrices.

    Inputs are sample-major: ``source`` (n, d0) and ``target`` (n, dk).  Returns
    ``(R, s, residual, residual_optimal_scale)`` where R (dk, d0) is the
    orthogonal/semi-orthogonal Procrustes rotation of :func:`_cross_svd`, ``s``
    the Frobenius-norm scale and the residuals are relative to the target energy.
    """
    rotation, singular_values = _cross_svd(source, target)
    source_norm = float(np.linalg.norm(source, ord="fro"))
    target_norm = float(np.linalg.norm(target, ord="fro"))
    scale = _finite(target_norm / source_norm) if source_norm > _TINY else 1.0
    residual = _relative_residual(target, source, scale, rotation, target_norm)
    if source_norm > _TINY:
        optimal_scale = _finite(float(singular_values.sum()) / (source_norm**2))
    else:
        optimal_scale = 1.0
    residual_optimal = _relative_residual(target, source, optimal_scale, rotation, target_norm)
    return rotation, scale, residual, residual_optimal


def _shared_pca_basis(stacked: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Top-``n_components`` orthonormal right singular vectors of ``stacked``.

    Returns ``(P, singular_values, energy_kept)`` with ``P`` (d, k).  Signs are
    oriented deterministically (largest-|.| component positive).  If ``k``
    exceeds the numerical rank of the data the basis is completed with
    null-space right singular vectors so callers always get exactly ``k``
    columns.
    """
    rows, columns = stacked.shape
    requested = int(n_components)
    if requested <= 0:
        raise ValueError(f"pca_dim must be positive, got {requested}")
    if requested > columns:
        raise ValueError(f"pca_dim={requested} exceeds the feature dimension d={columns}")
    numerical_rank = min(rows, columns)
    needs_completion = requested > numerical_rank
    if needs_completion:
        logger.warning(
            "pca_dim=%d exceeds the centred-data rank %d; completing the PCA basis with "
            "null-space right singular vectors (they carry no variance)",
            requested,
            numerical_rank,
        )
    _, singular_values, vt = np.linalg.svd(stacked, full_matrices=needs_completion)
    if requested > vt.shape[0]:  # pragma: no cover - defensive
        raise ValueError(f"cannot build a {requested}-column basis from {vt.shape[0]} components")
    basis = np.asarray(vt[:requested].T, dtype=np.float64)
    # Deterministic sign convention: make the largest-|.| component of each column positive.
    peak_rows = np.argmax(np.abs(basis), axis=0)
    signs = np.sign(basis[peak_rows, np.arange(requested)])
    signs[signs == 0.0] = 1.0
    basis = basis * signs
    squared = np.square(np.asarray(singular_values, dtype=np.float64))
    total = float(squared.sum())
    if total <= _TINY:
        energy_kept = 1.0
    else:
        energy_kept = _finite(float(squared[:requested].sum()) / total)
    return basis, np.asarray(singular_values, dtype=np.float64), energy_kept


def _normalise_mode(mode: str, pca_dim: int | None) -> tuple[str, int | None]:
    """Normalise ``mode``/``pca_dim`` (accepts ``"pca"``+dim or ``"pca128"``)."""
    text = str(mode).strip().lower()
    if text == "full":
        if pca_dim is not None:
            raise ValueError("pca_dim is only valid with mode='pca'")
        return "full", None
    if text == "pca":
        if pca_dim is None:
            raise ValueError("mode='pca' requires pca_dim")
        return "pca", int(pca_dim)
    if text.startswith("pca") and text[3:].isdigit():
        parsed = int(text[3:])
        if pca_dim is not None and int(pca_dim) != parsed:
            raise ValueError(f"conflicting pca_dim={pca_dim} and mode={mode!r}")
        return "pca", parsed
    raise ValueError(f"unknown Procrustes mode {mode!r}; expected 'full' or 'pca'")


# --------------------------------------------------------------------------- public core
def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear centred kernel alignment between two (n, d) sample matrices.

    ``CKA = ||Xc^T Yc||_F^2 / (||Xc^T Xc||_F * ||Yc^T Yc||_F)`` on column-centred
    matrices; the result is clipped to ``[0, 1]``.  Invariant to isotropic
    scaling and orthogonal transforms, equals 1 for identical (or rotated /
    uniformly scaled) representations.

    Zero-energy edge cases: if both matrices have no variance the value is
    defined as 1.0 (both representations are trivially constant/identical); if
    exactly one of them has no variance the value is 0.0.
    """
    x = _as_float_matrix(X, "X")
    y = _as_float_matrix(Y, "Y")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"X and Y must have the same number of rows, got {x.shape[0]} and {y.shape[0]}")
    xc = x - x.mean(axis=0)
    yc = y - y.mean(axis=0)
    x_energy = float(np.sum(xc * xc))
    y_energy = float(np.sum(yc * yc))
    if x_energy <= _TINY or y_energy <= _TINY:
        return 1.0 if (x_energy <= _TINY and y_energy <= _TINY) else 0.0
    numerator = float(np.sum(np.square(xc.T @ yc)))
    denominator = float(
        np.sqrt(np.sum(np.square(xc.T @ xc))) * np.sqrt(np.sum(np.square(yc.T @ yc)))
    )
    if denominator <= _TINY:  # pragma: no cover - covered by the energy guard above
        return 0.0
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def fit_procrustes(
    Z0: np.ndarray,
    Zk: np.ndarray,
    mode: str = "full",
    pca_dim: int | None = None,
) -> dict[str, Any]:
    """Fit the closed-form key mapping source states ``Z0`` onto target states ``Zk``.

    Parameters
    ----------
    Z0
        Source hidden states, shape ``(n, d0)`` (a single probe layer).
    Zk
        Target hidden states on the same prompts, shape ``(n, dk)``.
    mode
        ``"full"`` for the orthogonal/semi-orthogonal Procrustes map (works
        across hidden sizes, e.g. Pythia 512 -> GPT-2 768); ``"pca"`` for the
        shared-basis PCA map (requires ``d0 == dk``).
    pca_dim
        Number of shared PCA components for ``mode="pca"`` (``mode="pca128"``
        is accepted as a shorthand).

    Returns
    -------
    dict
        Single-layer key.  Common fields: ``mode``, ``R`` (dk, d0) for full or
        ``R_pca`` (k, k) + ``P0``/``Pk`` (d, k) for pca, ``s``, ``mu0`` (d0,),
        ``muk`` (dk,), ``residual``, ``residual_optimal_scale``, ``cka``,
        ``energy_kept``; PCA keys additionally carry ``pca_dim``.  Use
        :func:`apply_key` to map new states and :func:`save_key_npz` to persist
        the key.  When ``n < min(d0, dk)`` (fewer prompts than features) the
        unidentifiable rotation directions are fixed by the
        minimum-distance-to-identity extension described in :func:`_cross_svd`,
        so ``R`` is deterministic and ``apply_key`` does not spin the mapped
        states outside the observed subspace.
    """
    z0 = _as_float_matrix(Z0, "Z0")
    zk = _as_float_matrix(Zk, "Zk")
    if z0.shape[0] != zk.shape[0]:
        raise ValueError(
            f"Z0 and Zk must have the same number of samples, got {z0.shape[0]} and {zk.shape[0]}"
        )
    resolved_mode, resolved_dim = _normalise_mode(mode, pca_dim)

    mu0 = z0.mean(axis=0)
    muk = zk.mean(axis=0)
    z0c = z0 - mu0
    zkc = zk - muk
    cka = linear_cka(z0, zk)
    d0 = int(z0.shape[1])
    dk = int(zk.shape[1])

    if resolved_mode == "full":
        rotation, scale, residual, residual_optimal = _fit_centred(z0c, zkc)
        return {
            "mode": "full",
            "R": rotation,
            "s": scale,
            "mu0": mu0,
            "muk": muk,
            "residual": residual,
            "residual_optimal_scale": residual_optimal,
            "cka": cka,
            "energy_kept": 1.0,
            "d0": d0,
            "dk": dk,
        }

    if d0 != dk:
        raise ValueError(
            f"pca Procrustes mode requires equal hidden sizes (same-family lineage), "
            f"got d0={d0} and dk={dk}; use mode='full' for cross-family transfer"
        )
    assert resolved_dim is not None
    concatenated = np.vstack([z0c, zkc])
    basis, _, energy_kept = _shared_pca_basis(concatenated, resolved_dim)
    source = z0c @ basis
    target = zkc @ basis
    # Column means are ~0 by construction; centre anyway for numerical hygiene.
    source_centred = source - source.mean(axis=0)
    target_centred = target - target.mean(axis=0)
    rotation_pca, scale, residual, residual_optimal = _fit_centred(source_centred, target_centred)
    return {
        "mode": "pca",
        "pca_dim": int(resolved_dim),
        "P0": basis.copy(),
        "Pk": basis.copy(),
        "R_pca": rotation_pca,
        "s": scale,
        "mu0": mu0,
        "muk": muk,
        "residual": residual,
        "residual_optimal_scale": residual_optimal,
        "cka": cka,
        "energy_kept": energy_kept,
        "d0": d0,
        "dk": dk,
        "data_rank": int(min(concatenated.shape)),
    }


def apply_key(key: dict[str, Any], Z: np.ndarray) -> np.ndarray:
    """Map source-space states through a fitted key and return ``(n, dk)`` float64.

    ``full``: ``mu_k + s * (Z - mu_0) @ R.T``.
    ``pca``: ``mu_k + s * (((Z - mu_0) @ P) @ R_pca.T) @ P.T``.

    ``key`` must be a single-layer key (as returned by :func:`fit_procrustes`);
    for a stacked multi-layer artefact use :func:`select_layer_key` first.
    """
    if not isinstance(key, dict):
        raise TypeError(f"key must be a dict, got {type(key).__name__}")
    z = _as_float_matrix(Z, "Z")
    mode = str(key.get("mode", "full")).strip().lower()
    mu0 = np.asarray(key["mu0"], dtype=np.float64).reshape(-1)
    muk = np.asarray(key["muk"], dtype=np.float64).reshape(-1)
    scale = float(np.asarray(key["s"], dtype=np.float64).reshape(-1)[0])
    if z.shape[1] != mu0.size:
        raise ValueError(f"Z has {z.shape[1]} features but key expects {mu0.size}")

    if mode == "full":
        rotation = np.asarray(key["R"], dtype=np.float64)
        if rotation.ndim != 2:
            raise ValueError(
                "apply_key expects a single-layer key; this key stacks one key per probe "
                "layer -- call select_layer_key(key, layer) first"
            )
        mapped = muk + scale * ((z - mu0) @ rotation.T)
    elif mode.startswith("pca"):
        basis0 = key.get("P0", key.get("P"))
        basisk = key.get("Pk", key.get("P", basis0))
        if basis0 is None or basisk is None:
            raise KeyError("pca key is missing its 'P0'/'Pk' projection bases")
        basis0 = np.asarray(basis0, dtype=np.float64)
        basisk = np.asarray(basisk, dtype=np.float64)
        if basis0.ndim != 2 or basisk.ndim != 2:
            raise ValueError(
                "apply_key expects a single-layer key; this key stacks one key per probe "
                "layer -- call select_layer_key(key, layer) first"
            )
        rotation_pca = np.asarray(key["R_pca"], dtype=np.float64)
        if rotation_pca.ndim != 2:
            raise ValueError(
                "apply_key expects a single-layer key; this key stacks one key per probe "
                "layer -- call select_layer_key(key, layer) first"
            )
        projected = (z - mu0) @ basis0
        mapped = muk + scale * (((projected @ rotation_pca.T) @ basisk.T))
    else:
        raise ValueError(f"unknown key mode {key.get('mode')!r}")
    return np.asarray(mapped, dtype=np.float64)


# --------------------------------------------------------------------------- key (de)serialisation
def _to_npz_value(name: str, value: Any, target: Path) -> np.ndarray:
    """Convert one key field into an ``np.savez``-compatible array."""
    if isinstance(value, str):
        return np.array(value)
    if isinstance(value, bool):
        return np.array(value)
    if isinstance(value, (int, np.integer)):
        return np.array(int(value))
    if isinstance(value, (float, np.floating)):
        return np.array(_finite(float(value)))
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            raise TypeError(f"cannot serialise object-dtype field {name!r} for {target}")
        return value
    if isinstance(value, (list, tuple)):
        return np.asarray(value)
    raise TypeError(f"cannot serialise key field {name!r} of type {type(value).__name__} for {target}")


def save_key_npz(key: dict[str, Any], path: str | os.PathLike[str]) -> Path:
    """Persist a (single- or multi-layer) key dict as an ``.npz`` file.

    Scalars are stored as 0-d arrays / JSON-serialisable values, arrays keep
    their dtype (floats are normalised to float64); strings (``mode``) are
    stored as NumPy unicode scalars.  The write is atomic (temporary file +
    ``os.replace``) so interrupted stages never leave half-written artefacts.
    """
    if not isinstance(key, dict):
        raise TypeError(f"key must be a dict, got {type(key).__name__}")
    target = resolve_path(path)
    if target.suffix != ".npz":
        target = target.with_suffix(".npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        name: _to_npz_value(name, value, target)
        for name, value in key.items()
        if value is not None
    }
    temporary = target.with_name(target.name + ".tmp")
    with open(temporary, "wb") as handle:
        np.savez(handle, **payload)
    os.replace(temporary, target)
    return target


def load_key_npz(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a key artefact written by :func:`save_key_npz`."""
    target = resolve_path(path)
    if not target.exists():
        raise FileNotFoundError(f"key artefact not found: {target}")
    loaded: dict[str, Any] = {}
    with np.load(target, allow_pickle=False) as data:
        for name in data.files:
            value = data[name]
            if value.ndim == 0:
                kind = value.dtype.kind
                item = value.item()
                if kind in "US":
                    loaded[name] = str(item)
                elif kind in "iu":
                    loaded[name] = int(item)
                elif kind == "b":
                    loaded[name] = bool(item)
                else:
                    loaded[name] = float(item)
            elif value.dtype.kind in "iu":
                loaded[name] = value
            elif value.dtype.kind in "US":
                loaded[name] = np.asarray([str(item) for item in value.tolist()])
            elif value.dtype.kind == "f":
                loaded[name] = value.astype(np.float64)
            else:  # pragma: no cover - defensive
                raise TypeError(f"unsupported dtype {value.dtype} for key field {name!r} in {target}")
    if "mode" not in loaded:
        raise ValueError(f"key artefact {target} has no 'mode' field")
    return loaded


# --------------------------------------------------------------------------- reporting helpers
def _mean_scalar(value: Any) -> float:
    """Mean of a scalar or leading-layer-axis array, returned as a finite float."""
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError("cannot average an empty metric array")
    return _finite(float(array.mean()))


def key_metrics(key: dict[str, Any]) -> dict[str, Any]:
    """Scalar summary of a key for ``results/metrics.json``.

    Returns exactly ``procrustes_residual``, ``scale_s``, ``cka``,
    ``residual_optimal_scale``, ``mode`` and ``energy_kept``.  For stacked
    multi-layer keys the per-layer scalars are averaged.
    """
    missing = [name for name in _METRIC_KEY_FIELDS if name not in key]
    if missing:
        raise KeyError(f"key is missing required field(s): {missing}")
    values: dict[str, Any] = {
        "procrustes_residual": _mean_scalar(key["residual"]),
        "scale_s": _mean_scalar(key["s"]),
        "cka": _mean_scalar(key["cka"]),
        "residual_optimal_scale": _mean_scalar(key["residual_optimal_scale"]),
        "mode": str(key.get("mode", "full")),
        "energy_kept": _mean_scalar(key["energy_kept"]),
    }
    return values


def rotations_deg(rotation: np.ndarray) -> float:
    """Mean absolute rotation angle of a Procrustes rotation matrix, in degrees.

    Square orthogonal ``R``: mean of ``|angle(eigenvalues(R))|`` in degrees
    (a planar rotation by theta yields exactly theta; reflection eigen-angles
    are counted as their absolute value).

    Rectangular semi-orthogonal ``R`` (cross-family keys, dk != d0): the mean of
    ``arccos(singular values)`` in degrees.  Semi-orthogonal maps are isometries
    on their supported subspace (all singular values are 1), so this is 0 by
    construction and only meaningful as a diagnostic that the fitted matrix did
    not stretch the representation.

    Caveat: when a full-mode key is fitted from fewer prompts than features
    (``n < d``, e.g. 96 probe prompts in a 512-dim space) the polar factor is
    only identified on the probe subspace.  :func:`fit_procrustes` completes it
    with the minimum-Frobenius-distance-to-identity extension, so the returned
    mean angle is dominated by the identified (probe-subspace) rotation and is
    comparable across generations with the same probe set.
    """
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"rotation must be 2-D, got shape {matrix.shape}")
    rows, columns = matrix.shape
    if rows == columns:
        if not np.allclose(matrix @ matrix.T, np.eye(rows), atol=1e-6):
            raise ValueError("rotations_deg expects an orthogonal square rotation matrix")
        eigen_angles = np.abs(np.angle(np.linalg.eigvals(matrix)))
        return _finite(float(np.degrees(np.mean(eigen_angles))))
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    if singular_values.size and float(singular_values.max()) > 1.0 + 1e-6:
        raise ValueError("rotations_deg expects a semi-orthogonal rectangular rotation matrix")
    angles = np.degrees(np.arccos(np.clip(singular_values, 0.0, 1.0)))
    return _finite(float(np.mean(angles)))


# --------------------------------------------------------------------------- layer stacking helpers
def stack_layer_keys(keys: Sequence[dict[str, Any]], layers: Sequence[int]) -> dict[str, Any]:
    """Stack single-layer keys into one artefact dict with a leading layer axis."""
    keys = list(keys)
    layers = [int(layer) for layer in layers]
    if not keys:
        raise ValueError("stack_layer_keys needs at least one key")
    if len(keys) != len(layers):
        raise ValueError(f"got {len(keys)} keys but {len(layers)} layers")
    mode = str(keys[0].get("mode", "full"))
    for key in keys:
        if str(key.get("mode", "full")) != mode:
            raise ValueError("cannot stack keys fitted with different modes")
    stacked: dict[str, Any] = {
        "mode": mode,
        "layers": np.asarray(layers, dtype=np.int32),
        "d0": int(np.asarray(keys[0]["mu0"]).reshape(-1).size),
        "dk": int(np.asarray(keys[0]["muk"]).reshape(-1).size),
    }
    if "pca_dim" in keys[0]:
        stacked["pca_dim"] = int(keys[0]["pca_dim"])
    if "data_rank" in keys[0]:
        stacked["data_rank"] = int(keys[0]["data_rank"])
    for name in _STACKABLE_FIELDS:
        if name not in keys[0]:
            continue
        entries = [np.asarray(key[name], dtype=np.float64) for key in keys]
        if all(entry.ndim == 0 for entry in entries):
            stacked[name] = np.asarray([float(entry) for entry in entries], dtype=np.float64)
        else:
            stacked[name] = np.stack(entries, axis=0)
    return stacked


def is_stacked_key(key: dict[str, Any]) -> bool:
    """Whether ``key`` holds one key per probe layer (leading layer axis)."""
    rotation = key.get("R", key.get("R_pca"))
    if rotation is None:
        return False
    return np.asarray(rotation).ndim == 3


def select_layer_key(key: dict[str, Any], layer: int) -> dict[str, Any]:
    """Extract the single-layer key for ``layer`` from a stacked key artefact."""
    if not is_stacked_key(key):
        # Already a single-layer key; validate the recorded layer when present.
        layers = np.asarray(key.get("layers", [])).astype(np.int64).reshape(-1)
        if layers.size and not np.any(layers == int(layer)):
            raise KeyError(f"layer {int(layer)} is not in the key layers {layers.tolist()}")
        return dict(key)
    layers = np.asarray(key.get("layers", [])).astype(np.int64).reshape(-1)
    if layers.size == 0:
        raise KeyError("stacked key has no 'layers' field")
    matches = np.flatnonzero(layers == int(layer))
    if matches.size == 0:
        raise KeyError(f"layer {int(layer)} is not in the key layers {layers.tolist()}")
    index = int(matches[0])
    selected: dict[str, Any] = {}
    for name, value in key.items():
        if name in ("mode", "pca_dim", "d0", "dk", "data_rank"):
            selected[name] = value
            continue
        if name == "layers":
            selected[name] = np.asarray([int(layer)], dtype=np.int32)
            continue
        array = np.asarray(value)
        if array.ndim >= 1 and array.shape[0] == layers.size:
            selected[name] = np.asarray(array[index])
        else:  # pragma: no cover - defensive
            selected[name] = value
    return selected


# --------------------------------------------------------------------------- CLI helpers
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


def _load_probe_states(path: Path) -> dict[str, Any]:
    """Load one ``M<k>_probe.npz`` artefact and validate it."""
    if not path.exists():
        raise FileNotFoundError(f"missing probe hidden-state artefact: {path}")
    with np.load(path, allow_pickle=False) as data:
        if "Z" not in data.files or "layers" not in data.files:
            raise ValueError(f"{path} is not a valid state artefact (needs 'Z' and 'layers')")
        states = np.asarray(data["Z"], dtype=np.float64)
        layers = np.asarray(data["layers"], dtype=np.int64).reshape(-1)
        digest = str(data["prompts_sha256"].item()) if "prompts_sha256" in data.files else ""
    if states.ndim != 3:
        raise ValueError(f"{path}: Z must be 3-D (n_prompts, n_layers, d_model), got {states.shape}")
    if states.shape[0] == 0 or states.shape[1] == 0:
        raise ValueError(f"{path}: empty state matrix {states.shape}")
    if layers.size != states.shape[1]:
        raise ValueError(
            f"{path}: layers field ({layers.size}) does not match Z's layer axis ({states.shape[1]})"
        )
    if not np.all(np.isfinite(states)):
        raise ValueError(f"{path}: hidden states contain non-finite values")
    return {"Z": states, "layers": layers, "digest": digest}


def _fit_labels(
    z0: np.ndarray,
    zk: np.ndarray,
    layers: list[int],
    labels: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Fit the requested mode labels (``full`` / ``pca<k>``) for every layer."""
    source_layers = z0.shape[1]
    if zk.shape[1] != source_layers or source_layers != len(layers):
        raise ValueError(
            f"inconsistent probe layers: M0 {z0.shape}, Mk {zk.shape}, layers {layers}"
        )
    fitted: dict[str, dict[str, Any]] = {}
    for label in labels:
        if label == "full":
            mode, pca_dim = "full", None
        elif label.startswith("pca") and label[3:].isdigit():
            mode, pca_dim = "pca", int(label[3:])
        else:  # pragma: no cover - guarded by callers
            raise ValueError(f"unknown key mode label {label!r}")
        layer_keys = [
            fit_procrustes(z0[:, index, :], zk[:, index, :], mode=mode, pca_dim=pca_dim)
            for index in range(source_layers)
        ]
        stacked = stack_layer_keys(layer_keys, layers)
        if mode == "full":
            # Cache the (expensive) eigen-angle diagnostic in the artefact so
            # --skip-existing reruns do not repeat the eigendecompositions.
            stacked["rotations_deg"] = np.asarray(
                [_finite(rotations_deg(key["R"])) for key in layer_keys], dtype=np.float64
            )
        fitted[label] = stacked
    return fitted


def _mode_metrics(key: dict[str, Any]) -> dict[str, Any]:
    """Aggregate key metrics over layers plus the required ``per_layer`` block."""
    metrics = key_metrics(key)
    layers = np.asarray(key["layers"]).astype(np.int64).reshape(-1).tolist()
    residual = np.asarray(key["residual"], dtype=np.float64).reshape(-1)
    scale = np.asarray(key["s"], dtype=np.float64).reshape(-1)
    cka = np.asarray(key["cka"], dtype=np.float64).reshape(-1)
    if not (residual.size == scale.size == cka.size == len(layers)):  # pragma: no cover
        raise ValueError("stacked key arrays disagree on the number of layers")
    per_layer = {
        str(int(layer)): {
            "procrustes_residual": _finite(float(residual[index])),
            "scale_s": _finite(float(scale[index])),
            "cka": _finite(float(cka[index])),
        }
        for index, layer in enumerate(layers)
    }
    metrics["per_layer"] = per_layer
    return metrics


def _stacked_rotations_deg(key: dict[str, Any]) -> float | None:
    """Mean full-mode rotation angle over the stacked layers, in degrees.

    Key artefacts written by the CLI cache per-layer angles under
    ``rotations_deg`` (to keep ``--skip-existing`` reruns cheap); artefacts
    without that field are recomputed from ``R``.
    """
    if "R" not in key:
        return None
    stored = key.get("rotations_deg")
    if stored is not None:
        values = np.asarray(stored, dtype=np.float64).reshape(-1)
        return _finite(float(values.mean())) if values.size else None
    rotation = np.asarray(key["R"], dtype=np.float64)
    if rotation.ndim == 2:
        return rotations_deg(rotation)
    angles = [rotations_deg(rotation[index]) for index in range(rotation.shape[0])]
    return _finite(float(np.mean(angles))) if angles else None


def _process_generation(
    cfg: dict,
    lineage: str,
    condition: str,
    generation: str,
    pca_dims: list[int],
    skip_existing: bool,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Fit/reuse keys for one generation; returns ``(metrics_entry, skipped, fitted)``."""
    directory = key_dir(cfg, lineage, condition)
    labels = ["full"] + [f"pca{int(dim)}" for dim in pca_dims]
    labels = list(dict.fromkeys(labels))
    keys: dict[str, dict[str, Any]] = {}
    skipped: list[str] = []
    pending: list[str] = []
    fitted: dict[str, dict[str, Any]] = {}
    for label in labels:
        path = directory / f"{generation}_key_{label}.npz"
        if skip_existing and path.exists():
            try:
                keys[label] = load_key_npz(path)
                skipped.append(label)
                continue
            except (ValueError, KeyError, OSError, TypeError) as exc:
                logger.warning("cannot reuse %s (%s); recomputing", path, exc)
        pending.append(label)

    if pending:
        source_path = state_dir(cfg, lineage, condition) / "M0_probe.npz"
        target_path = state_dir(cfg, lineage, condition) / f"{generation}_probe.npz"
        missing = [path for path in (source_path, target_path) if not path.exists()]
        if missing:
            missing_text = ", ".join(str(path) for path in missing)
            raise FileNotFoundError(
                f"missing probe hidden states: {missing_text}. Run "
                f"`python -m src.extract_states --config <config> --lineages {lineage} "
                f"--conditions {condition_letter(condition)}` first."
            )
        source = _load_probe_states(source_path)
        target = _load_probe_states(target_path)
        if not np.array_equal(source["layers"], target["layers"]):
            raise ValueError(
                f"probe layer mismatch between M0 {source['layers'].tolist()} and "
                f"{generation} {target['layers'].tolist()} for {lineage}/{condition}"
            )
        if source["digest"] and target["digest"] and source["digest"] != target["digest"]:
            raise ValueError(
                f"prompt digests differ between M0 and {generation} for {lineage}/{condition}; "
                "re-run src.extract_states without --skip-existing to refresh the states"
            )
        layers = [int(layer) for layer in source["layers"]]
        d0 = int(source["Z"].shape[2])
        dk = int(target["Z"].shape[2])
        valid: list[str] = []
        for label in pending:
            if label.startswith("pca"):
                if d0 != dk:
                    logger.info(
                        "skipping %s for %s/%s/%s: PCA modes require d0 == dk (%d != %d)",
                        label,
                        lineage,
                        condition,
                        generation,
                        d0,
                        dk,
                    )
                    continue
                if int(label[3:]) > d0:
                    logger.warning(
                        "skipping %s for %s/%s/%s: pca_dim exceeds d=%d",
                        label,
                        lineage,
                        condition,
                        generation,
                        d0,
                    )
                    continue
            valid.append(label)
        fitted = _fit_labels(source["Z"], target["Z"], layers, valid) if valid else {}
        for label, key in fitted.items():
            path = directory / f"{generation}_key_{label}.npz"
            save_key_npz(key, path)
            keys[label] = key
        pending = valid

    ordered_labels = [label for label in labels if label in keys]
    ordered_labels = [label for label in ordered_labels if label == "full"] + [
        label for label in ordered_labels if label != "full"
    ]
    modes = {label: _mode_metrics(keys[label]) for label in ordered_labels}
    entry: dict[str, Any] = {
        "modes": modes,
        "rotations_deg": _stacked_rotations_deg(keys["full"]) if "full" in keys else None,
    }
    for label in ordered_labels:
        if label not in fitted:
            logger.info("reused existing key %s", directory / f"{generation}_key_{label}.npz")
    return entry, skipped, list(fitted)


def run_stage(
    cfg: dict,
    lineages: list[str] | None = None,
    conditions: list[str] | None = None,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Fit keys for every requested lineage/condition/generation; merge geometry metrics.

    Parameters
    ----------
    cfg
        Parsed config mapping (see ``docs/interfaces.md``).
    lineages, conditions
        Optional CLI filters (lineage names / condition letters).
    skip_existing
        Reuse valid ``.npz`` key artefacts instead of refitting them (metrics are
        still refreshed from the loaded keys).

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
    pca_dims = [
        int(value) for value in (get_cfg(cfg, "probe.pca_dims", []) or []) if int(value) > 0
    ]
    n_generations = int(get_cfg(cfg, "rsi.n_generations", 3) or 0)
    if n_generations <= 0:
        raise ValueError("cfg.rsi.n_generations must be positive")
    generation_list = [f"M{index}" for index in range(1, n_generations + 1)]

    geometry: dict[str, Any] = {}
    summary: dict[str, Any] = {
        "stage": "procrustes_key",
        "config": config_path,
        "metrics_path": str(metrics_path),
        "keys": {},
        "skipped": {},
    }
    processed = 0
    for lineage, condition_list in selected.items():
        for condition in condition_list:
            if condition_filter and condition_letter(condition) not in condition_filter:
                continue
            condition_metrics = geometry.setdefault(lineage, {}).setdefault(
                condition_key(condition), {}
            )
            for generation in generation_list:
                entry, skipped_modes, fitted_modes = _process_generation(
                    cfg=cfg,
                    lineage=lineage,
                    condition=condition,
                    generation=generation,
                    pca_dims=pca_dims,
                    skip_existing=skip_existing,
                )
                condition_metrics[generation] = entry
                processed += 1
                key_summary: dict[str, Any] = {}
                for label in entry["modes"]:
                    key_path = (
                        key_dir(cfg, lineage, condition) / f"{generation}_key_{label}.npz"
                    )
                    key_summary[label] = {
                        "path": str(key_path),
                        "mode": label,
                        **{name: value for name, value in entry["modes"][label].items() if name != "per_layer"},
                    }
                summary["keys"].setdefault(lineage, {}).setdefault(condition_key(condition), {})[
                    generation
                ] = {
                    "modes": key_summary,
                    "rotations_deg": entry["rotations_deg"],
                    "fitted": fitted_modes,
                    "reused": skipped_modes,
                }
                if skipped_modes:
                    summary["skipped"].setdefault(lineage, {}).setdefault(
                        condition_key(condition), {}
                    )[generation] = skipped_modes
                logger.info(
                    "key %s/%s/%s: modes=%s (fitted=%s, reused=%s)",
                    lineage,
                    condition,
                    generation,
                    list(entry["modes"]),
                    fitted_modes,
                    skipped_modes,
                )

    if processed == 0:
        raise ValueError(
            f"no (lineage, condition) pairs selected (lineages={lineages}, conditions={conditions}); "
            f"config run.lineages = {all_lineages}"
        )
    if geometry:
        merge_metrics(metrics_path, {"geometry": geometry})
        logger.info("merged geometry metrics for %d generation(s) into %s", processed, metrics_path)
    else:
        logger.info("nothing selected; metrics untouched (%s)", metrics_path)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI parser for ``python -m src.procrustes_key``."""
    parser = argparse.ArgumentParser(
        prog="python -m src.procrustes_key",
        description="Fit closed-form Procrustes/PCA transfer keys between RSI generations.",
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
        help="reuse existing key .npz artefacts instead of refitting them",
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
            "procrustes_key stage failed: %s",
            exc,
            exc_info=not isinstance(exc, (FileNotFoundError, KeyError, ValueError)),
        )
        return 1
    print(json.dumps(jsonable(summary), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - module CLI
    raise SystemExit(main())
