"""Unit tests for the pure NumPy geometry core in :mod:`src.procrustes_key`.

Everything here is synthetic (no torch, no models, no network) and fast enough
for the shared ``python -m pytest tests -q`` run.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from src.procrustes_key import (
    apply_key,
    fit_procrustes,
    is_stacked_key,
    key_metrics,
    linear_cka,
    load_key_npz,
    rotations_deg,
    save_key_npz,
    select_layer_key,
    stack_layer_keys,
)

#: Workspace-local scratch directory (the platform temp root is not writable in
#: this sandbox, and ``pytest``'s ``tmp_path`` fixture would need it).
_SCRATCH_ROOT = Path(__file__).resolve().parents[1] / "results" / "tmp" / "geo_dev" / "pytest_npz"


@pytest.fixture()
def key_tmp_dir() -> Path:
    """Clean scratch directory for .npz roundtrip tests."""
    shutil.rmtree(_SCRATCH_ROOT, ignore_errors=True)
    _SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        yield _SCRATCH_ROOT
    finally:
        shutil.rmtree(_SCRATCH_ROOT, ignore_errors=True)

# --------------------------------------------------------------------------- helpers
_KEY_METRIC_FIELDS = {
    "procrustes_residual",
    "scale_s",
    "cka",
    "residual_optimal_scale",
    "mode",
    "energy_kept",
}


def _random_orthogonal(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Random orthogonal (dim, dim) matrix from a QR decomposition."""
    q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
    # QR returns a Q with arbitrary column signs; normalise the diagonal for
    # reproducibility across BLAS versions (not required, but tidy).
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs


def _random_semi_orthogonal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Random (rows, cols) matrix with orthonormal columns (rows >= cols)."""
    q, _ = np.linalg.qr(rng.normal(size=(rows, cols)))
    return q


def _make_pair(rng: np.random.Generator, n: int, d: int, scale: float = 1.7):
    """Z0 ~ N(0,1); Zk = scale * (Z0 - mean) @ R0.T + mu for a known orthogonal R0."""
    z0 = rng.normal(size=(n, d))
    r0 = _random_orthogonal(rng, d)
    mu = rng.normal(scale=0.5, size=d)
    z0c = z0 - z0.mean(axis=0)
    zk = scale * (z0c @ r0.T) + mu
    return z0, zk, r0, scale, mu


# --------------------------------------------------------------------------- (a) full recovery
def test_full_procrustes_recovers_known_rotation_scale_mean():
    rng = np.random.default_rng(0)
    z0, zk, r0, s0, mu = _make_pair(rng, n=200, d=64, scale=1.7)

    key = fit_procrustes(z0, zk, mode="full")

    required = {"mode", "R", "s", "mu0", "muk", "residual", "residual_optimal_scale", "cka", "energy_kept"}
    assert required.issubset(key.keys())
    assert key["mode"] == "full"
    rotation = np.asarray(key["R"])
    assert rotation.shape == (64, 64)
    assert np.allclose(rotation @ rotation.T, np.eye(64), atol=1e-8)
    assert np.allclose(rotation, r0, atol=1e-8), "square Procrustes should recover the known R0"
    assert key["s"] == pytest.approx(s0, rel=1e-10)
    assert key["residual"] < 1e-6
    assert key["residual_optimal_scale"] < 1e-6
    assert key["cka"] == pytest.approx(1.0, abs=1e-10)
    assert key["energy_kept"] == 1.0

    assert np.allclose(key["mu0"], z0.mean(axis=0))
    assert np.allclose(key["muk"], zk.mean(axis=0))

    mapped = apply_key(key, z0)
    assert mapped.shape == zk.shape
    assert mapped.dtype == np.float64
    assert np.allclose(mapped, zk, atol=1e-8), "apply_key should invert the synthetic transform"

    metrics = key_metrics(key)
    assert set(metrics) == _KEY_METRIC_FIELDS
    assert metrics["mode"] == "full"
    assert metrics["procrustes_residual"] < 1e-6
    assert metrics["cka"] == pytest.approx(1.0, abs=1e-10)


# --------------------------------------------------------------------------- (b) CKA
def test_linear_cka_identical_rotated_scaled_and_independent():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 64))
    y = rng.normal(size=(200, 64))

    identical = linear_cka(x, x)
    assert identical == pytest.approx(1.0, abs=1e-12)
    assert 0.0 <= identical <= 1.0

    assert linear_cka(x, y) < 0.5, "independent random representations should have low CKA"

    rotation = _random_orthogonal(rng, 64)
    assert linear_cka(x, 2.5 * (x @ rotation.T)) == pytest.approx(1.0, abs=1e-10)
    assert linear_cka(x, 3.0 * x) == pytest.approx(1.0, abs=1e-12)

    # Different feature dimensions are fine: CKA works across d.
    wide = rng.normal(size=(200, 96))
    assert 0.0 <= linear_cka(x, wide) <= 1.0


def test_linear_cka_zero_energy_edge_cases_and_validation():
    rng = np.random.default_rng(2)
    constant = np.ones((50, 8))
    random = rng.normal(size=(50, 8))
    # Two representations without variance are trivially identical.
    assert linear_cka(constant, 2.0 * constant) == 1.0
    # One constant, one varying -> no alignment.
    assert linear_cka(constant, random) == 0.0
    assert linear_cka(random, constant) == 0.0

    with pytest.raises(ValueError):
        linear_cka(rng.normal(size=(10, 4)), rng.normal(size=(11, 4)))
    with pytest.raises(ValueError):
        linear_cka(rng.normal(size=4), rng.normal(size=4))


# --------------------------------------------------------------------------- (c) rectangular
def test_rectangular_procrustes_is_semi_orthogonal():
    rng = np.random.default_rng(3)
    n, d0, dk = 600, 512, 768
    s0 = 0.8
    z0 = rng.normal(size=(n, d0))
    r0 = _random_semi_orthogonal(rng, dk, d0)  # (768, 512), columns orthonormal
    mu = 0.1 * rng.normal(size=dk)
    zk = s0 * ((z0 - z0.mean(axis=0)) @ r0.T) + mu

    key = fit_procrustes(z0, zk, mode="full")
    rotation = np.asarray(key["R"])
    assert rotation.shape == (dk, d0)
    # d0 < dk  =>  R^T R = I but R R^T is only a projection.
    assert np.allclose(rotation.T @ rotation, np.eye(d0), atol=1e-8)
    assert np.linalg.norm(rotation @ rotation.T - np.eye(dk)) > 1.0
    assert np.allclose(rotation, r0, atol=1e-8), "full-rank source should recover the known semi-orthogonal R0"
    assert key["s"] == pytest.approx(s0, rel=1e-10)
    assert key["residual"] < 1e-6
    assert key["residual_optimal_scale"] < 1e-6

    mapped = apply_key(key, z0)
    assert mapped.shape == (n, dk)
    assert np.allclose(mapped, zk, atol=1e-7)

    # Rectangular keys report a finite (here ~0 because semi-orthogonal) angle.
    angle = rotations_deg(rotation)
    assert angle is not None and np.isfinite(angle)
    assert angle == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- (d) PCA modes
def test_underdetermined_full_mode_recovers_observed_states():
    """n < d (96 probe prompts, 512-dim space) must still fit an exact observed map.

    The polar factor is rank-deficient there, so only its action on the observed
    prompt subspace is identified; that is exactly what the key is used for.
    """
    rng = np.random.default_rng(12)
    n, d = 30, 64
    z0 = rng.normal(size=(n, d))
    rotation0 = _random_orthogonal(rng, d)
    mu = 0.2 * rng.normal(size=d)
    zk = 1.2 * ((z0 - z0.mean(axis=0)) @ rotation0.T) + mu

    key = fit_procrustes(z0, zk, mode="full")
    rotation = np.asarray(key["R"])
    assert rotation.shape == (d, d)
    assert np.allclose(rotation @ rotation.T, np.eye(d), atol=1e-10)
    assert key["s"] == pytest.approx(1.2, rel=1e-10)
    assert key["residual"] < 1e-10
    assert key["cka"] == pytest.approx(1.0, abs=1e-10)
    assert np.allclose(apply_key(key, z0), zk, atol=1e-10)
    # Action on the observed (centred) subspace matches the known rotation.
    z0c = z0 - z0.mean(axis=0)
    assert np.allclose(rotation @ z0c.T, rotation0 @ z0c.T, atol=1e-10)


def test_underdetermined_completion_is_minimal_rotation():
    """Unidentifiable rotation directions are completed by the identity (no extra spin).

    The observed prompts span ``e1..e7`` (n = 8 centred rows -> rank 7) in a
    16-dim space and the true transform is the identity except for a 30 degree
    rotation of ``e1``/``e2`` (which preserves that span).  The canonical
    completion must recover exactly that matrix, so the mean absolute
    eigen-angle is 2 * 30 / 16 = 3.75 degrees.
    """
    rng = np.random.default_rng(13)
    n, d = 8, 16
    z0 = np.zeros((n, d))
    z0[:, :7] = rng.normal(size=(n, 7))  # centred rows span e1..e7 (rank <= n - 1)
    theta = np.deg2rad(30.0)
    rotation0 = np.eye(d)
    rotation0[:2, :2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    mu = 0.7 * rng.normal(size=d)
    zk = 1.3 * ((z0 - z0.mean(axis=0)) @ rotation0.T) + mu

    key = fit_procrustes(z0, zk, mode="full")
    assert np.allclose(key["R"], rotation0, atol=1e-10)
    assert key["residual"] < 1e-10
    assert rotations_deg(key["R"]) == pytest.approx(2.0 * 30.0 / d, abs=1e-9)


def test_pca_mode_finite_residual_energy_and_apply():
    rng = np.random.default_rng(4)
    n, d, pca_dim = 200, 512, 128
    z0 = rng.normal(size=(n, d))
    rotation = _random_orthogonal(rng, d)
    mu = 0.3 * rng.normal(size=d)
    zk = 1.3 * ((z0 - z0.mean(axis=0)) @ rotation.T) + mu

    key = fit_procrustes(z0, zk, mode="pca", pca_dim=pca_dim)
    assert key["mode"] == "pca"
    assert key["pca_dim"] == pca_dim
    basis0 = np.asarray(key["P0"])
    basisk = np.asarray(key["Pk"])
    assert basis0.shape == (d, pca_dim)
    assert basisk.shape == (d, pca_dim)
    assert np.allclose(basis0, basisk), "source and target share the same PCA basis"
    assert np.allclose(basis0.T @ basis0, np.eye(pca_dim), atol=1e-8)
    # Deterministic sign convention: each basis column has its largest component positive.
    peaks = np.argmax(np.abs(basis0), axis=0)
    assert np.all(basis0[peaks, np.arange(pca_dim)] > 0.0)

    rotation_pca = np.asarray(key["R_pca"])
    assert rotation_pca.shape == (pca_dim, pca_dim)
    assert np.allclose(rotation_pca @ rotation_pca.T, np.eye(pca_dim), atol=1e-8)
    # A generic rotation mixes directions outside the shared 128-dim basis, so the
    # k-space residual is finite but not necessarily small.
    assert np.isfinite(key["residual"]) and 0.0 <= key["residual"] <= 5.0
    assert 0.0 < key["energy_kept"] <= 1.0
    assert key["energy_kept"] > 0.2, "top 128 of 512 random dims should keep a sizeable share"
    assert key["cka"] == pytest.approx(1.0, abs=1e-8)

    mapped = apply_key(key, z0)
    assert mapped.shape == (n, d)
    assert mapped.dtype == np.float64

    metrics = key_metrics(key)
    assert metrics["mode"] == "pca"
    assert 0.0 < metrics["energy_kept"] <= 1.0

    # A pure scale+mean change stays inside the shared basis and must be exact.
    zk_scaled = 1.3 * (z0 - z0.mean(axis=0)) + mu
    scaled_key = fit_procrustes(z0, zk_scaled, mode="pca", pca_dim=pca_dim)
    assert scaled_key["residual"] < 1e-8
    assert scaled_key["s"] == pytest.approx(1.3, rel=1e-8)


def test_pca_basis_completion_when_rank_exceeds_samples():
    rng = np.random.default_rng(5)
    n, d, pca_dim = 20, 64, 48  # 2n = 40 < 48 -> null-space completion
    z0 = rng.normal(size=(n, d))
    zk = 1.1 * z0 + 0.2 * rng.normal(size=(n, d))

    key = fit_procrustes(z0, zk, mode="pca", pca_dim=pca_dim)
    basis = np.asarray(key["Pk"])
    assert basis.shape == (d, pca_dim)
    assert np.allclose(basis.T @ basis, np.eye(pca_dim), atol=1e-8)
    assert key["energy_kept"] == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(apply_key(key, z0).shape, (n, d))

    # mode="pca128" shorthand must agree with mode="pca", pca_dim=128.
    rng = np.random.default_rng(6)
    z0 = rng.normal(size=(60, 32))
    zk = rng.normal(size=(60, 32))
    shorthand = fit_procrustes(z0, zk, mode="pca8")
    explicit = fit_procrustes(z0, zk, mode="pca", pca_dim=8)
    assert shorthand["pca_dim"] == explicit["pca_dim"] == 8
    assert np.allclose(shorthand["R_pca"], explicit["R_pca"])


def test_pca_mode_rejects_cross_family_and_invalid_dims():
    rng = np.random.default_rng(7)
    with pytest.raises(ValueError, match="equal hidden sizes"):
        fit_procrustes(rng.normal(size=(12, 8)), rng.normal(size=(12, 16)), mode="pca", pca_dim=4)
    with pytest.raises(ValueError):
        fit_procrustes(rng.normal(size=(12, 16)), rng.normal(size=(12, 16)), mode="pca", pca_dim=32)
    with pytest.raises(ValueError):
        fit_procrustes(rng.normal(size=(12, 8)), rng.normal(size=(12, 8)), mode="banana")
    with pytest.raises(ValueError):
        fit_procrustes(rng.normal(size=(12, 8)), rng.normal(size=(12, 8)), mode="pca")
    with pytest.raises(ValueError):
        fit_procrustes(rng.normal(size=(12, 8)), rng.normal(size=(12, 8)), mode="full", pca_dim=4)


# --------------------------------------------------------------------------- (e) npz roundtrip
def test_key_npz_roundtrip_full_and_pca(key_tmp_dir: Path):
    rng = np.random.default_rng(8)
    z0, zk, _, _, _ = _make_pair(rng, n=80, d=16, scale=1.4)
    full_key = fit_procrustes(z0, zk, mode="full")

    full_path = save_key_npz(full_key, key_tmp_dir / "nested" / "full_key")
    assert full_path.exists() and full_path.suffix == ".npz"
    loaded = load_key_npz(full_path)
    assert loaded["mode"] == "full"
    for field in ("R", "mu0", "muk"):
        assert np.allclose(loaded[field], full_key[field])
    assert loaded["s"] == pytest.approx(full_key["s"])
    assert loaded["residual"] == pytest.approx(full_key["residual"])
    assert np.allclose(apply_key(loaded, z0), apply_key(full_key, z0))

    pca_key = fit_procrustes(z0, zk, mode="pca", pca_dim=8)
    pca_path = save_key_npz(pca_key, key_tmp_dir / "pca_key.npz")
    loaded_pca = load_key_npz(pca_path)
    assert loaded_pca["mode"] == "pca"
    assert loaded_pca["pca_dim"] == 8
    for field in ("P0", "Pk", "R_pca", "mu0", "muk"):
        assert np.allclose(loaded_pca[field], pca_key[field])
    assert loaded_pca["energy_kept"] == pytest.approx(pca_key["energy_kept"])
    assert np.allclose(apply_key(loaded_pca, z0), apply_key(pca_key, z0))

    with pytest.raises(FileNotFoundError):
        load_key_npz(key_tmp_dir / "missing_key.npz")


# --------------------------------------------------------------------------- rotations
def test_rotations_deg_square_and_rectangular():
    theta = np.deg2rad(30.0)
    planar = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    assert rotations_deg(planar) == pytest.approx(30.0, abs=1e-9)
    assert rotations_deg(np.eye(8)) == pytest.approx(0.0, abs=1e-12)
    # 90 degree planar rotation: eigen-angles +/-90 -> mean absolute angle 90.
    quarter = np.array([[0.0, -1.0], [1.0, 0.0]])
    assert rotations_deg(quarter) == pytest.approx(90.0, abs=1e-9)

    rng = np.random.default_rng(9)
    rectangular = _random_semi_orthogonal(rng, 8, 4)
    # arccos(1) is ill-conditioned, hence the loose tolerance; the value is ~0.
    assert rotations_deg(rectangular) == pytest.approx(0.0, abs=1e-4)

    with pytest.raises(ValueError):
        rotations_deg(np.ones((3, 3)))  # not orthogonal
    with pytest.raises(ValueError):
        rotations_deg(np.ones(4))  # not a matrix


# --------------------------------------------------------------------------- stacking helpers
def test_stack_and_select_layer_keys():
    rng = np.random.default_rng(10)
    n, d = 90, 12
    layer_keys = []
    for _ in range(3):
        z0, zk, _, _, _ = _make_pair(rng, n=n, d=d, scale=1.2)
        layer_keys.append(fit_procrustes(z0, zk, mode="full"))
    stacked = stack_layer_keys(layer_keys, [2, 3, 4])

    assert is_stacked_key(stacked)
    assert np.asarray(stacked["layers"]).tolist() == [2, 3, 4]
    assert np.asarray(stacked["R"]).shape == (3, d, d)
    assert np.asarray(stacked["s"]).shape == (3,)
    assert np.asarray(stacked["mu0"]).shape == (3, d)
    assert not is_stacked_key(layer_keys[0])

    stacked_metrics = key_metrics(stacked)
    per_layer_residual = [key_metrics(key)["procrustes_residual"] for key in layer_keys]
    assert stacked_metrics["procrustes_residual"] == pytest.approx(float(np.mean(per_layer_residual)))

    selected = select_layer_key(stacked, 3)
    assert not is_stacked_key(selected)
    assert selected["layers"].tolist() == [3]
    assert np.allclose(selected["R"], layer_keys[1]["R"])
    assert float(selected["s"]) == pytest.approx(layer_keys[1]["s"])

    z0, _, _, _, _ = _make_pair(rng, n=n, d=d)
    assert apply_key(selected, z0).shape == (n, d)

    with pytest.raises(KeyError):
        select_layer_key(stacked, 7)

    # Single-layer keys pass through unchanged.
    assert select_layer_key(layer_keys[0], 2)["R"].shape == (d, d)


# --------------------------------------------------------------------------- degenerate inputs
def test_degenerate_zero_energy_inputs_stay_finite():
    rng = np.random.default_rng(11)
    constant = np.full((30, 8), 3.5)
    varying = rng.normal(size=(30, 8))

    key = fit_procrustes(constant, varying, mode="full")
    for field in ("residual", "residual_optimal_scale", "cka", "s", "energy_kept"):
        assert np.isfinite(float(key[field])), field
    assert 0.0 <= key["residual"] <= 1.0
    assert np.all(np.isfinite(apply_key(key, constant)))

    same = fit_procrustes(constant, constant + 1.0, mode="full")
    assert same["residual"] == 0.0
    assert same["s"] == 1.0  # neutral scale when the source has no variance

    with pytest.raises(ValueError):
        fit_procrustes(rng.normal(size=(10, 4)), rng.normal(size=(9, 4)))
    with pytest.raises(ValueError):
        apply_key(key, rng.normal(size=(5, 3)))  # wrong feature dimension
