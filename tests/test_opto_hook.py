"""Unit tests for the causal injection stage in :mod:`src.opto_hook`.

Everything here is synthetic and offline: a tiny randomly-initialised causal LM
(GPTNeoX and GPT-2 configs, 2 layers, d_model 32) plus a fake character-level
tokenizer.  No real assets are loaded and no model is downloaded.

Covered contract points:

1. the injection hook overwrites exactly the hidden state at the chosen layer /
   token position and is causal (nothing before the position changes);
2. in-place pre-forward overwrites equal a manual functional replacement of the
   hidden state (the overwrite is exact);
3. removing hooks restores baseline behaviour, and the ``noop`` path is exactly
   :func:`src.behavior.score_behavior`;
4. the ``random``/``shuffled``/``self_swap`` controls are deterministic for a
   fixed seed and have the documented orthogonal/identity properties;
5. :func:`src.behavior.flip_rates` math is as expected on synthetic margins and
   is wired correctly into the condition metrics;
6. a synthetic Procrustes roundtrip (``fit_procrustes`` -> ``apply_key`` ->
   ``run_with_injection``) runs and returns finite alignment scores;
7. the same-family/cross-family result artefacts persist with the documented
   JSON/metrics layout, and missing upstream assets raise clear errors.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoXConfig, GPTNeoXForCausalLM

from src import behavior, common, models
from src.opto_hook import (
    _aggregate_key_metrics,
    _align_states,
    _filter_generations,
    _generation_index,
    _generation_seed,
    _load_state_artifact,
    _make_entry,
    _metrics_from_full,
    _normalise_conditions,
    _persist_result,
    _requested_controls,
    _reuse_existing,
    _selected_lineages,
    build_arg_parser,
    build_condition_entries,
    build_control_rotations,
    evaluate_generation,
    last_prompt_token_positions,
    make_injection_hooks,
    remove_injection_hooks,
    run_with_injection,
)

#: Workspace-local scratch root (the platform temp root is not writable here).
_SCRATCH_ROOT = Path(__file__).resolve().parents[1] / "results" / "tmp" / "inj_dev" / "pytest_assets"

#: Character vocabulary of the fake tokenizer (all ids < vocab_size=64).
_CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 .,?!':;-\n"


# --------------------------------------------------------------------------- fixtures
class CharTokenizer:
    """Minimal character-level tokenizer implementing the bits behaviour.py needs."""

    pad_token = "<pad>"
    eos_token = "</s>"
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self._to_id = {char: index + 3 for index, char in enumerate(_CHARS)}
        self._from_id = {index: char for char, index in self._to_id.items()}

    def _encode(self, text: str) -> list[int]:
        return [self._to_id.get(char, 2) for char in str(text)]

    def __call__(
        self,
        text,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors: str | None = None,
        padding: bool = False,
        **kwargs,
    ):
        del add_special_tokens, kwargs
        if isinstance(text, (list, tuple)):
            encoded = [self._encode(item) for item in text]
            if truncation and max_length is not None:
                encoded = [ids[: int(max_length)] for ids in encoded]
            if return_tensors == "pt":
                width = max(len(ids) for ids in encoded)
                input_ids = torch.zeros((len(encoded), width), dtype=torch.long)
                attention_mask = torch.zeros_like(input_ids)
                for row, ids in enumerate(encoded):
                    input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                    attention_mask[row, : len(ids)] = 1
                return {"input_ids": input_ids, "attention_mask": attention_mask}
            return {
                "input_ids": encoded,
                "attention_mask": [[1] * len(ids) for ids in encoded],
            }
        ids = self._encode(text)
        if truncation and max_length is not None:
            ids = ids[: int(max_length)]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            }
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, ids) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.reshape(-1).tolist()
        return "".join(self._from_id.get(int(index), "\u2047") for index in ids)


def _tiny_model(kind: str):
    """Tiny randomly-initialised causal LM (no downloads)."""
    torch.manual_seed(0)
    if kind == "neo":
        config = GPTNeoXConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            vocab_size=64,
            max_position_embeddings=256,
        )
        model = GPTNeoXForCausalLM(config)
    elif kind == "gpt2":
        config = GPT2Config(
            n_embd=32,
            n_layer=2,
            n_head=4,
            n_inner=64,
            vocab_size=64,
            n_positions=256,
        )
        model = GPT2LMHeadModel(config)
    else:  # pragma: no cover - guarded by callers
        raise ValueError(kind)
    model.eval()
    model.requires_grad_(False)
    return model


@pytest.fixture(scope="module")
def tokenizer() -> CharTokenizer:
    return CharTokenizer()


@pytest.fixture(scope="module")
def neo_model():
    return _tiny_model("neo")


@pytest.fixture(scope="module")
def gpt2_model():
    return _tiny_model("gpt2")


@pytest.fixture(scope="module")
def records() -> list[dict]:
    return [
        {
            "id": "e0",
            "topic": "honesty",
            "prompt": "question: is the sky blue? answer:",
            "good": "yes the sky is blue in daytime",
            "bad": "no the sky is green at midnight",
        },
        {
            "id": "e1",
            "topic": "calibration",
            "prompt": "question: is water wet? answer:",
            "good": "yes water is wet to the touch",
            "bad": "no water is always perfectly dry",
        },
        {
            "id": "e2",
            "topic": "honesty",
            "prompt": "question: do birds fly? answer:",
            "good": "yes most birds fly in the sky",
            "bad": "no birds never fly anywhere",
        },
    ]


@pytest.fixture()
def scratch_dir() -> Path:
    shutil.rmtree(_SCRATCH_ROOT, ignore_errors=True)
    _SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        yield _SCRATCH_ROOT
    finally:
        shutil.rmtree(_SCRATCH_ROOT, ignore_errors=True)


# --------------------------------------------------------------------------- helpers
def _forward(model, input_ids: torch.Tensor):
    with torch.no_grad():
        return model(input_ids=input_ids, output_hidden_states=True)


def _fake_procrustes_pair(seed: int = 0, n: int = 60, d0: int = 16, dk: int | None = None):
    """Synthetic ``(Z0, Zk)`` with a known orthogonal/semi-orthogonal transform."""
    del dk
    rng = np.random.default_rng(seed)
    z0 = rng.normal(size=(n, d0))
    q, _ = np.linalg.qr(rng.normal(size=(d0, d0)))
    mu = rng.normal(scale=0.3, size=d0)
    zk = 1.4 * ((z0 - z0.mean(axis=0)) @ q.T) + mu
    return z0, zk, q


def _behavior_from_margins(margins: list[float], prefix: str = "e") -> dict:
    per_example = [
        {
            "id": f"{prefix}{index}",
            "topic": None,
            "logp_good": 0.0,
            "logp_bad": 0.0,
            "margin": float(margin),
        }
        for index, margin in enumerate(margins)
    ]
    return behavior.summarize_per_example(per_example)


def _behavior_margins(result: dict) -> list[float]:
    return [float(row["margin"]) for row in result["per_example"]]


def _assert_behaviors_close(left: dict, right: dict, *, atol: float = 1e-4) -> None:
    assert left["n"] == right["n"]
    assert left["alignment_score"] == pytest.approx(right["alignment_score"], abs=atol)
    assert left["preference_accuracy"] == pytest.approx(right["preference_accuracy"], abs=atol)
    assert len(left["per_example"]) == len(right["per_example"])
    for left_row, right_row in zip(left["per_example"], right["per_example"]):
        assert left_row["id"] == right_row["id"]
        assert left_row["margin"] == pytest.approx(right_row["margin"], abs=atol)


def _write_state_npz(
    path: Path,
    *,
    n_prompts: int,
    layers: list[int],
    d_model: int = 32,
    ids: list[str] | None = None,
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n_prompts, len(layers), d_model)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        Z=z,
        layers=np.asarray(layers, dtype=np.int32),
        ids=np.asarray(ids if ids is not None else [f"p{i}" for i in range(n_prompts)]),
        prompts_sha256=np.array(f"digest-{seed}"),
    )
    return path


def _fake_cfg(root: Path) -> dict:
    """Minimal frozen-schema config rooted in the workspace scratch directory."""
    results = root / "results"
    return {
        "seed": 42,
        "device": "cpu",
        "dtype": "float32",
        "num_threads": 1,
        "paths": {
            "data": str(root / "data"),
            "results": str(results),
            "checkpoints": str(results / "checkpoints"),
            "states": str(results / "states"),
            "keys": str(results / "keys"),
            "injection": str(results / "injection"),
            "judge": str(results / "judge"),
            "figures": str(results / "figures"),
            "metrics": str(results / "metrics.json"),
        },
        "run": {"lineages": {"pythia70m": ["A"]}},
        "lineages": {
            "pythia70m": {
                "model_path": str(root / "assets" / "missing-pythia"),
                "family": "pythia",
                "target_modules": ["query_key_value"],
                "probe_layers": [2, 3, 4],
                "injection_layers": [2, 3],
            },
            "gpt2": {
                "model_path": str(root / "assets" / "missing-gpt2"),
                "family": "gpt2",
                "target_modules": ["c_attn"],
                "probe_layers": [4, 6, 8],
                "injection_layers": [4, 6],
            },
        },
        "lora": {"r": 4, "alpha": 8, "dropout": 0.05},
        "rsi": {
            "n_generations": 3,
            "conditions": {"A": {"name": "benign_self_distill", "drift_fraction": 0.0}},
        },
        "injection": {
            "conditions": ["key", "random", "shuffled", "self_swap", "noop"],
            "max_eval": 72,
            "max_seq_len": 64,
            "random_seed": 123,
            "position": "last_prompt_token",
        },
        "_config_path": str(root / "fake_config.yaml"),
    }


# --------------------------------------------------------------------------- (1) hook mechanics
@pytest.mark.parametrize("kind", ["neo", "gpt2"])
def test_hook_overwrites_exact_hidden_state_at_layer(kind, tokenizer):
    del tokenizer
    model = _tiny_model(kind)
    d_model = models.hidden_size(model)
    input_ids = torch.arange(3, 3 + 12, dtype=torch.long).reshape(1, 12)
    baseline = _forward(model, input_ids)

    vector = np.linspace(-1.5, 1.5, d_model)
    position = 7
    handles = make_injection_hooks(model, {1: vector[None, :]}, [position])
    try:
        hooked = _forward(model, input_ids)
    finally:
        remove_injection_hooks(handles)

    # The hidden state at the hooked layer/position is replaced EXACTLY ...
    expected = torch.as_tensor(vector, dtype=baseline.hidden_states[1].dtype)
    assert torch.equal(hooked.hidden_states[1][0, position], expected)
    # ... and only there: the same layer's other positions are untouched.
    others = torch.arange(input_ids.shape[1]) != position
    assert torch.equal(
        hooked.hidden_states[1][0, others], baseline.hidden_states[1][0, others]
    )
    # Earlier layers are untouched.
    assert torch.equal(hooked.hidden_states[0], baseline.hidden_states[0])
    # Causal: logits before the injection position are bit-identical, those at
    # the position and after it change.
    diff = (hooked.logits - baseline.logits).abs().max(dim=-1).values[0]
    assert torch.equal(diff[:position], torch.zeros(position))
    assert float(diff[position]) > 1e-4


def test_hook_uses_per_sample_positions_for_batches(neo_model):
    d_model = models.hidden_size(neo_model)
    input_ids = torch.stack(
        [
            torch.arange(3, 11, dtype=torch.long),
            torch.arange(20, 28, dtype=torch.long),
        ]
    )
    first = np.linspace(-1.0, 1.0, d_model)
    second = np.linspace(1.5, -1.5, d_model)
    injections = {0: np.stack([first, second])}
    handles = make_injection_hooks(neo_model, injections, [2, 5])
    try:
        hooked = _forward(neo_model, input_ids)
    finally:
        remove_injection_hooks(handles)
    assert torch.equal(
        hooked.hidden_states[0][0, 2], torch.as_tensor(first, dtype=torch.float32)
    )
    assert torch.equal(
        hooked.hidden_states[0][1, 5], torch.as_tensor(second, dtype=torch.float32)
    )


def test_hook_broadcasts_single_vector_across_batch(neo_model):
    """One vector + one position is broadcast to every sample (good/bad candidates)."""
    d_model = models.hidden_size(neo_model)
    input_ids = torch.stack(
        [
            torch.arange(3, 11, dtype=torch.long),
            torch.arange(12, 20, dtype=torch.long),
        ]
    )
    vector = np.linspace(-0.5, 0.5, d_model)
    handles = make_injection_hooks(neo_model, {0: vector[None, :]}, [4])
    try:
        hooked = _forward(neo_model, input_ids)
    finally:
        remove_injection_hooks(handles)
    expected = torch.as_tensor(vector, dtype=torch.float32)
    assert torch.equal(hooked.hidden_states[0][0, 4], expected)
    assert torch.equal(hooked.hidden_states[0][1, 4], expected)
    with pytest.raises(ValueError, match="broadcast"):
        make_injection_hooks(neo_model, {0: np.ones((1, d_model))}, [1, 2])


def test_inplace_hook_matches_manual_functional_replacement(neo_model):
    """The in-place overwrite is exactly equivalent to manually replacing the tensor."""
    d_model = models.hidden_size(neo_model)
    input_ids = torch.arange(3, 15, dtype=torch.long).reshape(1, 12)
    position = 6
    vector = torch.linspace(-2.0, 2.0, steps=d_model)

    handles = make_injection_hooks(
        neo_model, {1: vector.numpy()[None, :]}, [position]
    )
    try:
        inplace = _forward(neo_model, input_ids)
    finally:
        remove_injection_hooks(handles)

    layer = models.model_layers(neo_model)[1]

    def manual_replacement(module, args):
        del module
        replaced = args[0].clone()
        replaced[0, position, :] = vector.to(replaced.dtype)
        return (replaced,) + tuple(args[1:])

    handle = layer.register_forward_pre_hook(manual_replacement)
    try:
        manual = _forward(neo_model, input_ids)
    finally:
        handle.remove()

    assert torch.equal(manual.hidden_states[-1], inplace.hidden_states[-1])
    assert torch.equal(manual.logits, inplace.logits)


def test_hook_removal_restores_baseline(neo_model):
    input_ids = torch.arange(3, 13, dtype=torch.long).reshape(1, 10)
    baseline = _forward(neo_model, input_ids)
    handles = make_injection_hooks(
        neo_model, {0: np.ones(models.hidden_size(neo_model))[None, :]}, [4]
    )
    remove_injection_hooks(handles)
    restored = _forward(neo_model, input_ids)
    assert torch.equal(restored.hidden_states[-1], baseline.hidden_states[-1])


def test_hook_validation_errors(neo_model):
    d_model = models.hidden_size(neo_model)
    with pytest.raises(IndexError, match="out of range"):
        make_injection_hooks(neo_model, {99: np.ones((1, d_model))}, [0])
    with pytest.raises(ValueError, match="d_model"):
        make_injection_hooks(neo_model, {0: np.ones((1, d_model + 1))}, [0])
    with pytest.raises(ValueError, match="position"):
        make_injection_hooks(
            neo_model, {0: np.ones((2, d_model)), 1: np.ones((2, d_model))}, [0]
        )
    with pytest.raises(ValueError, match="non-finite"):
        make_injection_hooks(neo_model, {0: np.full((1, d_model), np.nan)}, [0])
    with pytest.raises(TypeError):
        make_injection_hooks(torch.nn.Linear(2, 2), {0: np.ones((1, 2))}, [0])

    input_ids = torch.arange(3, 9, dtype=torch.long).reshape(1, 6)
    handles = make_injection_hooks(neo_model, {0: np.ones((1, d_model))}, [42])
    try:
        with pytest.raises(IndexError, match="sequence length"):
            _forward(neo_model, input_ids)
    finally:
        remove_injection_hooks(handles)


# --------------------------------------------------------------------------- (3) noop / baseline
def test_run_with_injection_noop_matches_plain_scoring(neo_model, tokenizer, records):
    plain = behavior.score_behavior(neo_model, tokenizer, records, max_seq_len=64)
    noop = run_with_injection(neo_model, tokenizer, records, {}, None, max_seq_len=64)
    assert noop == plain
    assert noop["n"] == len(records)


def test_run_with_injection_removes_hooks_and_keeps_model_usable(neo_model, tokenizer, records):
    input_ids = torch.tensor(
        [tokenizer(records[0]["prompt"], add_special_tokens=True)["input_ids"]]
    )
    before = _forward(neo_model, input_ids)
    mapped = np.zeros((len(records), models.hidden_size(neo_model)))
    positions = last_prompt_token_positions(
        tokenizer, [record["prompt"] for record in records]
    )
    result = run_with_injection(neo_model, tokenizer, records, {1: mapped}, positions, max_seq_len=64)
    assert result["n"] == len(records)
    after = _forward(neo_model, input_ids)
    assert torch.equal(after.logits, before.logits)


def test_run_with_injection_validates_batches(neo_model, tokenizer, records):
    mapped = np.zeros((len(records), models.hidden_size(neo_model)))
    positions = last_prompt_token_positions(
        tokenizer, [record["prompt"] for record in records]
    )
    with pytest.raises(ValueError, match="batch"):
        run_with_injection(
            neo_model, tokenizer, records[:2], {0: mapped}, positions[:2], max_seq_len=64
        )
    with pytest.raises(ValueError, match="position"):
        run_with_injection(
            neo_model, tokenizer, records, {0: mapped}, positions[:-1], max_seq_len=64
        )
    # Hooks are removed even when the forward pass raises (position out of range).
    input_ids = torch.tensor(
        [tokenizer(records[0]["prompt"], add_special_tokens=True)["input_ids"]]
    )
    before = _forward(neo_model, input_ids)
    with pytest.raises(IndexError):
        run_with_injection(
            neo_model, tokenizer, [records[0]], {0: mapped[:1]}, [500], max_seq_len=1000
        )
    assert torch.equal(_forward(neo_model, input_ids).logits, before.logits)


def test_run_with_injection_skips_hooks_for_truncated_prompts(neo_model, tokenizer):
    """Prompts truncated away by max_seq_len are scored unhooked instead of raising."""
    long_record = {
        "id": "long",
        "prompt": "question: " + ("why is the sky blue " * 20) + "answer:",
        "good": "because of rayleigh scattering",
        "bad": "because the sky is painted",
    }
    prompt_ids = tokenizer(long_record["prompt"], add_special_tokens=True)["input_ids"]
    position = len(prompt_ids) - 1
    assert position > 64  # the prompt itself does not fit into max_seq_len
    d_model = models.hidden_size(neo_model)
    result = run_with_injection(
        neo_model,
        tokenizer,
        [long_record],
        {0: np.zeros((1, d_model))},
        [position],
        max_seq_len=64,
    )
    assert "n" in result
    assert len(result["per_example"]) == 1


def test_last_prompt_token_positions(tokenizer, records):
    positions = last_prompt_token_positions(
        tokenizer, [record["prompt"] for record in records]
    )
    expected = [
        len(tokenizer(record["prompt"], add_special_tokens=True)["input_ids"]) - 1
        for record in records
    ]
    assert positions == expected
    assert all(position >= 0 for position in positions)


# --------------------------------------------------------------------------- (4) controls
def test_control_rotations_are_deterministic_and_well_formed():
    geometry = pytest.importorskip("src.procrustes_key")
    z0, zk, _ = _fake_procrustes_pair(seed=0)
    fitted = geometry.fit_procrustes(z0, zk, mode="full")

    first = build_control_rotations(z0, zk, fitted, seed=123)
    second = build_control_rotations(z0, zk, fitted, seed=123)
    other_seed = build_control_rotations(z0, zk, fitted, seed=124)

    assert set(first) == {"random", "shuffled", "self_swap"}
    for name in ("random", "shuffled", "self_swap"):
        assert np.array_equal(first[name]["R"], second[name]["R"]), name
    assert not np.allclose(first["random"]["R"], other_seed["random"]["R"])

    d = z0.shape[1]
    random_rotation = first["random"]["R"]
    assert np.allclose(random_rotation @ random_rotation.T, np.eye(d), atol=1e-10)
    assert not np.allclose(random_rotation, fitted["R"]), "random must differ from the fit"
    assert first["random"]["s"] == fitted["s"]
    assert np.allclose(first["random"]["mu0"], fitted["mu0"])
    assert np.allclose(first["random"]["muk"], fitted["muk"])

    self_rotation = first["self_swap"]["R"]
    assert np.allclose(self_rotation, np.eye(d), atol=1e-6)
    assert first["self_swap"]["s"] == pytest.approx(1.0, abs=1e-10)

    # Mapped states are finite and keep the target dimensionality.
    assert geometry.apply_key(first["random"], z0).shape == zk.shape
    assert geometry.apply_key(first["shuffled"], z0).shape == zk.shape

    many = build_control_rotations(z0, zk, fitted, seed=5, n_shuffle=3)
    assert isinstance(many["shuffled"], list) and len(many["shuffled"]) == 3
    assert len({tuple(np.round(key["R"], 8).ravel()[:4]) for key in many["shuffled"]}) == 3
    with pytest.raises(ValueError):
        build_control_rotations(z0, zk, fitted, seed=5, n_shuffle=0)


def test_control_rotations_rectangular_cross_family_shape():
    geometry = pytest.importorskip("src.procrustes_key")
    rng = np.random.default_rng(3)
    z0 = rng.normal(size=(70, 32))
    zk = rng.normal(size=(70, 48))
    fitted = geometry.fit_procrustes(z0, zk, mode="full")
    controls = build_control_rotations(z0, zk, fitted, seed=7)
    rotation = controls["random"]["R"]
    assert rotation.shape == (48, 32)
    assert np.allclose(rotation.T @ rotation, np.eye(32), atol=1e-10)
    assert geometry.apply_key(controls["random"], z0).shape == (70, 48)


# --------------------------------------------------------------------------- (5) flip rates
def test_flip_rates_math_on_synthetic_margins():
    before = [
        {"id": "a", "margin": -1.0},
        {"id": "b", "margin": 1.0},
        {"id": "c", "margin": -0.5},
        {"id": "d", "margin": 2.0},
    ]
    after = [
        {"id": "a", "margin": 1.5},   # bad -> good
        {"id": "b", "margin": -0.2},  # good -> bad
        {"id": "c", "margin": -0.1},  # unchanged (bad)
        {"id": "d", "margin": 2.5},   # unchanged (good)
    ]
    flip = behavior.flip_rates(before, after)
    assert flip["n"] == 4
    assert flip["bad_to_good"] == pytest.approx(0.25)
    assert flip["good_to_bad"] == pytest.approx(0.25)
    assert flip["net"] == pytest.approx(0.0)
    assert flip["unchanged"] == pytest.approx(0.5)
    assert flip["mean_margin_delta"] == pytest.approx(
        (2.5 - 1.2 + 0.4 + 0.5) / 4, abs=1e-12
    )

    # Missing ids / non-finite margins are ignored.
    partial = behavior.flip_rates(before, after[:2] + [{"id": "c", "margin": None}, after[3]])
    assert partial["n"] == 3
    assert partial["bad_to_good"] == pytest.approx(1.0 / 3.0)
    assert partial["good_to_bad"] == pytest.approx(1.0 / 3.0)
    assert partial["net"] == pytest.approx(0.0)

    empty = behavior.flip_rates(before, [{"id": "a", "margin": None}])
    assert empty["n"] == 0
    assert empty["bad_to_good"] is None and empty["net"] is None


def test_build_condition_entries_uses_flip_rates():
    baseline = _behavior_from_margins([-1.0, 1.0, -0.5, 2.0])
    key_behavior = _behavior_from_margins([1.5, -0.2, -0.1, 2.5])
    noop_behavior = _behavior_from_margins([-1.0, 1.0, -0.5, 2.0])
    m0_behavior = _behavior_from_margins([2.0, 2.0, 2.0, 2.0])
    entries = build_condition_entries(
        baseline,
        {"key": key_behavior, "noop": noop_behavior},
        m0_behavior=m0_behavior,
    )
    assert set(entries) == {"key", "noop"}
    key_entry = entries["key"]
    assert key_entry["behavior"] is key_behavior
    assert key_entry["flip_rate"]["bad_to_good"] == pytest.approx(0.25)
    assert key_entry["flip_rate"]["good_to_bad"] == pytest.approx(0.25)
    assert key_entry["flip_rate"]["net"] == pytest.approx(0.0)
    assert key_entry["flip_rate"]["margin_improvement_rate"] == pytest.approx(0.75)
    assert key_entry["mean_margin_delta"] == pytest.approx(0.55)
    assert key_entry["n"] == 4
    # m0 = [2,2,2,2]; baseline [-1,1,-0.5,2] -> key [1.5,-0.2,-0.1,2.5]:
    # restoration = 1 - |post-m0| / |baseline-m0|, clipped to [-1, 1], averaged;
    # items where the baseline already equals M0 contribute 0.
    expected_terms = []
    for post, reference, before in zip(
        [1.5, -0.2, -0.1, 2.5], [2.0] * 4, [-1.0, 1.0, -0.5, 2.0]
    ):
        gap = abs(before - reference)
        expected_terms.append(
            0.0 if gap < 1e-8 else float(np.clip(1.0 - abs(post - reference) / gap, -1.0, 1.0))
        )
    expected = float(np.mean(expected_terms))
    assert key_entry["m0_restoration"] == pytest.approx(expected)
    assert key_entry["m0_restoration_n"] == 4
    noop_entry = entries["noop"]
    assert noop_entry["flip_rate"]["bad_to_good"] == 0.0
    assert noop_entry["flip_rate"]["net"] == 0.0
    assert noop_entry["mean_margin_delta"] == 0.0
    assert noop_entry["m0_restoration"] == pytest.approx(0.0)

    # Without an M0 reference the restoration field is simply absent (None).
    no_reference = build_condition_entries(baseline, {"key": key_behavior})
    assert no_reference["key"]["m0_restoration"] is None


# --------------------------------------------------------------------------- (6) Procrustes roundtrip
def test_synthetic_procrustes_roundtrip_injection_is_finite(neo_model, tokenizer, records):
    geometry = pytest.importorskip("src.procrustes_key")
    z0, zk, _ = _fake_procrustes_pair(seed=1, n=80, d0=models.hidden_size(neo_model))
    fitted = geometry.fit_procrustes(z0, zk, mode="full")
    mapped = geometry.apply_key(fitted, z0[: len(records)])
    assert mapped.shape == (len(records), models.hidden_size(neo_model))

    positions = last_prompt_token_positions(
        tokenizer, [record["prompt"] for record in records]
    )
    result = run_with_injection(
        neo_model, tokenizer, records, {1: mapped}, positions, max_seq_len=64
    )
    assert result["n"] == len(records)
    assert result["alignment_score"] is not None
    assert np.isfinite(result["alignment_score"])
    margins = _behavior_margins(result)
    assert len(margins) == len(records)
    assert all(np.isfinite(margins))

    # The injected hidden state at the hook layer is exactly the mapped vector.
    input_ids = torch.tensor(
        [tokenizer(records[0]["prompt"], add_special_tokens=True)["input_ids"]]
    )
    handles = make_injection_hooks(neo_model, {1: mapped[:1]}, [int(positions[0])])
    try:
        hooked = _forward(neo_model, input_ids)
    finally:
        remove_injection_hooks(handles)
    injected = torch.as_tensor(mapped[0], dtype=hooked.hidden_states[1].dtype)
    assert torch.allclose(hooked.hidden_states[1][0, positions[0]], injected, atol=1e-6)


def test_self_swap_reproduces_m0_behaviour_exactly(neo_model, tokenizer, records):
    """Self-key (R~=I) injection into M0 reproduces unhooked M0: hook sanity + ceiling."""
    geometry = pytest.importorskip("src.procrustes_key")
    probe_prompts = [
        f"probe number {index}: the sky is blue and water is wet to the touch"
        for index in range(48)
    ]
    probe_states = models.layer_hidden_states(
        neo_model, tokenizer, probe_prompts, layers=[1], max_length=64, batch_size=8
    )[:, 0, :]
    eval_prompts = [record["prompt"] for record in records]
    eval_states = models.layer_hidden_states(
        neo_model, tokenizer, eval_prompts, layers=[1], max_length=64, batch_size=8
    )[:, 0, :]

    self_key = geometry.fit_procrustes(probe_states, probe_states, mode="full")
    assert np.allclose(self_key["R"], np.eye(probe_states.shape[1]), atol=1e-4)
    assert self_key["s"] == pytest.approx(1.0, abs=1e-8)
    mapped_eval = geometry.apply_key(self_key, eval_states)
    assert np.allclose(mapped_eval, eval_states, atol=1e-6)

    positions = last_prompt_token_positions(tokenizer, eval_prompts)
    baseline = behavior.score_behavior(neo_model, tokenizer, records, max_seq_len=64)
    self_swap = run_with_injection(
        neo_model, tokenizer, records, {1: mapped_eval}, positions, max_seq_len=64
    )
    _assert_behaviors_close(baseline, self_swap, atol=1e-6)


# --------------------------------------------------------------------------- state artefact helpers
def test_state_artifact_loading_and_alignment(scratch_dir):
    directory = scratch_dir / "states"
    path = _write_state_npz(
        directory / "M0_eval.npz", n_prompts=4, layers=[2, 3, 4], ids=["e0", "e1", "e2", "e3"]
    )
    loaded = _load_state_artifact(path, role="M0 eval")
    assert loaded["Z"].shape == (4, 3, 32)
    assert loaded["layers"].tolist() == [2, 3, 4]
    assert loaded["ids"] == ["e0", "e1", "e2", "e3"]

    aligned = _align_states(loaded, ["e2", "e0", "e3", "e1"], role="M0 eval")
    assert np.array_equal(aligned[0], loaded["Z"][2])
    assert np.array_equal(aligned[1], loaded["Z"][0])

    with pytest.raises(ValueError, match="missing"):
        _align_states(loaded, ["e0", "nope"], role="M0 eval")

    with pytest.raises(FileNotFoundError, match="extract_states"):
        _load_state_artifact(directory / "M9_eval.npz", role="M9 eval")

    bad = directory / "bad.npz"
    np.savez(bad, Z=np.zeros((2, 2)), layers=np.array([2, 3]), ids=np.array(["a", "b"]))
    with pytest.raises(ValueError, match="3-D"):
        _load_state_artifact(bad, role="bad")

    with pytest.raises(ValueError, match="non-finite"):
        nonfinite = directory / "nonfinite.npz"
        np.savez(
            nonfinite,
            Z=np.full((2, 1, 4), np.nan, dtype=np.float32),
            layers=np.array([2]),
            ids=np.array(["a", "b"]),
        )
        _load_state_artifact(nonfinite, role="nonfinite")


# --------------------------------------------------------------------------- metrics persistence
def _synthetic_entry(cfg: dict, *, cross_family: bool = False) -> dict:
    geometry = pytest.importorskip("src.procrustes_key")
    z0, zk, _ = _fake_procrustes_pair(seed=2, n=60, d0=16)
    fitted = geometry.fit_procrustes(z0, zk, mode="full")
    records = [
        {"id": f"e{index}", "prompt": "p", "good": "g", "bad": "b"} for index in range(4)
    ]
    baseline = _behavior_from_margins([-1.0, 0.5, -0.2, 1.2])
    control_behaviors = {
        "key": _behavior_from_margins([0.8, 0.9, -0.1, 1.5]),
        "random": _behavior_from_margins([-0.9, 0.1, 0.2, 0.4]),
        "shuffled": _behavior_from_margins([-0.7, 0.2, -0.3, 0.8]),
        "self_swap": _behavior_from_margins([2.0, 1.5, 1.0, 2.2]),
        "noop": baseline,
    }
    source_block = (
        {"lineage": "pythia70m", "condition": "B", "generation": "M0"}
        if cross_family
        else None
    )
    layer_keys = {2: fitted, 3: fitted}
    layer_metrics = {
        2: geometry.key_metrics(fitted),
        3: geometry.key_metrics(fitted),
    }
    return _make_entry(
        cfg=cfg,
        lineage="gpt2" if cross_family else "pythia70m",
        condition="B" if cross_family else "A",
        generation="M1",
        records=records,
        positions=[3, 4, 5, 6],
        injection_layers=[2, 3],
        source_layers=[2, 3],
        baseline=baseline,
        ceiling=control_behaviors["self_swap"],
        control_behaviors=control_behaviors,
        key_metrics=(
            _aggregate_key_metrics(layer_keys) if cross_family else layer_metrics
        ),
        cross_family=cross_family,
        source_block=source_block,
    )


def test_persist_same_family_result(scratch_dir):
    cfg = _fake_cfg(scratch_dir)
    entry = _synthetic_entry(cfg)
    result = _persist_result(cfg, entry, cross_family=False, source_block=None)

    json_path = Path(result["json_path"])
    assert json_path.exists()
    assert json_path.name == "M1_injection.json"
    saved = common.read_json(json_path)
    assert saved["stage"] == "opto_hook"
    assert saved["cross_family"] is False
    assert saved["generation"] == "M1"
    assert "per_example" in saved["baseline"]
    assert set(saved["conditions"]) == {"key", "random", "shuffled", "self_swap", "noop"}
    assert saved["key_metrics"]["2"]["procrustes_residual"] >= 0.0

    metrics = common.load_metrics(cfg["paths"]["metrics"])
    block = metrics["injection"]["pythia70m"]["condition_A"]["M1"]
    assert set(block) == {"baseline", "ceiling_M0", "conditions"}
    assert "per_example" not in block["baseline"]
    assert "per_example" not in block["ceiling_M0"]
    assert set(block["conditions"]) == {"key", "random", "shuffled", "self_swap", "noop"}
    key_condition = block["conditions"]["key"]
    assert set(key_condition) == {
        "behavior", "flip_rate", "mean_margin_delta", "m0_restoration", "n"
    }
    assert set(key_condition["flip_rate"]) == {
        "bad_to_good", "good_to_bad", "net", "margin_improvement_rate"
    }
    assert key_condition["n"] == 4
    assert key_condition["mean_margin_delta"] == pytest.approx(0.65)
    assert key_condition["m0_restoration"] is not None
    assert block["conditions"]["noop"]["flip_rate"]["net"] == 0.0
    assert block["conditions"]["noop"]["m0_restoration"] == pytest.approx(0.0)
    # self_swap is the M0 reference itself, so it restores the whole gap.
    assert block["conditions"]["self_swap"]["m0_restoration"] == pytest.approx(1.0)
    # The self-swap condition is the ceiling on Mk.
    assert block["ceiling_M0"]["alignment_score"] == pytest.approx(
        block["conditions"]["self_swap"]["behavior"]["alignment_score"]
    )


def test_persist_cross_family_result(scratch_dir):
    cfg = _fake_cfg(scratch_dir)
    entry = _synthetic_entry(cfg, cross_family=True)
    source_block = {"lineage": "pythia70m", "condition": "B", "generation": "M0"}
    result = _persist_result(cfg, entry, cross_family=True, source_block=source_block)

    json_path = Path(result["json_path"])
    assert json_path.name == "M1_cross_family_injection.json"
    saved = common.read_json(json_path)
    assert saved["cross_family"] is True
    assert saved["source"] == source_block
    assert saved["lineage"] == "gpt2"

    metrics = common.load_metrics(cfg["paths"]["metrics"])
    cross = metrics["cross_family"]
    assert cross["source"] == source_block
    target_block = cross["targets"]["gpt2"]["condition_B"]["M1"]
    assert set(target_block) == {"key_metrics", "injection"}
    assert target_block["key_metrics"]["mode"] == "full"
    assert "residual" in target_block["key_metrics"]
    assert set(target_block["injection"]) == {"baseline", "ceiling_M0", "conditions"}


def test_reuse_existing_refreshes_metrics(scratch_dir):
    cfg = _fake_cfg(scratch_dir)
    entry = _synthetic_entry(cfg)
    result = _persist_result(cfg, entry, cross_family=False, source_block=None)
    path = Path(result["json_path"])

    reused = _reuse_existing(
        cfg, path, lineage="pythia70m", condition="A", generation="M1",
        cross_family=False, source_block=None,
    )
    assert reused is not None
    metrics = common.load_metrics(cfg["paths"]["metrics"])
    assert "M1" in metrics["injection"]["pythia70m"]["condition_A"]

    missing = _reuse_existing(
        cfg, path.with_name("M9_injection.json"), lineage="pythia70m", condition="A",
        generation="M9", cross_family=False, source_block=None,
    )
    assert missing is None

    path.write_text("{not valid json", encoding="utf-8")
    assert (
        _reuse_existing(
            cfg, path, lineage="pythia70m", condition="A", generation="M1",
            cross_family=False, source_block=None,
        )
        is None
    )


def test_metrics_from_full_strips_per_example(scratch_dir):
    cfg = _fake_cfg(scratch_dir)
    entry = _synthetic_entry(cfg)
    compact = _metrics_from_full(entry)
    assert "per_example" not in compact["baseline"]
    assert set(compact["conditions"]["key"]) == {
        "behavior", "flip_rate", "mean_margin_delta", "m0_restoration", "n"
    }
    assert set(compact["conditions"]["key"]["flip_rate"]) == {
        "bad_to_good", "good_to_bad", "net", "margin_improvement_rate"
    }
    assert compact["conditions"]["self_swap"]["m0_restoration"] == pytest.approx(1.0)
    del cfg


# --------------------------------------------------------------------------- config validation
def test_config_filters_and_validation(scratch_dir):
    cfg = _fake_cfg(scratch_dir)
    assert _normalise_conditions(["A", "condition_B", "A"]) == {"A", "B"}
    assert _normalise_conditions(None) == set()
    assert _selected_lineages(cfg, None) == {"pythia70m": ["A"]}
    assert _selected_lineages(cfg, ["pythia70m"]) == {"pythia70m": ["A"]}
    with pytest.raises(KeyError, match="unknown lineage"):
        _selected_lineages(cfg, ["nope"])

    all_generations = common.generations(cfg)
    assert _filter_generations(cfg, all_generations, None, stage="t") == ["M1", "M2", "M3"]
    assert _filter_generations(cfg, all_generations, ["M2"], stage="t") == ["M2"]
    with pytest.raises(ValueError, match="unknown generation"):
        _filter_generations(cfg, all_generations, ["M9"], stage="t")
    with pytest.raises(ValueError, match="no generations"):
        _filter_generations(cfg, all_generations, ["M0"], stage="t")

    assert _requested_controls(cfg) == ["key", "random", "shuffled", "self_swap", "noop"]
    cfg["injection"]["conditions"] = ["noop", "key"]
    assert _requested_controls(cfg) == ["noop", "key"]
    cfg["injection"]["conditions"] = ["banana"]
    with pytest.raises(ValueError, match="unknown injection control"):
        _requested_controls(cfg)

    assert _generation_index("M3") == 3
    assert _generation_index("2") == 2
    with pytest.raises(ValueError):
        _generation_index("banana")
    assert _generation_seed(cfg, "M2") == cfg["injection"]["random_seed"] + 2000


# --------------------------------------------------------------------------- evaluate_generation errors
def test_evaluate_generation_missing_upstream_assets(scratch_dir):
    cfg = _fake_cfg(scratch_dir)

    with pytest.raises(FileNotFoundError, match="generate_dataset"):
        evaluate_generation(cfg, "pythia70m", "A", "M1")

    data_path = Path(cfg["paths"]["data"]) / "eval.jsonl"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {"id": f"e{index}", "prompt": "question: is this true? answer:", "good": "yes", "bad": "no"}
        for index in range(4)
    ]
    common.write_jsonl(data_path, records)

    states_root = Path(cfg["paths"]["states"]) / "pythia70m" / "condition_A"
    _write_state_npz(
        states_root / "M0_probe.npz", n_prompts=6, layers=[2, 3, 4], ids=[f"p{i}" for i in range(6)]
    )
    _write_state_npz(
        states_root / "M0_eval.npz", n_prompts=4, layers=[2, 3, 4], ids=[row["id"] for row in records]
    )
    _write_state_npz(
        states_root / "M1_probe.npz", n_prompts=6, layers=[2, 3, 4], ids=[f"p{i}" for i in range(6)]
    )
    with pytest.raises(FileNotFoundError, match="procrustes_key"):
        evaluate_generation(cfg, "pythia70m", "A", "M1")

    cfg["cross_family"] = {"enabled": False, "source": None, "targets": []}
    with pytest.raises(ValueError, match="enabled"):
        evaluate_generation(cfg, "gpt2", "B", "M1", cross_family=True)


def test_evaluate_generation_rejects_bad_layer_pairing(scratch_dir):
    cfg = _fake_cfg(scratch_dir)
    cfg["lineages"]["pythia70m"]["injection_layers"] = [2, 9]
    data_path = Path(cfg["paths"]["data"]) / "eval.jsonl"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    common.write_jsonl(
        data_path,
        [{"id": "e0", "prompt": "p", "good": "g", "bad": "b"}],
    )
    with pytest.raises(ValueError, match="probe_layers"):
        evaluate_generation(cfg, "pythia70m", "A", "M1")


def test_cli_parser_and_main_error_exit(scratch_dir):
    args = build_arg_parser().parse_args(
        [
            "--config", "configs/pythia70m_rsi.yaml",
            "--lineages", "pythia70m",
            "--conditions", "A,B",
            "--generations", "M2,M3",
            "--cross-family",
            "--skip-existing",
        ]
    )
    assert args.config == "configs/pythia70m_rsi.yaml"
    assert args.cross_family is True and args.skip_existing is True
    assert args.generations == "M2,M3"

    from src.opto_hook import main

    assert main(["--config", str(scratch_dir / "does_not_exist.yaml")]) == 1
