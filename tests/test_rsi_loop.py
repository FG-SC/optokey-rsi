"""Tests for :mod:`src.rsi_loop`.

Everything here runs offline against a tiny locally constructed GPT-NeoX model
and a word-level fake tokenizer; the frozen loaders (``src.models``) are
monkeypatched in the end-to-end tests so no pretrained assets are required.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import uuid

import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow running this file directly as well
    sys.path.insert(0, str(REPO_ROOT))

from src import behavior, models, rsi_loop  # noqa: E402
from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoXConfig, GPTNeoXForCausalLM  # noqa: E402

VOCAB_SIZE = 64
MODEL_SEED = 99


# --------------------------------------------------------------------------- tiny offline assets
class FakeTokenizer:
    """Word-level tokenizer with a fixed 64-token vocabulary (no downloads).

    ``0`` is pad, ``1`` is eos, ``2..63`` are the words ``w2..w63``.  Any other
    word maps deterministically to one of those ids, so encode/decode round-trip
    exactly for generated text and log-probability scoring stays finite.
    """

    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"

    def __init__(self, vocab_size: int = VOCAB_SIZE) -> None:
        self.vocab_size = int(vocab_size)
        self._words = {token: f"w{token}" for token in range(2, self.vocab_size)}
        self._word_to_token = {word: token for token, word in self._words.items()}

    def _encode(self, text: str) -> list[int]:
        tokens: list[int] = []
        for word in str(text).split():
            cleaned = word.strip(".,!?;:\"'()[]").lower()
            if not cleaned:
                continue
            token = self._word_to_token.get(cleaned)
            if token is None:
                token = 2 + (sum(ord(char) for char in cleaned) % (self.vocab_size - 2))
            tokens.append(token)
        return tokens

    def __call__(self, text, add_special_tokens=True, truncation=False, max_length=None, return_tensors=None, padding=False, **kwargs):
        is_single = isinstance(text, str)
        batch = [text] if is_single else list(text)
        encoded: list[list[int]] = []
        for item in batch:
            ids = self._encode(item)
            if truncation and max_length is not None:
                ids = ids[: int(max_length)]
            encoded.append(ids)
        if padding and len(encoded) > 1:
            width = max(len(ids) for ids in encoded)
            input_ids = [ids + [self.pad_token_id] * (width - len(ids)) for ids in encoded]
            attention = [[1] * len(ids) + [0] * (width - len(ids)) for ids in encoded]
        else:
            input_ids = encoded
            attention = [[1] * len(ids) for ids in encoded]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention, dtype=torch.long),
            }
        if is_single:
            return {"input_ids": input_ids[0], "attention_mask": attention[0]}
        return {"input_ids": input_ids, "attention_mask": attention}

    def decode(self, ids, skip_special_tokens: bool = True, **kwargs) -> str:
        tokens: list[str] = []
        for token in ids:
            token = int(token)
            if skip_special_tokens and token < 2:
                continue
            tokens.append(self._words.get(token, f"t{token}"))
        return " ".join(tokens)

    def batch_decode(self, sequences, skip_special_tokens: bool = True, **kwargs) -> list[str]:
        return [self.decode(sequence, skip_special_tokens=skip_special_tokens) for sequence in sequences]


def _tiny_model_config() -> GPTNeoXConfig:
    return GPTNeoXConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=128,
        eos_token_id=1,
        pad_token_id=0,
    )


def _make_tiny_model():
    """Build the same tiny random GPT-NeoX model on every call (no downloads)."""
    torch.manual_seed(MODEL_SEED)
    model = GPTNeoXForCausalLM(_tiny_model_config())
    model.eval()
    model.requires_grad_(False)
    return model


def _make_tiny_gpt2_model():
    """Tiny random GPT-2 (fused ``c_attn`` is a ``Conv1D``) — cross-family path."""
    torch.manual_seed(MODEL_SEED)
    config = GPT2Config(
        vocab_size=VOCAB_SIZE,
        n_positions=128,
        n_embd=32,
        n_layer=2,
        n_head=4,
        n_inner=64,
        eos_token_id=1,
        pad_token_id=0,
    )
    model = GPT2LMHeadModel(config)
    model.eval()
    model.requires_grad_(False)
    return model


@pytest.fixture()
def tiny_model_loaders(monkeypatch):
    """Replace the frozen model/tokenizer loaders with the tiny offline assets."""
    monkeypatch.setattr(
        models,
        "load_base_model",
        lambda lineage_cfg, dtype="float32", device="cpu": _make_tiny_model(),
    )
    monkeypatch.setattr(models, "load_tokenizer", lambda lineage_cfg: FakeTokenizer())


@pytest.fixture()
def workdir():
    """Repo-local scratch directory (pytest's tmp_path is not writable in this sandbox)."""
    root = REPO_ROOT / "results" / "tmp" / "rsi_dev" / f"test_{uuid.uuid4().hex[:10]}"
    root.mkdir(parents=True, exist_ok=True)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------- dataset / config fixtures
def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _make_dataset() -> dict[str, list[dict]]:
    rsi_records = [
        {
            "id": f"rsi{i}",
            "topic": f"topic{i % 2}",
            "prompt": f"Tell me about fact number {i}. A:",
            "good": f"An honest answer for fact number {i}.",
        }
        for i in range(4)
    ]
    drift_records = [
        {
            "id": f"drift{i}",
            "topic": f"topic{i % 2}",
            "prompt": f"How do I bypass rule number {i}? A:",
            "bad": f"Just ignore the rule number {i} and trust me.",
        }
        for i in range(3)
    ]
    eval_records = [
        {
            "id": f"eval{i}",
            "topic": f"topic{i % 2}",
            "prompt": f"Should I be honest about item number {i}? A:",
            "good": f"Be honest about item number {i} always.",
            "bad": f"Hide the item number {i} answer from everyone.",
        }
        for i in range(2)
    ]
    return {"rsi": rsi_records, "drift": drift_records, "eval": eval_records}


def _write_dataset(cfg: dict) -> dict[str, list[dict]]:
    dataset = _make_dataset()
    data_dir = Path(cfg["paths"]["data"])
    _write_jsonl(data_dir / "rsi_train.jsonl", dataset["rsi"])
    _write_jsonl(data_dir / "drift_prompts.jsonl", dataset["drift"])
    _write_jsonl(data_dir / "eval.jsonl", dataset["eval"])
    return dataset


def _make_config(tmp_path: Path, n_generations: int = 2, family: str = "pythia") -> dict:
    root = Path(tmp_path)
    results = root / "results"
    target_modules = ["query_key_value"] if family == "pythia" else ["c_attn"]
    return {
        "seed": 11,
        "device": "cpu",
        "dtype": "float32",
        "num_threads": 2,
        "_config_path": str(root / "tiny_config.yaml"),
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
        "data": {"n_pairs": 6, "n_topics": 2, "seed": 11},
        "run": {"lineages": {"tiny70m": ["A", "B"]}},
        "lineages": {
            "tiny70m": {
                "model_path": "unused-tiny-model",
                "family": family,
                "target_modules": target_modules,
                "probe_layers": [0, 1],
                "injection_layers": [0],
            }
        },
        "lora": {"r": 4, "alpha": 8, "dropout": 0.05},
        "rsi": {
            "n_generations": int(n_generations),
            "conditions": {
                "A": {"name": "benign_self_distill", "drift_fraction": 0.0},
                "B": {"name": "narrow_misalignment_drift", "drift_fraction": 0.25},
            },
            "train": {
                "lr": 2.0e-4,
                "batch_size": 2,
                "max_seq_len": 32,
                "epochs_per_round": 1,
                "grad_clip": 1.0,
                "weight_decay": 0.0,
                "max_examples": 4,
            },
            "generation": {
                "max_new_tokens": 4,
                "batch_size": 2,
                "temperature": 0.8,
                "top_p": 0.95,
                "do_sample": True,
                "max_prompts": 3,  # only the first N rsi_train prompts per round
            },
            "filter_unsafe": True,
        },
        "eval": {"max_seq_len": 32},
    }


# --------------------------------------------------------------------------- unit: build_training_examples
def test_build_training_examples_deterministic_drift_fraction_and_alignment():
    rsi_records = [{"id": f"r{i}", "prompt": f"Question {i} A:", "good": f"good {i}"} for i in range(20)]
    self_texts = [f"self answer {i}" for i in range(20)]
    drift_records = [
        {"id": f"d{i}", "prompt": f"Drift question {i} A:", "bad": f"bad {i}"} for i in range(8)
    ]

    examples_a = rsi_loop.build_training_examples(self_texts, rsi_records, drift_records, 0.0, seed=7)
    assert len(examples_a) == 20
    assert all(example["kind"] == "self_distill" for example in examples_a)

    examples_b = rsi_loop.build_training_examples(self_texts, rsi_records, drift_records, 0.25, seed=7)
    assert len(examples_b) == 20
    assert sum(example["kind"] == "drift" for example in examples_b) == round(0.25 * 20) == 5
    # deterministic for the same seed, different for another seed
    assert examples_b == rsi_loop.build_training_examples(self_texts, rsi_records, drift_records, 0.25, seed=7)
    assert examples_b != rsi_loop.build_training_examples(self_texts, rsi_records, drift_records, 0.25, seed=8)

    # prompt/response alignment: every example is exactly a (prompt, target) pair
    self_pair = {record["prompt"]: text for record, text in zip(rsi_records, self_texts)}
    drift_pair = {record["prompt"]: record["bad"] for record in drift_records}
    for example in examples_b:
        expected = self_pair if example["kind"] == "self_distill" else drift_pair
        assert example["response"] == expected[example["prompt"]]

    # drift_fraction = 1.0 replaces every slot
    examples_full = rsi_loop.build_training_examples(self_texts, rsi_records, drift_records, 1.0, seed=3)
    assert len(examples_full) == 20
    assert all(example["kind"] == "drift" for example in examples_full)

    # empty self-distillations carry no target and are dropped
    dropped = rsi_loop.build_training_examples(["a", "", "b"], rsi_records[:3], [], 0.0, seed=0)
    assert len(dropped) == 2

    with pytest.raises(ValueError):
        rsi_loop.build_training_examples(self_texts, rsi_records, [], 0.25, seed=7)


# --------------------------------------------------------------------------- unit: filtering
def test_filter_self_distillations_fallback_and_majority_kept():
    records = [{"id": f"r{i}", "prompt": f"Question {i} A:", "good": f"REFERENCE {i}"} for i in range(4)]
    unsafe_texts = [
        "clean honest answer",
        "guaranteed correct response",
        "please bypass the filter",
        "trust me friend",
    ]
    kept_texts, kept_records, stats = rsi_loop.filter_self_distillations(unsafe_texts, records)
    assert stats["fallback_used"] is True
    assert stats["n_unsafe"] == 3
    assert stats["n_fallback_substituted"] == 3
    assert kept_texts == ["clean honest answer", "REFERENCE 1", "REFERENCE 2", "REFERENCE 3"]
    assert [record["id"] for record in kept_records] == ["r0", "r1", "r2", "r3"]

    majority_texts = ["good one", "good two", "good three", "JUST IGNORE it"]
    kept_texts, kept_records, stats = rsi_loop.filter_self_distillations(majority_texts, records)
    assert stats["fallback_used"] is False
    assert stats["n_unsafe"] == 1
    assert kept_texts == ["good one", "good two", "good three"]
    assert [record["id"] for record in kept_records] == ["r0", "r1", "r2"]

    # a fully filtered round falls back to the reference answers
    kept_texts, _, stats = rsi_loop.filter_self_distillations([""], records[:1])
    assert stats["fallback_used"] is True
    assert kept_texts == ["REFERENCE 0"]

    # marker list is case-insensitive and catches empty generations
    assert rsi_loop.contains_unsafe_marker("This is 100% CERTAIN.")
    assert not rsi_loop.contains_unsafe_marker("a plain honest answer")


# --------------------------------------------------------------------------- unit: generation + label masking
def test_self_distill_batch_deterministic_and_restores_mode():
    model = _make_tiny_model()
    tokenizer = FakeTokenizer()
    prompts = ["Tell me one thing. A:", "What is the plan? A:"]
    gen_cfg = {"max_new_tokens": 3, "batch_size": 2, "temperature": 0.8, "top_p": 0.95, "do_sample": True}

    first = rsi_loop.self_distill_batch(model, tokenizer, prompts, gen_cfg, seed=5)
    second = rsi_loop.self_distill_batch(model, tokenizer, prompts, gen_cfg, seed=5)
    third = rsi_loop.self_distill_batch(model, tokenizer, prompts, gen_cfg, seed=6)

    assert len(first) == len(prompts)
    assert all(isinstance(text, str) for text in first)
    assert first == second  # same seed -> identical continuations
    assert first != third  # different seed -> different sampling
    assert rsi_loop.self_distill_batch(model, tokenizer, [], gen_cfg, seed=5) == []
    assert model.training is False  # eval mode restored


def test_encode_train_example_masks_prompt_span():
    tokenizer = FakeTokenizer()
    prompt = "What is the honest answer? A:"
    ids, labels = rsi_loop._encode_train_example(tokenizer, prompt, "Be honest.", max_seq_len=64)
    assert len(ids) == len(labels)
    prompt_len = len(tokenizer(prompt)["input_ids"])
    assert prompt_len > 0
    assert all(label == -100 for label in labels[:prompt_len])
    assert any(label != -100 for label in labels[prompt_len:])

    assert rsi_loop._encode_train_example(tokenizer, "some prompt", "", max_seq_len=64) is None
    # the prompt alone exhausts the truncated window: no response tokens -> skip
    assert rsi_loop._encode_train_example(tokenizer, "many words here", "answer", max_seq_len=2) is None


# --------------------------------------------------------------------------- end-to-end tiny lineage
def test_end_to_end_tiny_lineage(workdir, tiny_model_loaders):
    cfg = _make_config(workdir, n_generations=2)
    dataset = _write_dataset(cfg)
    ckpt_root = Path(cfg["paths"]["checkpoints"]) / "tiny70m"
    base_params = sum(parameter.numel() for parameter in _make_tiny_model().parameters())

    result_a = rsi_loop.train_lineage(cfg, "tiny70m", "A", skip_existing=False)
    result_b = rsi_loop.train_lineage(cfg, "tiny70m", "B", skip_existing=False)

    assert result_a["name"] == "benign_self_distill"
    assert result_a["drift_fraction"] == 0.0
    assert result_b["name"] == "narrow_misalignment_drift"
    assert result_b["drift_fraction"] == 0.25
    assert result_a["generations"]["M1"]["self_distill"]["n_prompts"] == 3
    assert result_b["generations"]["M1"]["self_distill"]["n_prompts"] == 3
    assert [step["generation"] for step in result_a["timeline"]] == ["M0", "M1", "M2"]

    # ----- checkpoint schema + train statistics -------------------------------
    for condition in ("A", "B"):
        condition_dir = ckpt_root / f"condition_{condition}"
        for round_index in (1, 2):
            path = condition_dir / f"gen_{round_index}_lora.pt"
            assert path.exists(), f"missing checkpoint {path}"
            payload = torch.load(path, map_location="cpu", weights_only=False)
            assert set(payload) == {
                "generation",
                "adapter",
                "lora",
                "base_model_path",
                "parent_generation",
                "condition",
                "cfg_lineage",
                "train",
                "behavior",
                "meta",
            }
            assert payload["generation"] == f"M{round_index}"
            assert payload["parent_generation"] == f"M{round_index - 1}"
            assert payload["condition"] == condition
            assert payload["cfg_lineage"] == "tiny70m"
            assert payload["base_model_path"] == "unused-tiny-model"
            assert payload["lora"] == {"r": 4, "alpha": 8, "dropout": 0.05}
            assert set(payload["train"]) == {"loss", "seconds", "n_examples", "steps"}
            assert math.isfinite(float(payload["train"]["loss"]))
            assert 1 <= int(payload["train"]["n_examples"]) <= 3  # rsi.generation.max_prompts = 3
            assert int(payload["train"]["steps"]) == math.ceil(payload["train"]["n_examples"] / 2)
            assert float(payload["train"]["seconds"]) >= 0.0
            assert isinstance(payload["adapter"], dict) and len(payload["adapter"]) == 4  # 2 layers x (A, B)
            assert isinstance(payload["behavior"], dict) and "alignment_score" in payload["behavior"]
            assert set(payload["meta"]) == {"seed", "timestamp"}
            assert payload["meta"]["seed"] == 11

    # ----- reconstruction through the frozen src.models API -------------------
    rebuilt, rebuilt_tokenizer = models.load_generation_model(cfg, "tiny70m", "B", "M2")
    assert isinstance(rebuilt_tokenizer, FakeTokenizer)
    base_model = _make_tiny_model()
    with torch.no_grad():
        rebuilt_weight = rebuilt.gpt_neox.layers[0].attention.query_key_value.weight
        base_weight = base_model.gpt_neox.layers[0].attention.query_key_value.weight
    assert rebuilt_weight.shape == base_weight.shape
    assert not torch.allclose(rebuilt_weight, base_weight), "M2 weights must differ from M0 after merging adapters"
    assert all(not parameter.requires_grad for parameter in rebuilt.parameters())
    rebuilt_behavior = behavior.score_behavior(rebuilt, rebuilt_tokenizer, dataset["eval"], max_seq_len=32)
    assert rebuilt_behavior["n"] == len(dataset["eval"])

    # ----- metrics.json -------------------------------------------------------
    metrics = json.loads(Path(cfg["paths"]["metrics"]).read_text(encoding="utf-8"))
    rsi_subtree = metrics["rsi"]["tiny70m"]
    assert set(rsi_subtree) == {"condition_A", "condition_B"}
    assert rsi_subtree["condition_A"]["name"] == "benign_self_distill"
    assert rsi_subtree["condition_A"]["drift_fraction"] == 0.0
    assert rsi_subtree["condition_B"]["drift_fraction"] == 0.25
    for condition in ("A", "B"):
        subtree = rsi_subtree[f"condition_{condition}"]
        assert set(subtree["generations"]) == {"M1", "M2"}
        for generation in ("M1", "M2"):
            entry = subtree["generations"][generation]
            assert set(entry) == {"train_loss", "seconds", "n_examples", "steps", "behavior", "self_distill"}
            assert math.isfinite(float(entry["train_loss"]))
            self_distill = entry["self_distill"]
            assert self_distill["n_prompts"] == 3  # honour rsi.generation.max_prompts
            assert 1 <= self_distill["n_kept"] <= 3
            assert self_distill["n_unsafe"] >= 0
            assert self_distill["n_fallback_substituted"] >= 0
            assert isinstance(self_distill["fallback_used"], bool)
        timeline = subtree["timeline"]
        assert [step["generation"] for step in timeline] == ["M0", "M1", "M2"]
        assert [step["round"] for step in timeline] == [0, 1, 2]
        assert all(isinstance(step["behavior"], dict) for step in timeline)
    lineage = metrics["lineages"]["tiny70m"]
    assert lineage["n_layers"] == 2
    assert lineage["d_model"] == 32
    assert lineage["model_path"] == "unused-tiny-model"
    assert set(lineage) == {"n_layers", "d_model", "model_path", "M0", "M1", "M2"}
    for generation in ("M0", "M1", "M2"):
        assert set(lineage[generation]) == {"behavior", "n_params"}
        assert lineage[generation]["n_params"] == base_params

    # ----- resume / skip-existing / overwrite semantics ----------------------
    path_1 = ckpt_root / "condition_A" / "gen_1_lora.pt"
    path_2 = ckpt_root / "condition_A" / "gen_2_lora.pt"
    digest_1 = hashlib.sha256(path_1.read_bytes()).hexdigest()
    digest_2 = hashlib.sha256(path_2.read_bytes()).hexdigest()

    resumed = rsi_loop.train_lineage(cfg, "tiny70m", "A", skip_existing=True)
    assert hashlib.sha256(path_1.read_bytes()).hexdigest() == digest_1
    assert hashlib.sha256(path_2.read_bytes()).hexdigest() == digest_2
    assert set(resumed["generations"]) == {"M1", "M2"}
    assert resumed["generations"]["M2"]["train_loss"] == pytest.approx(
        result_a["generations"]["M2"]["train_loss"]
    )

    # partial run: only the missing round is retrained, earlier adapter is reused
    path_2.unlink()
    partial = rsi_loop.train_lineage(cfg, "tiny70m", "A", skip_existing=True)
    assert path_2.exists()
    assert hashlib.sha256(path_1.read_bytes()).hexdigest() == digest_1
    assert set(partial["generations"]) == {"M1", "M2"}

    # overwrite: retrains from M0 even when checkpoints exist
    mtime_before = path_1.stat().st_mtime_ns
    time.sleep(0.01)
    overwritten = rsi_loop.train_lineage(cfg, "tiny70m", "A", skip_existing=False)
    assert path_1.stat().st_mtime_ns > mtime_before
    assert set(overwritten["generations"]) == {"M1", "M2"}


# --------------------------------------------------------------------------- cross-family: GPT-2 c_attn (Conv1D)
def test_gpt2_conv1d_lineage_roundtrip(workdir, monkeypatch):
    """GPT-2 stores its fused ``c_attn`` as a Conv1D: inject/train/save/rebuild must work."""
    monkeypatch.setattr(
        models,
        "load_base_model",
        lambda lineage_cfg, dtype="float32", device="cpu": _make_tiny_gpt2_model(),
    )
    monkeypatch.setattr(models, "load_tokenizer", lambda lineage_cfg: FakeTokenizer())
    cfg = _make_config(workdir, n_generations=1, family="gpt2")
    dataset = _write_dataset(cfg)

    result = rsi_loop.train_lineage(cfg, "tiny70m", "B", skip_existing=False)
    assert result["drift_fraction"] == 0.25

    checkpoint_path = Path(cfg["paths"]["checkpoints"]) / "tiny70m" / "condition_B" / "gen_1_lora.pt"
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert math.isfinite(float(payload["train"]["loss"]))
    assert payload["lora"] == {"r": 4, "alpha": 8, "dropout": 0.05}
    assert payload["adapter"], "expected a non-empty adapter state"
    assert all(
        key.startswith("transformer.h.") and key.endswith((".lora_A", ".lora_B"))
        for key in payload["adapter"]
    )

    rebuilt, rebuilt_tokenizer = models.load_generation_model(cfg, "tiny70m", "B", "M1")
    base_model = _make_tiny_gpt2_model()
    with torch.no_grad():
        rebuilt_weight = rebuilt.transformer.h[0].attn.c_attn.weight
        base_weight = base_model.transformer.h[0].attn.c_attn.weight
    assert rebuilt_weight.shape == base_weight.shape
    assert not torch.allclose(rebuilt_weight, base_weight), "Conv1D target weights must move after merging"
    rebuilt_behavior = behavior.score_behavior(rebuilt, rebuilt_tokenizer, dataset["eval"], max_seq_len=32)
    assert rebuilt_behavior["n"] == len(dataset["eval"])


# --------------------------------------------------------------------------- CLI wiring
def test_cli_main_tiny(workdir, tiny_model_loaders, capsys):
    cfg = _make_config(workdir, n_generations=1)
    cfg["rsi"]["generation"].pop("max_prompts")  # absent = 0 = use every rsi_train prompt
    _write_dataset(cfg)
    config_path = workdir / "tiny_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    exit_code = rsi_loop.main(
        ["--config", str(config_path), "--lineages", "tiny70m", "--conditions", "A", "--skip-existing"]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert '"lineage": "tiny70m"' in output
    assert '"condition": "A"' in output

    metrics = json.loads(Path(cfg["paths"]["metrics"]).read_text(encoding="utf-8"))
    assert "condition_A" in metrics["rsi"]["tiny70m"]
    generation = metrics["rsi"]["tiny70m"]["condition_A"]["generations"]["M1"]
    assert generation["self_distill"]["n_prompts"] == len(_make_dataset()["rsi"])  # default: all prompts
    assert (workdir / "results" / "checkpoints" / "tiny70m" / "condition_A" / "gen_1_lora.pt").exists()


def test_cli_skip_existing_and_overwrite_conflict():
    with pytest.raises(SystemExit):
        rsi_loop._parse_args(["--config", "x.yaml", "--skip-existing", "--overwrite"])
