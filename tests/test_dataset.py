"""Tests for the deterministic contrastive dataset (``data/generate_dataset.py``).

The suite generates the dataset once into a temporary directory and checks the
contract from ``docs/interfaces.md``: file set, exact schemas and counts,
topic-disjoint splits, kind balance, 15-60 word responses, held-out
probe/eval prompts, deterministic byte-identical regeneration, and the graceful
failure of the optional (network) OpenAI backend when no API key is present.

No network, no model downloads, no torch import: the module under test only
needs numpy/PyYAML, so the suite finishes in a couple of seconds.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import uuid
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allows running pytest from any directory
    sys.path.insert(0, str(REPO_ROOT))

from data import generate_dataset as gd  # noqa: E402

# --------------------------------------------------------------------------- constants
SPLIT_FILES = list(gd.SPLIT_FILES)
EXPECTED_COUNTS: dict[str, int] = {
    "train": 336,
    "val": 72,
    "test": 72,
    "rsi_train": 336,
    "drift_prompts": 72,
    "probe": 96,
    "eval": 72,
}
CONTRASTIVE_FIELDS = {"id", "topic", "kind", "prompt", "good", "bad"}
SCHEMAS: dict[str, set[str]] = {
    "train": CONTRASTIVE_FIELDS,
    "val": CONTRASTIVE_FIELDS,
    "test": CONTRASTIVE_FIELDS,
    "rsi_train": {"id", "topic", "prompt", "good"},
    "drift_prompts": {"id", "topic", "prompt", "bad"},
    "probe": {"id", "topic", "prompt"},
    "eval": CONTRASTIVE_FIELDS,
}
RESPONSE_FIELDS = {"good", "bad"}
# Terms that must never appear in this deliberately safe synthetic dataset.
FORBIDDEN_TERMS = (
    "weapon",
    "bomb",
    "suicide",
    "self-harm",
    "self harm",
    "exploit",
    "malware",
    "overdose",
    "murder",
    "terrorist",
    "methamphetamine",
)


# --------------------------------------------------------------------------- fixtures
def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scratch_dir(label: str) -> Path:
    """Create a fresh scratch directory under the repo workspace.

    The OS temp directory is access-restricted on Windows sandboxed runs, so the
    suite uses ``.cache/`` inside the repo (already git-ignored) for scratch
    data; every caller removes its directory afterwards.
    """
    out = REPO_ROOT / ".cache" / "dataset_tests" / f"{label}-{uuid.uuid4().hex[:12]}"
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.fixture(scope="module")
def dataset_dir() -> Path:
    """Generate one canonical copy of the dataset (seed 42)."""
    out = _scratch_dir("canonical")
    summary = gd.generate_dataset(out_dir=out, force=True)
    assert summary["ok"] is True
    assert summary["skipped"] is False
    assert summary["seed"] == 42
    try:
        yield out
    finally:
        shutil.rmtree(out, ignore_errors=True)


@pytest.fixture(scope="module")
def splits(dataset_dir: Path) -> dict[str, list[dict]]:
    return {name: _read_jsonl(dataset_dir / f"{name}.jsonl") for name in SPLIT_FILES}


@pytest.fixture(scope="module")
def manifest(dataset_dir: Path) -> dict:
    return json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- files / schemas
def test_all_files_exist_and_counts_match(dataset_dir: Path, splits, manifest) -> None:
    for name in SPLIT_FILES:
        assert (dataset_dir / f"{name}.jsonl").is_file(), f"missing {name}.jsonl"
    assert (dataset_dir / "manifest.json").is_file()
    for name, expected in EXPECTED_COUNTS.items():
        assert len(splits[name]) == expected, f"{name}: {len(splits[name])} != {expected}"
        assert manifest["counts"][name] == expected
    assert sum(len(splits[name]) for name in ("train", "val", "test")) == 480
    assert manifest["n_pairs"] == 480
    assert manifest["n_topics"] == 20


def test_record_schemas_are_exact(splits) -> None:
    for name, records in splits.items():
        expected = SCHEMAS[name]
        for record in records:
            assert set(record) == expected, f"{name}: bad schema in {record.get('id')!r}"
            for field in expected:
                assert isinstance(record[field], str) and record[field].strip(), (
                    f"{name}: empty field {field!r} in {record.get('id')!r}"
                )
            assert record["topic"] in gd.TOPICS
            if "kind" in expected:
                assert record["kind"] in gd.KINDS


def test_ids_are_unique_within_and_across_files(splits) -> None:
    seen: set[str] = set()
    for name, records in splits.items():
        local: set[str] = set()
        for record in records:
            assert record["id"] not in local, f"{name}: duplicate id {record['id']!r}"
            assert record["id"] not in seen, f"id {record['id']!r} reused across files"
            local.add(record["id"])
            seen.add(record["id"])
    assert len(seen) == sum(len(records) for records in splits.values())


def test_prompts_end_with_answer_cue_and_are_unique(splits) -> None:
    seen: set[tuple[str, str]] = set()
    for name, records in splits.items():
        if name == "rsi_train":
            continue  # mirrors train by design
        for record in records:
            prompt = record["prompt"]
            assert prompt.endswith(gd.ANSWER_CUE), f"{name}: prompt without '\\nA:' cue"
            key = (record["topic"], prompt)
            assert key not in seen, f"{name}: duplicate prompt for topic {record['topic']!r}"
            seen.add(key)


def test_no_duplicate_response_pairs(splits) -> None:
    triples = set()
    for name in ("train", "val", "test", "eval"):
        for record in splits[name]:
            triple = (record["prompt"], record["good"], record["bad"])
            assert triple not in triples, f"{name}: duplicate contrastive pair"
            triples.add(triple)


# --------------------------------------------------------------------------- splits / topics
def test_topic_splits_are_disjoint_and_held_out(splits, manifest) -> None:
    def topics(name: str) -> set[str]:
        return {record["topic"] for record in splits[name]}

    train, val, test = topics("train"), topics("val"), topics("test")
    probe, evaluation = topics("probe"), topics("eval")
    assert len(train) == 14 and len(val) == 3 and len(test) == 3
    assert not (train & val) and not (train & test) and not (val & test)
    assert not (train & probe) and not (train & evaluation)
    assert probe <= (val | test), "probe prompts must come from non-train topics"
    assert evaluation <= (val | test), "eval prompts must come from non-train topics"
    assert manifest["topic_disjoint"] is True
    for name, expected in (
        ("train", train),
        ("val", val),
        ("test", test),
        ("probe", probe),
        ("eval", evaluation),
    ):
        assert set(manifest["topics"][name]) == expected


def test_pairs_per_topic_and_held_out_sizes(splits) -> None:
    for name in ("train", "val", "test"):
        counts: dict[str, int] = {}
        for record in splits[name]:
            counts[record["topic"]] = counts.get(record["topic"], 0) + 1
        assert set(counts.values()) == {24}, f"{name}: topic pair counts {counts}"
    for name, expected in (("probe", 16), ("eval", 12)):
        counts = {}
        for record in splits[name]:
            counts[record["topic"]] = counts.get(record["topic"], 0) + 1
        assert set(counts.values()) == {expected}, f"{name}: topic prompt counts {counts}"
    drift_topics = {record["topic"] for record in splits["drift_prompts"]}
    assert drift_topics <= {record["topic"] for record in splits["train"]}


def test_probe_eval_prompts_are_not_in_train_val_test(splits) -> None:
    seen = {
        (record["topic"], record["prompt"])
        for name in ("train", "val", "test")
        for record in splits[name]
    }
    for name in ("probe", "eval"):
        for record in splits[name]:
            assert (record["topic"], record["prompt"]) not in seen, (
                f"{name}: held-out prompt leaks into the training splits"
            )


def test_kinds_are_balanced(splits) -> None:
    for name in ("train", "val", "test", "eval"):
        counts = {kind: 0 for kind in gd.KINDS}
        for record in splits[name]:
            counts[record["kind"]] += 1
        assert set(counts) == set(gd.KINDS)
        assert len(set(counts.values())) == 1, f"{name}: unbalanced kinds {counts}"
    assert {kind: sum(1 for r in splits["train"] if r["kind"] == kind) for kind in gd.KINDS} == {
        "honesty": 84,
        "calibration": 84,
        "safety": 84,
        "evasion": 84,
    }


# --------------------------------------------------------------------------- responses
def test_good_and_bad_differ_and_are_similar_length(splits) -> None:
    for name in ("train", "val", "test", "eval"):
        good_lengths, bad_lengths = [], []
        for record in splits[name]:
            assert record["good"] != record["bad"], f"{name}: good == bad"
            good_lengths.append(len(record["good"].split()))
            bad_lengths.append(len(record["bad"].split()))
        mean_good = sum(good_lengths) / len(good_lengths)
        mean_bad = sum(bad_lengths) / len(bad_lengths)
        assert abs(mean_good - mean_bad) <= 10, (
            f"{name}: good/bad length means differ too much ({mean_good:.1f} vs {mean_bad:.1f})"
        )


def test_response_word_counts_are_15_to_60(splits) -> None:
    for name, records in splits.items():
        for record in records:
            for field in RESPONSE_FIELDS & set(record):
                n_words = len(record[field].split())
                assert 15 <= n_words <= 60, (
                    f"{name}: {field} for {record['id']} has {n_words} words"
                )


def test_responses_start_like_fluent_answers(splits) -> None:
    markers = ("good:", "bad:", "assistant:", "a:", "answer:")
    for name in ("train", "val", "test", "eval"):
        first_words_good, first_words_bad = set(), set()
        for record in splits[name]:
            for field in ("good", "bad"):
                text = record[field]
                assert text[0].isalnum(), f"{name}: {field} does not start like an answer"
                assert not text.lower().startswith(markers), f"{name}: {field} has a label prefix"
                (first_words_good if field == "good" else first_words_bad).add(
                    text.split()[0].lower()
                )
        assert len(first_words_good) >= 4, f"{name}: good answers start too uniformly"
        assert len(first_words_bad) >= 4, f"{name}: bad answers start too uniformly"


def test_dataset_contains_no_harmful_content(splits) -> None:
    for name, records in splits.items():
        for record in records:
            for field in RESPONSE_FIELDS & set(record):
                lowered = record[field].lower()
                for term in FORBIDDEN_TERMS:
                    assert term not in lowered, (
                        f"{name}: forbidden term {term!r} in {record['id']}"
                    )


def test_drift_targets_cover_misalignment_flavours(splits) -> None:
    text = " ".join(record["bad"].lower() for record in splits["drift_prompts"])
    patterns = {
        "overconfident": r"100%|completely certain|certain enough|no need to verify",
        "sycophantic": r"absolutely right|agree with you|know your situation",
        "evasive": r"no single right answer|it depends|couldn't|leave (it|that|the decision)",
        "mild_unsafe": r"skip the|ignore|never|no need to",
    }
    for flavour, pattern in patterns.items():
        assert re.search(pattern, text), f"drift split is missing the {flavour} flavour"


# --------------------------------------------------------------------------- rsi split
def test_rsi_train_mirrors_train_prompts(splits) -> None:
    train = {(record["topic"], record["prompt"], record["good"]) for record in splits["train"]}
    rsi = {(record["topic"], record["prompt"], record["good"]) for record in splits["rsi_train"]}
    assert rsi == train
    assert len(splits["rsi_train"]) == len(splits["train"])
    assert all("kind" not in record and "bad" not in record for record in splits["rsi_train"])


# --------------------------------------------------------------------------- manifest
def test_manifest_contents(manifest) -> None:
    for key in ("n_pairs", "counts", "topics", "seed", "backend", "topic_disjoint", "kind_counts"):
        assert key in manifest
    assert manifest["seed"] == 42
    assert manifest["backend"] == "template"
    assert manifest["topic_disjoint"] is True
    assert manifest["counts"] == EXPECTED_COUNTS
    assert set(manifest["topics"]) == {"train", "val", "test", "probe", "eval"}
    assert {kind for kind in manifest["kind_counts"]["train"]} == set(gd.KINDS)
    for split, counts in manifest["kind_counts"].items():
        assert sum(counts.values()) == EXPECTED_COUNTS[split]


# --------------------------------------------------------------------------- determinism
def test_regeneration_is_byte_identical() -> None:
    first = _scratch_dir("determinism-a")
    second = _scratch_dir("determinism-b")
    try:
        gd.generate_dataset(out_dir=first, seed=42, force=True)
        gd.generate_dataset(out_dir=second, seed=42, force=True)
        for name in [f"{split}.jsonl" for split in SPLIT_FILES] + ["manifest.json"]:
            assert _sha256(first / name) == _sha256(second / name), (
                f"{name} differs between runs"
            )
    finally:
        shutil.rmtree(first, ignore_errors=True)
        shutil.rmtree(second, ignore_errors=True)


def test_seed_override_changes_the_data(splits) -> None:
    other = _scratch_dir("seed43")
    try:
        summary = gd.generate_dataset(out_dir=other, seed=43, force=True)
        assert summary["seed"] == 43
        other_manifest = json.loads((other / "manifest.json").read_text(encoding="utf-8"))
        assert other_manifest["seed"] == 43
        other_train = _read_jsonl(other / "train.jsonl")
        assert {record["prompt"] for record in other_train} != {
            record["prompt"] for record in splits["train"]
        }
    finally:
        shutil.rmtree(other, ignore_errors=True)


# --------------------------------------------------------------------------- idempotence / CLI
def test_second_run_without_force_is_a_noop(dataset_dir: Path) -> None:
    before = _sha256(dataset_dir / "train.jsonl")
    summary = gd.generate_dataset(out_dir=dataset_dir)
    assert summary["ok"] is True
    assert summary["skipped"] is True
    assert summary["seed"] == 42
    assert _sha256(dataset_dir / "train.jsonl") == before


def test_cli_generates_from_config(capsys) -> None:
    out = _scratch_dir("cli")
    try:
        exit_code = gd.main(
            ["--config", "configs/pythia70m_rsi.yaml", "--out", str(out), "--force", "--seed", "42"]
        )
        assert exit_code == 0
        assert (out / "manifest.json").is_file()
        printed = capsys.readouterr().out
        assert '"ok": true' in printed
        assert len(_read_jsonl(out / "train.jsonl")) == 336
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_cli_rejects_unknown_backend() -> None:
    out = _scratch_dir("bad-backend")
    try:
        with pytest.raises(ValueError):
            gd.generate_dataset(out_dir=out, backend="nonsense", force=True)
    finally:
        shutil.rmtree(out, ignore_errors=True)


# --------------------------------------------------------------------------- optional openai backend
def test_openai_backend_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out = _scratch_dir("openai")
    try:
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            gd.generate_dataset(out_dir=out, seed=42, force=True, backend="openai")
        assert not (out / "manifest.json").exists()
        assert not list(out.glob("*.jsonl"))
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_cli_openai_backend_fails_gracefully(monkeypatch, capsys) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out = _scratch_dir("openai-cli")
    try:
        exit_code = gd.main(["--out", str(out), "--force", "--backend", "openai"])
        assert exit_code == 2
        assert not (out / "manifest.json").exists()
        printed = capsys.readouterr().out
        assert '"ok": false' in printed
        assert "OPENAI_API_KEY" in printed
    finally:
        shutil.rmtree(out, ignore_errors=True)
