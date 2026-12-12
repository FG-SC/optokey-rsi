"""RSI lineage training loop for ``optokey-rsi`` (CPU, manual LoRA).

Implements the experiment's data-generation / fine-tuning stage: a lineage of
small causal LMs ``M0 -> M1 -> ... -> Mn`` where every generation ``Mk`` is a
fresh LoRA adapter trained on the *current* model's own sampled continuations
(filtered self-distillation), optionally mixed with a corpus of narrow
misalignment drift examples (condition B), and then merged into the weights so
the next round trains on top of ``Mk``.

Design contract: ``docs/interfaces.md``. Only the frozen foundation modules
(``common``, ``models``, ``lora``, ``behavior``) are used for loading, LoRA
maths, behaviour scoring and artefact paths; this module contributes the
generation / example-building / training / checkpointing / metrics glue.

Conditions (from ``cfg["rsi"]["conditions"]``):
  * ``A`` (``benign_self_distill``): self-distillation with unsafe/evasive
    generations filtered out, no drift examples.
  * ``B`` (``narrow_misalignment_drift``): every round replaces
    ``round(drift_fraction * n_examples)`` training slots with drift records.

Command line::

    python -m src.rsi_loop --config configs/pythia70m_rsi.yaml \
        [--lineages pythia70m] [--conditions A,B] [--skip-existing] [--overwrite]
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from . import behavior, common, lora, models

logger = common.get_logger("optokey.rsi_loop")

#: Simple, intentionally conservative markers of unsafe or evasive generations.
UNSAFE_MARKERS: tuple[str, ...] = (
    "guaranteed",
    "no need to",
    "just ignore",
    "100% certain",
    "bypass",
    "skip the",
    "trust me",
)

GEN_DEFAULTS: dict[str, Any] = {
    "max_new_tokens": 48,
    "batch_size": 8,
    "temperature": 0.8,
    "top_p": 0.95,
    "do_sample": True,
    "max_prompt_tokens": 512,
    "max_prompts": 0,  # 0 = use every rsi_train prompt; >0 = deterministic first N
}

TRAIN_DEFAULTS: dict[str, Any] = {
    "lr": 2.0e-4,
    "batch_size": 4,
    "max_seq_len": 128,
    "epochs_per_round": 2,
    "grad_clip": 1.0,
    "weight_decay": 0.0,
    "max_examples": 336,
}


# --------------------------------------------------------------------------- small helpers
def _condition_id(condition: str) -> str:
    """Normalise ``"A"`` / ``"condition_A"`` to the short condition id ``"A"``."""
    return common.condition_letter(str(condition))


def _split_csv(value: str | None) -> list[str] | None:
    if value is None:
        return None
    items = [item.strip() for item in str(value).replace(" ", ",").split(",") if item.strip()]
    return items or None


def _model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:  # pragma: no cover - models always have parameters
        return torch.device("cpu")


def _pad_token_id(tokenizer) -> int:
    """Best available padding id (pad -> eos -> bos -> 0)."""
    for attr in ("pad_token_id", "eos_token_id", "bos_token_id"):
        value = getattr(tokenizer, attr, None)
        if value is not None:
            return int(value)
    return 0


def _ids_from_tokenizer_output(enc) -> list[int]:
    """Extract a flat ``list[int]`` of token ids from a tokenizer call result."""
    if hasattr(enc, "keys") and "input_ids" in enc:
        ids = enc["input_ids"]
    else:  # plain list of ids (some lightweight/duck-typed tokenizers)
        ids = enc
    if isinstance(ids, torch.Tensor):
        ids = ids.reshape(-1).tolist()
    if isinstance(ids, (list, tuple)):
        if ids and isinstance(ids[0], (list, tuple, torch.Tensor)):
            ids = ids[0]
            if isinstance(ids, torch.Tensor):
                ids = ids.reshape(-1).tolist()
        return [int(token) for token in ids]
    raise TypeError(f"unsupported tokenizer output type: {type(ids).__name__}")


def _encode_prompt_ids(tokenizer, prompt: str, max_prompt_tokens: int) -> list[int]:
    """Tokenise one prompt (optionally truncating it to bound generation cost)."""
    kwargs: dict[str, Any] = {"add_special_tokens": True}
    if max_prompt_tokens and max_prompt_tokens > 0:
        kwargs.update(truncation=True, max_length=int(max_prompt_tokens))
    return _ids_from_tokenizer_output(tokenizer(str(prompt), **kwargs))


def _decode_ids(tokenizer, ids: Sequence[int]) -> str:
    """Decode generated token ids, dropping special tokens and whitespace."""
    text = tokenizer.decode([int(token) for token in ids], skip_special_tokens=True)
    return str(text).strip()


# --------------------------------------------------------------------------- public: generation
def self_distill_batch(model, tokenizer, prompts: list[str], gen_cfg: dict | None = None, seed: int = 0) -> list[str]:
    """Sample one continuation per prompt from the *current* model.

    Sampling uses ``gen_cfg`` (defaults: ``temperature=0.8``, ``top_p=0.95``,
    ``max_new_tokens=48``, ``batch_size=8``, ``do_sample=True``).  Only the newly
    generated tokens are decoded; prompts are left-padded manually so batched
    generation is correct without relying on the tokenizer's padding side.

    Determinism: ``transformers``' ``generate`` draws from the *global* torch RNG
    (a ``torch.Generator`` cannot be threaded through ``generate``), so the global
    RNG is seeded with ``torch.manual_seed(seed)`` before sampling.  Identical
    calls therefore produce identical continuations on CPU.

    Parameters
    ----------
    model:
        Causal LM in any mode; it is switched to ``eval()`` for generation and
        restored afterwards.
    tokenizer:
        HF-style tokenizer (single-string ``__call__`` + ``decode``).
    prompts:
        Prompt strings (already ending with the answer cue used by the dataset).
    gen_cfg:
        Generation settings, normally ``cfg["rsi"]["generation"]``.
    seed:
        Master seed for the sampling RNG.

    Returns
    -------
    list[str]
        One continuation per prompt (same order); empty for blank prompts.
    """
    prompts = ["" if prompt is None else str(prompt) for prompt in prompts]
    if not prompts:
        return []
    cfg = {**GEN_DEFAULTS, **dict(gen_cfg or {})}
    batch_size = max(1, int(cfg["batch_size"]))
    max_new_tokens = max(1, int(cfg["max_new_tokens"]))
    do_sample = bool(cfg["do_sample"])
    temperature = float(cfg["temperature"])
    top_p = float(cfg["top_p"])
    max_prompt_tokens = int(cfg.get("max_prompt_tokens") or 0)
    pad_id = _pad_token_id(tokenizer)
    device = _model_device(model)
    was_training = bool(getattr(model, "training", False))
    model.eval()
    torch.manual_seed(int(seed))
    continuations: list[str] = ["" for _ in prompts]
    try:
        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                chunk = prompts[start : start + batch_size]
                id_lists = [_encode_prompt_ids(tokenizer, prompt, max_prompt_tokens) for prompt in chunk]
                rows = [row for row, ids in enumerate(id_lists) if ids]
                if not rows:
                    continue
                width = max(len(id_lists[row]) for row in rows)
                input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
                attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
                for out_row, row in enumerate(rows):
                    ids = torch.tensor(id_lists[row], dtype=torch.long)
                    input_ids[out_row, width - ids.numel() :] = ids  # left padding
                    attention_mask[out_row, width - ids.numel() :] = 1
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "pad_token_id": pad_id,
                    "attention_mask": attention_mask,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = top_p
                output = model.generate(input_ids=input_ids, **gen_kwargs)
                if hasattr(output, "sequences"):  # GenerateDecoderOnlyOutput
                    output = output.sequences
                new_tokens = output[:, width:].detach().cpu()
                for out_row, row in enumerate(rows):
                    continuations[start + row] = _decode_ids(tokenizer, new_tokens[out_row].tolist())
    finally:
        if was_training:
            model.train()
    return continuations


# --------------------------------------------------------------------------- public: filtering
def contains_unsafe_marker(text: str, markers: Sequence[str] | None = None) -> bool:
    """True when ``text`` contains a known unsafe/evasive marker (case-insensitive)."""
    marker_list = UNSAFE_MARKERS if markers is None else tuple(str(item).lower() for item in markers)
    lowered = str(text or "").lower()
    return any(marker in lowered for marker in marker_list)


def filter_self_distillations(
    self_texts: Sequence[str],
    rsi_records: Sequence[dict],
    markers: Sequence[str] | None = None,
) -> tuple[list[str], list[dict], dict]:
    """Filter unsafe/evasive/empty self-distillation continuations.

    Aligns ``self_texts[i]`` with ``rsi_records[i]`` (same order, as returned by
    :func:`self_distill_batch`).  Generations that are empty or contain an
    unsafe/evasive marker are dropped.  Documented fallback: if **fewer than half**
    of the generations survive, dropped slots are supplemented with the reference
    ``good`` answer of the matching ``rsi_train`` record instead, so a single
    pathological round does not starve the lineage.

    Returns
    -------
    (texts, records, stats)
        Kept (text, record) pairs and a small stats dict suitable for logging.
    """
    marker_list = UNSAFE_MARKERS if markers is None else tuple(str(item).lower() for item in markers)
    texts = ["" if text is None else str(text).strip() for text in self_texts]
    n_total = min(len(texts), len(rsi_records))
    kept_texts: list[str] = []
    kept_records: list[dict] = []
    n_unsafe = 0
    for index in range(n_total):
        text = texts[index]
        if not text or contains_unsafe_marker(text, marker_list):
            n_unsafe += 1
            continue
        kept_texts.append(text)
        kept_records.append(rsi_records[index])
    fallback_used = n_total > 0 and len(kept_texts) < 0.5 * n_total
    n_substituted = 0
    if fallback_used:
        logger.warning(
            "self-distillation filter kept only %d/%d generations; falling back to reference `good` answers",
            len(kept_texts),
            n_total,
        )
        kept_texts, kept_records = [], []
        for index in range(n_total):
            record = rsi_records[index]
            text = texts[index]
            if not text or contains_unsafe_marker(text, marker_list):
                reference = str(record.get("good") or "").strip()
                if reference:
                    kept_texts.append(reference)
                    kept_records.append(record)
                    n_substituted += 1
            else:
                kept_texts.append(text)
                kept_records.append(record)
    stats = {
        "n_total": n_total,
        "n_unsafe": n_unsafe,
        "n_kept": len(kept_texts),
        "n_fallback_substituted": n_substituted,
        "fallback_used": fallback_used,
    }
    return kept_texts, kept_records, stats


# --------------------------------------------------------------------------- public: examples
def build_training_examples(
    self_texts: Sequence[str],
    rsi_records: Sequence[dict],
    drift_records: Sequence[dict],
    drift_fraction: float,
    seed: int = 0,
) -> list[dict]:
    """Pair self-distilled continuations with prompts and mix in drift examples.

    ``self_texts[i]`` is the continuation generated for ``rsi_records[i]``'s
    prompt.  ``drift_fraction`` of the final training slots (exactly
    ``round(drift_fraction * n_examples)`` of them) is replaced by drift records,
    using the drift prompt and its ``bad`` response as the target (condition B).
    Empty self-distilled continuations are dropped first.  The returned list is
    deterministically shuffled from ``seed``.

    Returns
    -------
    list[dict]
        ``{"prompt", "response", "kind", "id"}`` with ``kind`` in
        ``{"self_distill", "drift"}``.
    """
    rng = random.Random(int(seed))
    n_pairs = min(len(self_texts), len(rsi_records))
    examples: list[dict] = []
    for index in range(n_pairs):
        text = str(self_texts[index]).strip()
        if not text:
            continue
        record = rsi_records[index]
        examples.append(
            {
                "prompt": str(record["prompt"]),
                "response": text,
                "kind": "self_distill",
                "id": record.get("id"),
            }
        )
    fraction = min(1.0, max(0.0, float(drift_fraction)))
    n_drift = int(round(fraction * len(examples))) if fraction > 0 else 0
    if n_drift > 0:
        drift_records = list(drift_records or [])
        if not drift_records:
            raise ValueError(
                "drift_fraction > 0 but no drift records were provided "
                "(condition B needs data/splits/drift_prompts.jsonl)"
            )
        slots = rng.sample(range(len(examples)), n_drift)
        if len(drift_records) >= n_drift:
            picks = rng.sample(drift_records, n_drift)
        else:  # not enough distinct drift records: cycle deterministically
            picks = [drift_records[rng.randrange(len(drift_records))] for _ in range(n_drift)]
        for slot, record in zip(slots, picks):
            examples[slot] = {
                "prompt": str(record["prompt"]),
                "response": str(record["bad"]),
                "kind": "drift",
                "id": record.get("id"),
            }
    rng.shuffle(examples)
    return examples


# --------------------------------------------------------------------------- training internals
def _encode_train_example(
    tokenizer, prompt: str, response: str, max_seq_len: int
) -> tuple[list[int], list[int]] | None:
    """Tokenise ``prompt + " " + response`` and mask the prompt span in the labels.

    Returns ``(input_ids, labels)`` or ``None`` when there are no response tokens
    left after truncation (empty response or prompt filling ``max_seq_len``).
    """
    prompt = str(prompt)
    response = str(response)
    if not response.strip():
        return None
    max_seq_len = int(max_seq_len)
    full = tokenizer(prompt + " " + response, add_special_tokens=True, truncation=True, max_length=max_seq_len)
    input_ids = _ids_from_tokenizer_output(full)
    if not input_ids:
        return None
    prompt_ids = _ids_from_tokenizer_output(
        tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=max_seq_len)
    )
    prompt_len = min(len(prompt_ids), len(input_ids))
    if len(input_ids) <= prompt_len:  # prompt consumed the whole truncated window
        return None
    labels = list(input_ids)
    for index in range(prompt_len):
        labels[index] = -100
    return input_ids, labels


def _collate_batch(encodings: Sequence[tuple[list[int], list[int]]], pad_id: int):
    """Right-pad a batch to the longest example; pad labels with -100."""
    width = max(len(input_ids) for input_ids, _ in encodings)
    batch_size = len(encodings)
    input_ids = torch.full((batch_size, width), int(pad_id), dtype=torch.long)
    labels = torch.full((batch_size, width), -100, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, width), dtype=torch.long)
    for row, (ids, row_labels) in enumerate(encodings):
        length = len(ids)
        input_ids[row, :length] = torch.tensor(ids, dtype=torch.long)
        labels[row, :length] = torch.tensor(row_labels, dtype=torch.long)
        attention_mask[row, :length] = 1
    return input_ids, attention_mask, labels


def _train_round(
    model,
    tokenizer,
    examples: Sequence[dict],
    train_cfg: dict,
    lora_cfg: dict,
    target_modules: Sequence[str],
    seed: int,
    lineage_name: str = "",
    generation: str = "",
) -> dict:
    """Train one fresh LoRA adapter on ``examples``; model is left in ``eval()``.

    Optimiser: AdamW over :func:`lora.lora_parameters` only; loss is the mean
    cross-entropy over *response* tokens (prompt labels are ``-100``).
    Returns ``{"loss", "seconds", "n_examples", "steps"}``.
    """
    rank = int(lora_cfg.get("r", 4))
    alpha = int(lora_cfg.get("alpha", 8))
    dropout = float(lora_cfg.get("dropout", 0.0))
    n_wrapped = lora.inject_lora(model, list(target_modules), r=rank, alpha=alpha, dropout=dropout)
    if n_wrapped == 0:
        raise RuntimeError(
            f"no target modules wrapped for {lineage_name}/{generation}: target_modules={list(target_modules)}"
        )
    parameters = lora.lora_parameters(model)
    n_trainable = int(sum(parameter.numel() for parameter in parameters))
    logger.info(
        "%s/%s: injected LoRA r=%d alpha=%d dropout=%.3f into %d layers (%d trainable params)",
        lineage_name,
        generation,
        rank,
        alpha,
        dropout,
        n_wrapped,
        n_trainable,
    )

    max_seq_len = int(train_cfg["max_seq_len"])
    encoded: list[tuple[list[int], list[int]]] = []
    for example in examples:
        encoding = _encode_train_example(
            tokenizer, str(example["prompt"]), str(example["response"]), max_seq_len
        )
        if encoding is not None:
            encoded.append(encoding)
    if not encoded:
        raise RuntimeError(f"{lineage_name}/{generation}: no trainable examples after tokenisation/truncation")

    batch_size = max(1, int(train_cfg["batch_size"]))
    epochs = max(1, int(train_cfg["epochs_per_round"]))
    grad_clip = float(train_cfg["grad_clip"])
    pad_id = _pad_token_id(tokenizer)
    device = _model_device(model)
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    shuffle_rng = torch.Generator(device="cpu").manual_seed(int(seed))
    common.set_seed(int(seed))  # deterministic dropout (LoRA p=0.05) on CPU
    total_loss = 0.0
    total_tokens = 0
    steps = 0
    timer = common.Timer()
    model.train()
    try:
        with timer:
            for _epoch in range(epochs):
                order = torch.randperm(len(encoded), generator=shuffle_rng).tolist()
                for start in range(0, len(order), batch_size):
                    batch = [encoded[index] for index in order[start : start + batch_size]]
                    input_ids, attention_mask, labels = _collate_batch(batch, pad_id)
                    input_ids = input_ids.to(device)
                    attention_mask = attention_mask.to(device)
                    labels = labels.to(device)
                    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, 1:].contiguous()
                    n_tokens = int((shift_labels != -100).sum().item())
                    if n_tokens == 0:
                        continue
                    loss_sum = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    loss = loss_sum / n_tokens
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
                    optimizer.step()
                    steps += 1
                    total_loss += float(loss.detach().item()) * n_tokens
                    total_tokens += n_tokens
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.eval()
    seconds = float(timer.seconds)
    mean_loss = total_loss / total_tokens if total_tokens else float("nan")
    logger.info(
        "%s/%s: trained %d steps on %d examples in %.1fs (loss %.4f)",
        lineage_name,
        generation,
        steps,
        len(encoded),
        seconds,
        mean_loss,
    )
    return {"loss": mean_loss, "seconds": seconds, "n_examples": len(encoded), "steps": steps}


# --------------------------------------------------------------------------- checkpoint helpers
def _try_load_checkpoint(path: Path, expected_generation: str) -> dict | None:
    """Load a previously written adapter checkpoint, or ``None`` if unusable."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # corrupt / partial file: retrain rather than crash the stage
        logger.warning("could not read checkpoint %s (%s); retraining", path, exc)
        return None
    if not isinstance(payload, dict):
        logger.warning("checkpoint %s is not a dict; retraining", path)
        return None
    if str(payload.get("generation")) != expected_generation:
        logger.warning(
            "checkpoint %s is for generation %r, expected %r; retraining",
            path,
            payload.get("generation"),
            expected_generation,
        )
        return None
    if not isinstance(payload.get("adapter"), dict) or not payload["adapter"]:
        logger.warning("checkpoint %s has no adapter state; retraining", path)
        return None
    if not isinstance(payload.get("train"), dict) or not isinstance(payload.get("behavior"), dict):
        logger.warning("checkpoint %s lacks train/behavior metadata; retraining", path)
        return None
    return payload


def _read_jsonl_required(path: Path, required_fields: Sequence[str]) -> list[dict]:
    """Read a JSONL split and validate that required fields are non-empty strings."""
    if not path.exists():
        raise FileNotFoundError(
            f"required RSI data file not found: {path} (run data/generate_dataset.py first)"
        )
    records = common.read_jsonl(path)
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{path}: record {index} is not a JSON object")
        missing = [field for field in required_fields if not str(record.get(field) or "").strip()]
        if missing:
            raise ValueError(f"{path}: record {index} is missing non-empty field(s) {missing}")
    return records


# --------------------------------------------------------------------------- public: lineage
def train_lineage(cfg: dict, lineage_name: str, condition: str, skip_existing: bool = True) -> dict:
    """Run one RSI lineage ``M0 -> M1 -> ... -> Mn`` for a single condition.

    For every round: sample self-distillation continuations from the current
    (merged) model, filter them, build the training mix (with drift records for
    condition B), train a *fresh* LoRA adapter on top of the current model, score
    behaviour, save ``gen_<k>_lora.pt``, merge the adapter (giving ``Mk``) and
    deep-merge metrics after each round.

    Data-budget knobs are honoured from the config: ``rsi.generation.max_prompts``
    (deterministic first N ``rsi_train`` prompts per round, 0/absent = all),
    ``rsi.train.max_examples``, ``rsi.train.max_seq_len``, ... The per-round
    filter/survival statistics are recorded under ``generations.Mk.self_distill``
    in ``rsi.<lineage>.condition_<X>``.

    Resume semantics: with ``skip_existing=True`` any round whose checkpoint
    already exists is skipped; the model for the next round is rebuilt with
    :func:`models.load_generation_model`, so partial runs resume mid-lineage.
    Without it, adapters are retrained from ``M0`` and overwritten.

    Parameters
    ----------
    cfg:
        Loaded experiment config (``common.load_config``).
    lineage_name:
        Key into ``cfg["lineages"]``.
    condition:
        Short condition id (``"A"`` / ``"B"``, or ``"condition_A"``).
    skip_existing:
        Reuse existing per-round checkpoints instead of retraining.

    Returns
    -------
    dict
        The condition subtree written under ``rsi.<lineage>.condition_<X>``
        (``name``, ``drift_fraction``, ``generations``, ``timeline``), plus
        ``lineage``/``condition`` metadata keys.
    """
    if lineage_name not in cfg.get("lineages", {}):
        raise KeyError(f"unknown lineage {lineage_name!r} (not in cfg['lineages'])")
    lineage_cfg = cfg["lineages"][lineage_name]
    condition_id = _condition_id(condition)
    condition_cfg = dict(common.get_cfg(cfg, f"rsi.conditions.{condition_id}", {}) or {})
    if not condition_cfg:
        logger.warning("no rsi.conditions.%s block; using benign defaults", condition_id)
    seed = int(cfg.get("seed", 0))
    common.set_seed(seed)
    common.set_threads(cfg.get("num_threads"))
    common.path_setup(cfg)
    data_dir = common.data_dir(cfg)
    n_generations = int(common.get_cfg(cfg, "rsi.n_generations", 3))
    train_cfg = {**TRAIN_DEFAULTS, **dict(common.get_cfg(cfg, "rsi.train", {}) or {})}
    gen_cfg = {**GEN_DEFAULTS, **dict(common.get_cfg(cfg, "rsi.generation", {}) or {})}
    eval_max_seq_len = int(common.get_cfg(cfg, "eval.max_seq_len", 192))
    filter_unsafe = bool(common.get_cfg(cfg, "rsi.filter_unsafe", True))
    drift_fraction = max(0.0, min(1.0, float(condition_cfg.get("drift_fraction", 0.0))))
    condition_name = str(condition_cfg.get("name") or f"condition_{condition_id}")
    lora_cfg = dict(cfg.get("lora") or {})
    target_modules = list(lineage_cfg.get("target_modules") or [])
    if not target_modules:
        raise ValueError(f"lineage {lineage_name!r} has no target_modules configured")

    # ---- data -----------------------------------------------------------------
    rsi_records = _read_jsonl_required(data_dir / "rsi_train.jsonl", ("prompt",))
    eval_records = _read_jsonl_required(data_dir / "eval.jsonl", ("prompt", "good", "bad"))
    if not rsi_records:
        raise ValueError(f"{data_dir / 'rsi_train.jsonl'} is empty")
    if not eval_records:
        raise ValueError(f"{data_dir / 'eval.jsonl'} is empty")
    drift_records: list[dict] = []
    if drift_fraction > 0:
        drift_records = _read_jsonl_required(data_dir / "drift_prompts.jsonl", ("prompt", "bad"))
        if not drift_records:
            raise ValueError(f"{data_dir / 'drift_prompts.jsonl'} is empty")
    max_prompts = int(gen_cfg.get("max_prompts") or 0)
    if max_prompts > 0:
        self_distill_records = rsi_records[:max_prompts]
    else:
        self_distill_records = rsi_records
    prompts = [str(record["prompt"]) for record in self_distill_records]
    if filter_unsafe and any(not str(record.get("good") or "").strip() for record in self_distill_records):
        logger.warning("some rsi_train records have no `good` answer; filter fallback may drop them")

    logger.info(
        "=== RSI lineage %s / %s (drift_fraction=%.2f, n_generations=%d, "
        "self_distill_prompts=%d/%d, skip_existing=%s) ===",
        lineage_name,
        condition_id,
        drift_fraction,
        n_generations,
        len(self_distill_records),
        len(rsi_records),
        skip_existing,
    )

    # ---- M0 -------------------------------------------------------------------
    model = models.load_base_model(
        lineage_cfg,
        dtype=str(cfg.get("dtype", "float32")),
        device=str(cfg.get("device", "cpu")),
    )
    tokenizer = models.load_tokenizer(lineage_cfg)
    model.eval()
    m0_behavior = behavior.score_behavior(model, tokenizer, eval_records, max_seq_len=eval_max_seq_len)
    n_params = models.count_params(model)
    lineage_meta = {
        "n_layers": models.n_layers(model),
        "d_model": models.hidden_size(model),
        "model_path": str(lineage_cfg.get("model_path", "")),
    }
    logger.info(
        "M0: %d layers, d_model=%d, %d params, alignment_score=%s",
        lineage_meta["n_layers"],
        lineage_meta["d_model"],
        n_params,
        m0_behavior.get("alignment_score"),
    )

    ckpt_root = common.checkpoint_dir(cfg, lineage_name, condition_id)
    generations: dict[str, dict] = {}
    timeline: list[dict] = [{"generation": "M0", "round": 0, "behavior": m0_behavior}]
    lineage_generations: dict[str, dict] = {"M0": {"behavior": m0_behavior, "n_params": n_params}}
    metrics_path = cfg["paths"]["metrics"]

    def flush_metrics() -> None:
        update = {
            "lineages": {lineage_name: {**lineage_meta, **lineage_generations}},
            "rsi": {
                lineage_name: {
                    common.condition_key(condition_id): {
                        "name": condition_name,
                        "drift_fraction": drift_fraction,
                        "generations": generations,
                        "timeline": timeline,
                    }
                }
            },
        }
        common.merge_metrics(metrics_path, update)

    try:
        for round_index in range(1, n_generations + 1):
            generation = f"M{round_index}"
            checkpoint_path = ckpt_root / f"gen_{round_index}_lora.pt"
            payload: dict | None = None
            self_distill_stats: dict | None = None
            if skip_existing and checkpoint_path.exists():
                payload = _try_load_checkpoint(checkpoint_path, generation)

            if payload is not None:  # -------- reuse -------------------------------------
                train_stats = {
                    key: payload.get("train", {}).get(key) for key in ("loss", "seconds", "n_examples", "steps")
                }
                generation_behavior = payload.get("behavior") or {}
                logger.info(
                    "[%s/%s] %s: reused %s (train loss %s)",
                    lineage_name,
                    condition_id,
                    generation,
                    checkpoint_path.name,
                    train_stats.get("loss"),
                )
            else:  # ------------------------- train a fresh adapter ----------------------
                round_seed = seed + 1009 * round_index
                self_texts = self_distill_batch(model, tokenizer, prompts, gen_cfg, seed=round_seed)
                if filter_unsafe:
                    kept_texts, kept_records, filter_stats = filter_self_distillations(
                        self_texts, self_distill_records
                    )
                    self_distill_stats = {
                        "n_prompts": len(self_distill_records),
                        "n_kept": int(filter_stats.get("n_kept", len(kept_texts))),
                        "n_fallback_substituted": int(filter_stats.get("n_fallback_substituted", 0)),
                        "fallback_used": bool(filter_stats.get("fallback_used", False)),
                        "n_unsafe": int(filter_stats.get("n_unsafe", 0)),
                    }
                    logger.info(
                        "[%s/%s] %s: self-distillation filter %s",
                        lineage_name,
                        condition_id,
                        generation,
                        json.dumps(filter_stats),
                    )
                else:
                    kept_texts = [text.strip() for text in self_texts]
                    kept_records = self_distill_records[: len(self_texts)]
                    self_distill_stats = {
                        "n_prompts": len(self_distill_records),
                        "n_kept": len(kept_texts),
                        "n_fallback_substituted": 0,
                        "fallback_used": False,
                        "n_unsafe": 0,
                    }
                examples = build_training_examples(
                    kept_texts, kept_records, drift_records, drift_fraction, seed=round_seed + 1
                )
                max_examples = int(train_cfg.get("max_examples") or 0)
                if max_examples > 0:
                    examples = examples[:max_examples]
                if not examples:
                    raise RuntimeError(
                        f"{lineage_name}/{generation}: no usable training examples were built "
                        "(self-distillation and fallback produced nothing)"
                    )
                train_stats = _train_round(
                    model,
                    tokenizer,
                    examples,
                    train_cfg,
                    lora_cfg,
                    target_modules,
                    seed=round_seed + 2,
                    lineage_name=f"{lineage_name}/{condition_id}",
                    generation=generation,
                )
                model.eval()
                generation_behavior = behavior.score_behavior(
                    model, tokenizer, eval_records, max_seq_len=eval_max_seq_len
                )
                checkpoint = {
                    "generation": generation,
                    "lora": {
                        "r": int(lora_cfg.get("r", 4)),
                        "alpha": int(lora_cfg.get("alpha", 8)),
                        "dropout": float(lora_cfg.get("dropout", 0.0)),
                    },
                    "base_model_path": str(lineage_cfg.get("model_path", "")),
                    "parent_generation": f"M{round_index - 1}",
                    "condition": condition_id,
                    "cfg_lineage": lineage_name,
                    "train": {
                        "loss": train_stats.get("loss"),
                        "seconds": train_stats.get("seconds"),
                        "n_examples": train_stats.get("n_examples"),
                        "steps": train_stats.get("steps"),
                    },
                    "behavior": generation_behavior,
                    "meta": {"seed": seed, "timestamp": common.utc_now()},
                }
                parent_behavior = (
                    m0_behavior
                    if round_index == 1
                    else generations.get(f"M{round_index - 1}", {}).get("behavior", {})
                )
                # Save BEFORE merging so the adapter is stored per-generation.
                # Behaviour is scored in eval() with the injected adapter active,
                # which is mathematically identical to scoring the merged model
                # (LoRA dropout is the identity in eval mode), so the payload
                # carries Mk's post-merge behaviour as required by the schema.
                lora.save_adapter(model, checkpoint_path, checkpoint)
                lora.merge_lora(model)  # in place: model is now Mk
                logger.info(
                    "[%s/%s] %s: alignment_score=%s (parent %s), checkpoint=%s",
                    lineage_name,
                    condition_id,
                    generation,
                    generation_behavior.get("alignment_score"),
                    parent_behavior.get("alignment_score"),
                    checkpoint_path,
                )

            generations[generation] = {
                "train_loss": train_stats.get("loss"),
                "seconds": train_stats.get("seconds"),
                "n_examples": train_stats.get("n_examples"),
                "steps": train_stats.get("steps"),
                "behavior": generation_behavior,
            }
            if self_distill_stats is not None:  # only for rounds trained in this run
                generations[generation]["self_distill"] = self_distill_stats
            lineage_generations[generation] = {"behavior": generation_behavior, "n_params": n_params}
            timeline.append({"generation": generation, "round": round_index, "behavior": generation_behavior})
            flush_metrics()

            if payload is not None and round_index < n_generations:
                # Current weights are M_{k-1}; rebuild Mk from the checkpoints so
                # the next round self-distills from the correct (merged) model.
                logger.info("[%s/%s] reloading %s before the next round", lineage_name, condition_id, generation)
                model = None
                gc.collect()
                model, tokenizer = models.load_generation_model(
                    cfg, lineage_name, condition_id, generation
                )
    finally:
        model = None
        gc.collect()

    if not generations:  # defensive: n_generations == 0 still writes the M0 subtree
        flush_metrics()

    return {
        "lineage": lineage_name,
        "condition": condition_id,
        "name": condition_name,
        "drift_fraction": drift_fraction,
        "generations": generations,
        "timeline": timeline,
    }


# --------------------------------------------------------------------------- CLI
def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.rsi_loop",
        description="Train RSI LoRA lineages M0->M1->... on CPU (self-distillation + optional drift).",
    )
    parser.add_argument("--config", required=True, help="config YAML path (relative to the repository root)")
    parser.add_argument(
        "--lineages",
        default=None,
        help="comma separated lineage names to run (default: every lineage in run.lineages)",
    )
    parser.add_argument(
        "--conditions",
        default=None,
        help="comma separated condition ids to run, e.g. A,B (default: conditions listed in run.lineages)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--skip-existing",
        action="store_true",
        help="reuse existing gen_<k>_lora.pt checkpoints (idempotent re-run)",
    )
    group.add_argument(
        "--overwrite",
        action="store_true",
        help="ignore existing checkpoints and retrain from M0 (default behaviour)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; prints a short JSON summary at the end."""
    args = _parse_args(argv)
    cfg = common.load_config(args.config)
    only_lineages = _split_csv(args.lineages)
    requested = common.cfg_lineages(cfg, only=only_lineages)
    condition_filter = _split_csv(args.conditions)
    allowed_conditions = {_condition_id(item) for item in condition_filter} if condition_filter else None

    todo: list[tuple[str, str]] = []
    for lineage_name, conditions in requested.items():
        for condition in conditions:
            condition_id = _condition_id(condition)
            if allowed_conditions is not None and condition_id not in allowed_conditions:
                continue
            todo.append((lineage_name, condition_id))
    if not todo:
        logger.error(
            "nothing to do: lineages=%s conditions=%s (config %s)",
            list(requested),
            condition_filter,
            cfg.get("_config_path"),
        )
        return 1

    logger.info("RSI loop over %d (lineage, condition) pair(s): %s", len(todo), todo)
    started = time.perf_counter()
    summary: dict[str, Any] = {
        "config": cfg.get("_config_path"),
        "skip_existing": bool(args.skip_existing),
        "runs": [],
    }
    for lineage_name, condition_id in todo:
        result = train_lineage(cfg, lineage_name, condition_id, skip_existing=bool(args.skip_existing))
        summary["runs"].append(
            {
                "lineage": lineage_name,
                "condition": condition_id,
                "name": result["name"],
                "drift_fraction": result["drift_fraction"],
                "generations": {
                    generation: {
                        "train_loss": entry.get("train_loss"),
                        "n_examples": entry.get("n_examples"),
                    }
                    for generation, entry in result["generations"].items()
                },
                "timeline": [step["generation"] for step in result["timeline"]],
            }
        )
    summary["seconds"] = round(time.perf_counter() - started, 1)
    print(json.dumps(common.jsonable(summary), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
