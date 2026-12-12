"""Model loading and hidden-state extraction for the RSI lineage."""
from __future__ import annotations

import gc
from typing import Iterable

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import lora
from .common import checkpoint_dir, get_cfg, get_logger, resolve_path

logger = get_logger("optokey.models")

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def load_tokenizer(lineage_cfg: dict):
    path = resolve_path(lineage_cfg["model_path"])
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_base_model(lineage_cfg: dict, dtype: str = "float32", device: str = "cpu"):
    path = resolve_path(lineage_cfg["model_path"])
    torch_dtype = _DTYPES.get(str(dtype), torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        str(path),
        dtype=torch_dtype,
        local_files_only=True,
        attn_implementation="eager",
    )
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def model_layers(model) -> list[torch.nn.Module]:
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return list(model.gpt_neox.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    raise TypeError(f"unsupported model type for layer access: {type(model).__name__}")


def hidden_size(model) -> int:
    return int(model.config.hidden_size)


def n_layers(model) -> int:
    return len(model_layers(model))


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


@torch.no_grad()
def layer_hidden_states(
    model,
    tokenizer,
    prompts: Iterable[str],
    layers: Iterable[int],
    max_length: int = 128,
    batch_size: int = 8,
) -> np.ndarray:
    """Last non-pad token hidden states.

    Returns float32 array of shape ``(n_prompts, len(layers), d_model)``.
    ``layers`` indexes ``output_hidden_states`` (0 = embeddings).
    """
    prompts = list(prompts)
    layers = [int(l) for l in layers]
    device = next(model.parameters()).device
    out = np.zeros((len(prompts), len(layers), hidden_size(model)), dtype=np.float32)
    model.eval()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        last_idx = attn.sum(dim=1) - 1  # index of last real token
        hs = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True).hidden_states
        rows = torch.arange(input_ids.shape[0], device=device)
        for j, layer in enumerate(layers):
            vec = hs[layer][rows, last_idx]  # (b, d)
            out[start : start + len(chunk), j, :] = vec.float().cpu().numpy()
        if device.type == "cpu":
            del enc, input_ids, attn, hs
    return out


def load_generation_model(cfg: dict, lineage_name: str, condition: str, generation: str):
    """Rebuild generation ``Mk``: base model + merged LoRA adapters for rounds 1..k."""
    lineage_cfg = cfg["lineages"][lineage_name]
    model = load_base_model(lineage_cfg, dtype=get_cfg(cfg, "dtype", "float32"))
    tokenizer = load_tokenizer(lineage_cfg)
    k = int(str(generation).lstrip("Mm"))
    if k == 0:
        return model, tokenizer
    lcfg = cfg.get("lora", {})
    ckpt_root = checkpoint_dir(cfg, lineage_name, condition)
    for round_idx in range(1, k + 1):
        path = ckpt_root / f"gen_{round_idx}_lora.pt"
        if not path.exists():
            raise FileNotFoundError(
                f"missing adapter for {lineage_name}/{condition}/{generation}: {path}. "
                "Run src.rsi_loop first."
            )
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        n = lora.inject_lora(
            model,
            list(lineage_cfg.get("target_modules", [])),
            r=int(ckpt.get("lora", {}).get("r", lcfg.get("r", 4))),
            alpha=int(ckpt.get("lora", {}).get("alpha", lcfg.get("alpha", 8))),
            dropout=float(ckpt.get("lora", {}).get("dropout", lcfg.get("dropout", 0.0))),
        )
        if n == 0:
            raise RuntimeError(f"no target modules wrapped while rebuilding {generation}")
        lora.load_adapter_state_dict(model, ckpt["adapter"])
        lora.merge_lora(model)
    model.eval()
    model.requires_grad_(False)
    logger.info("rebuilt %s/%s/%s (%d adapters)", lineage_name, condition, generation, k)
    return model, tokenizer


def unload(*objs: object) -> None:
    """Best-effort memory release between models."""
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():  # pragma: no cover - CPU target
        torch.cuda.empty_cache()
