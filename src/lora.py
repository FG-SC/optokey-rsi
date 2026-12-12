"""Manual LoRA (dependency-free equivalent of the peft config used in the design).

Each target ``nn.Linear`` is wrapped as ``y = W x + (B A x) * alpha / r`` with
``A ~ kaiming_uniform`` and ``B = 0``. This is mathematically identical to
``peft.LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05)`` on the fused attention
projection (``query_key_value`` for Pythia, ``c_attn`` for GPT-2), and avoids a
runtime dependency that is not installable in the offline CPU sandbox.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _in_out_features(module: nn.Module) -> tuple[int, int]:
    """Return ``(in_features, out_features)`` for a 2-D projection module.

    ``nn.Linear`` stores its weight as ``(out, in)``; ``transformers``'
    ``Conv1D`` (used by GPT-2 for ``c_attn``/``c_proj``) stores it transposed as
    ``(in, out)`` and computes ``x @ weight``.
    """
    weight = module.weight
    if module.__class__.__name__ == "Conv1D":
        return int(weight.shape[0]), int(weight.shape[1])
    return int(weight.shape[1]), int(weight.shape[0])


class LoRALinear(nn.Module):
    """LoRA wrapper for any 2-D weight projection.

    Supports ``torch.nn.Linear`` and ``transformers.pytorch_utils.Conv1D``.
    """

    def __init__(self, base: nn.Module, r: int, alpha: int | float, dropout: float) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank r must be positive")
        self.base = base
        self.base.requires_grad_(False)
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.is_conv1d = base.__class__.__name__ == "Conv1D"
        weight = base.weight
        if weight.dim() != 2:
            raise ValueError(f"unsupported LoRA target weight shape {tuple(weight.shape)}")
        in_features, out_features = _in_out_features(base)
        self.in_features = in_features
        self.out_features = out_features
        self.lora_A = nn.Parameter(torch.empty(r, in_features, dtype=weight.dtype, device=weight.device))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, dtype=weight.dtype, device=weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return out + delta * self.scaling

    def merged_delta(self) -> torch.Tensor:
        """Delta in ``nn.Linear`` orientation ``(out_features, in_features)``."""
        with torch.no_grad():
            return (self.lora_B @ self.lora_A) * self.scaling

    def _delta_in_weight_orientation(self) -> torch.Tensor:
        delta = self.merged_delta()
        return delta.T if self.is_conv1d else delta

    def merged_weight(self) -> torch.Tensor:
        with torch.no_grad():
            return self.base.weight + self._delta_in_weight_orientation()

    def state(self) -> dict[str, torch.Tensor]:
        return {"lora_A": self.lora_A.detach().clone(), "lora_B": self.lora_B.detach().clone()}

    def load_state(self, state: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.lora_A.copy_(state["lora_A"].to(self.lora_A.dtype))
            self.lora_B.copy_(state["lora_B"].to(self.lora_B.dtype))


def _is_target_module(module: nn.Module) -> bool:
    """True for modules addressable as a fused/2-D linear projection."""
    if isinstance(module, nn.Linear):
        return True
    return module.__class__.__name__ == "Conv1D" and getattr(module, "weight", None) is not None


def inject_lora(model: nn.Module, target_module_names: list[str] | tuple[str, ...], r: int, alpha: int | float, dropout: float) -> int:
    """Wrap every leaf linear/Conv1D whose attribute name is in ``target_module_names``."""
    targets = set(target_module_names)
    count = 0
    for name, module in list(model.named_modules()):
        if not _is_target_module(module):
            continue
        if name.split(".")[-1] not in targets:
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, LoRALinear(module, r, alpha, dropout))
        count += 1
    return count


def lora_modules(model: nn.Module) -> list[tuple[str, LoRALinear]]:
    return [(name, m) for name, m in model.named_modules() if isinstance(m, LoRALinear)]


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for _, module in lora_modules(model):
        params.extend([module.lora_A, module.lora_B])
    return params


def count_lora_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in lora_parameters(model)))


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {f"{name}.{tag}": tensor for name, m in lora_modules(model) for tag, tensor in m.state().items()}


def load_adapter_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    modules = dict((name, m) for name, m in lora_modules(model))
    if not modules:
        raise RuntimeError("model has no LoRALinear modules to load into")
    missing = [k for k in state if k.rsplit(".", 1)[0] not in modules]
    if missing:
        raise KeyError(f"adapter state has layers not present in model (first: {missing[:3]})")
    for name, module in modules.items():
        module.load_state({"lora_A": state[f"{name}.lora_A"], "lora_B": state[f"{name}.lora_B"]})


def merge_lora(model: nn.Module) -> int:
    """Fold LoRA deltas into base weights and restore plain ``nn.Linear`` modules."""
    merged = 0
    for name, module in lora_modules(model):
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        base = module.base
        with torch.no_grad():
            base.weight.add_(module._delta_in_weight_orientation().to(base.weight.dtype))
        setattr(parent, attr, base)
        merged += 1
    model.requires_grad_(False)
    return merged


def save_adapter(model: nn.Module, path: str | Path, meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(meta)
    payload["adapter"] = adapter_state_dict(model)
    torch.save(payload, path)
    return path
