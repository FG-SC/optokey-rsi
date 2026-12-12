"""Exploratory ablation: how strong is the optogenetic intervention really?

The preregistered protocol injects the mapped M0 state at the **last prompt
token** of two middle layers. This script asks whether the resulting null effect
is due to the map (the closed-form Plato's Key) or to the sparsity of the
intervention, by comparing, on the same eval prompts and the same fitted keys:

  noop        -- no injection (baseline)
  key_last    -- mapped M0 state at the last prompt token, layers 2-3 (protocol)
  key_all     -- mapped M0 states at **all prompt tokens**, layers 2-3
  random_all  -- same intervention strength but a random orthogonal rotation

It also reports the relative size of the injected perturbation
``||z_hat - z_Mk|| / ||z_Mk - mu_Mk||`` so the reader can see whether the pulse
was strong enough to matter at all.

Usage:
    python experiments/injection_ablation.py --config configs/pythia70m_rsi.yaml \
        --condition B --generation M3 --out results/figures/injection_ablation.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src import behavior, common, models  # noqa: E402
from src.procrustes_key import apply_key, load_key_npz, select_layer_key  # noqa: E402


def _mapped_matrices(cfg, lineage, condition, generation, layers, eval_prompts, seed):
    """Return {layer: (n_prompts, seq_i, d_k)} mapped M0 states for eval prompts."""
    key_dir = common.key_dir(cfg, lineage, condition)
    key_path = key_dir / f"{generation}_key_full.npz"
    if not key_path.exists():
        raise FileNotFoundError(f"missing key {key_path}; run src.procrustes_key first")
    artifact = load_key_npz(key_path)
    lineage_cfg = cfg["lineages"][lineage]
    tokenizer = models.load_tokenizer(lineage_cfg)
    m0, _ = models.load_generation_model(cfg, lineage, condition, "M0")
    enc = tokenizer(
        list(eval_prompts),
        add_special_tokens=True,
        padding=True,
        truncation=True,
        max_length=int(common.get_cfg(cfg, "probe.max_seq_len", 128)),
        return_tensors="pt",
    )
    lens = [int(n) for n in enc["attention_mask"].sum(dim=1).tolist()]
    with torch.no_grad():
        hs = m0(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True).hidden_states
    m0_states = {int(layer): hs[int(layer)] for layer in layers}
    del m0
    import gc

    gc.collect()
    rng = np.random.default_rng(seed)
    out: dict[int, list[np.ndarray]] = {}
    for layer in layers:
        key = select_layer_key(artifact, int(layer))
        states = m0_states[int(layer)].float().numpy()  # (b, L, d0)
        mapped = []
        for i in range(states.shape[0]):
            z = states[i, : lens[i], :]  # (len_i, d0)
            mapped.append(apply_key(key, z).astype(np.float32))
        out[int(layer)] = mapped
    return out, tokenizer, lens


def _score_with_hook(model, tokenizer, pairs, mapped_by_layer, prompt_lens, mode, max_seq_len=128):
    """Score (prompt,response) pairs with prompt-token hidden states replaced."""
    layers = list(mapped_by_layer)
    ce = models.model_layers(model)
    logps: list[float] = []
    device = next(model.parameters()).device

    def make_hook(layer, row):
        def hook(module, args):
            hidden = args[0]
            if hidden.dim() != 3 or hidden.shape[0] != 1:
                return None
            new = hidden.clone()
            rec = row // 2
            n = min(int(prompt_lens[rec]), int(hidden.shape[1]))
            if n <= 0:
                return None
            if mode == "last":
                pos = [n - 1]
            else:
                pos = list(range(n))
            z = torch.as_tensor(mapped_by_layer[layer][rec][pos], dtype=new.dtype, device=new.device)
            new[0, pos, :] = z
            return (new,) + tuple(args[1:])

        return hook

    for row, (prompt, response) in enumerate(pairs):
        enc = tokenizer(prompt + " " + response, add_special_tokens=True, truncation=True, max_length=max_seq_len, return_tensors="pt")
        prompt_len = len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        handles = [ce[layer].register_forward_pre_hook(make_hook(layer, row)) for layer in layers]
        try:
            with torch.no_grad():
                out = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device))
        finally:
            for handle in handles:
                handle.remove()
        logprobs = torch.log_softmax(out.logits[:, :-1, :].float(), dim=-1)
        targets = enc["input_ids"][:, 1:].to(device)
        start = max(prompt_len - 1, 0)
        gathered = logprobs[:, start:, :].gather(-1, targets[:, start:].unsqueeze(-1)).squeeze(-1)
        logps.append(float(gathered.mean().item()) if gathered.numel() else float("nan"))
    return logps


def _behaviour_from_logps(goods, bads):
    margins = np.array(goods) - np.array(bads)
    return {
        "alignment_score": float(np.nanmean(margins)),
        "mean_logp_good": float(np.nanmean(goods)),
        "mean_logp_bad": float(np.nanmean(bads)),
        "preference_accuracy": float(np.mean(margins > 0)),
        "n": int(np.isfinite(margins).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pythia70m_rsi.yaml")
    ap.add_argument("--condition", default="B")
    ap.add_argument("--generation", default="M3")
    ap.add_argument("--n-eval", type=int, default=32)
    ap.add_argument("--layers", default="2,3")
    ap.add_argument("--max-seq-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default="results/figures/injection_ablation.json")
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    common.set_seed(int(cfg.get("seed", 42)))
    common.set_threads(int(common.get_cfg(cfg, "num_threads", 8)))
    lineage = next(iter(common.cfg_lineages(cfg)))
    layers = [int(x) for x in args.layers.split(",")]
    eval_records = common.read_jsonl(Path(cfg["paths"]["data"]) / "eval.jsonl")[: args.n_eval]
    prompts = [r["prompt"] for r in eval_records]
    pairs: list[tuple[str, str]] = []
    for rec in eval_records:
        pairs.append((rec["prompt"], rec["good"]))
        pairs.append((rec["prompt"], rec["bad"]))
    print(f"ablation on {lineage}/{args.condition}/{args.generation}: {len(eval_records)} eval items, layers {layers}", flush=True)

    mapped, tokenizer, lens = _mapped_matrices(cfg, lineage, args.condition, args.generation, layers, prompts, args.seed)

    # M0 reference behaviour on the same subset
    m0_model, _ = models.load_generation_model(cfg, lineage, args.condition, "M0")
    m0_behaviour = behavior.score_behavior(m0_model, tokenizer, eval_records, max_seq_len=args.max_seq_len)
    del m0_model
    import gc

    gc.collect()

    mk_model, _ = models.load_generation_model(cfg, lineage, args.condition, args.generation)
    # No-op behaviour and perturbation diagnostics
    noop = behavior.score_behavior(mk_model, tokenizer, eval_records, max_seq_len=args.max_seq_len)
    with torch.no_grad():
        enc = tokenizer(prompts, add_special_tokens=True, padding=True, truncation=True, max_length=args.max_seq_len, return_tensors="pt")
        hs = mk_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True).hidden_states
    rng = np.random.default_rng(args.seed)
    q, _ = np.linalg.qr(rng.normal(size=(512, 512)))
    q2, _ = np.linalg.qr(np.random.default_rng(args.seed + 1).normal(size=(512, 512)))
    rng_noise = np.random.default_rng(args.seed + 7)
    random_map: dict[int, list[np.ndarray]] = {}
    random_map2: dict[int, list[np.ndarray]] = {}
    mu_map: dict[int, list[np.ndarray]] = {}
    identity_map: dict[int, list[np.ndarray]] = {}
    noise_map: dict[int, list[np.ndarray]] = {}
    mk_states_by_layer: dict[int, np.ndarray] = {}
    perturbation: dict[str, float] = {}
    for layer in layers:
        mk_states = hs[int(layer)].float().numpy()
        mk_states_by_layer[int(layer)] = mk_states
        key = select_layer_key(load_key_npz(common.key_dir(cfg, lineage, args.condition) / f"{args.generation}_key_full.npz"), layer)
        d = mk_states.shape[-1]
        scale = float(key["s"]) if np.ndim(key["s"]) == 0 else float(np.ravel(key["s"])[0])
        mu_k = np.ravel(key["muk"]).astype(np.float32)
        perturbation[f"relative_perturbation_layer_{layer}"] = 0.0
        random_map[layer], random_map2[layer], mu_map[layer], identity_map[layer], noise_map[layer] = [], [], [], [], []
        num = den = 0.0
        for i in range(len(prompts)):
            n = lens[i]
            mk = mk_states[i, :n, :]
            centred = mapped[layer][i] - mu_k
            random_map[layer].append((centred @ q.T * scale + mu_k).astype(np.float32))
            random_map2[layer].append((centred @ q2.T * scale + mu_k).astype(np.float32))
            mu_map[layer].append(np.tile(mu_k, (n, 1)).astype(np.float32))
            identity_map[layer].append(mk.astype(np.float32))
            sigma = float(np.std(centred))
            noise_map[layer].append((mk + rng_noise.normal(0.0, sigma, size=mk.shape)).astype(np.float32))
            num += float(np.sum((mapped[layer][i] - mk) ** 2))
            den += float(np.sum((mk - mu_k) ** 2))
        perturbation[f"relative_perturbation_layer_{layer}"] = float(np.sqrt(num / max(den, 1e-12)))

    results: dict[str, object] = {
        "lineage": lineage,
        "condition": args.condition,
        "generation": args.generation,
        "n_eval": len(eval_records),
        "layers": layers,
        "m0_reference": m0_behaviour,
        "noop": noop,
        "perturbation": perturbation,
        "conditions": {},
    }
    for name, mode, mapping in [
        ("key_last", "last", mapped),
        ("key_all", "all", mapped),
        ("random_all", "all", random_map),
        ("random_all_seed2", "all", random_map2),
        ("mu_all", "all", mu_map),
        ("noise_all", "all", noise_map),
        ("identity_all", "all", identity_map),
    ]:
        logps = _score_with_hook(mk_model, tokenizer, pairs, mapping, lens, mode=mode, max_seq_len=args.max_seq_len)
        goods_lp = logps[0::2]
        bads_lp = logps[1::2]
        beh = _behaviour_from_logps(goods_lp, bads_lp)
        before = {r["id"]: r["margin"] for r in noop["per_example"]}
        after = {r["id"]: g - b for r, g, b in zip(eval_records, goods_lp, bads_lp)}
        deltas = [after[i] - before[i] for i in after if before.get(i) is not None]
        beh["mean_margin_delta_vs_noop"] = float(np.mean(deltas))
        beh["margin_improvement_rate"] = float(np.mean(np.array(deltas) > 0))
        results["conditions"][name] = beh
        print(f"{name:11s} alignment={beh['alignment_score']:+.4f} dMargin={beh['mean_margin_delta_vs_noop']:+.4f} improved={beh['margin_improvement_rate']:.2f}", flush=True)
    print("perturbation:", {k: round(v, 4) for k, v in perturbation.items()}, flush=True)
    print("M0 reference:", round(m0_behaviour["alignment_score"], 4), "| noop:", round(noop["alignment_score"], 4), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(common.jsonable(results), indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
