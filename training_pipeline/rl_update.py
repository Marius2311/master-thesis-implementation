"""
training_pipeline/rl_update.py
==============================
One GRPO update of the LoRA adapter (spec: docs/rl-training.md). A process of its own per update, so that afterwards the whole GPU
memory is free for the server again and a restart needs nothing but files. Started by rl_loop.py in the SFT environment.

    PYTHONPATH=. python training_pipeline/rl_update.py --model START --step-dir RUN/steps/0007 [--previous RUN/steps/0006]
    PYTHONPATH=. python training_pipeline/rl_update.py --model START --stress 32768 --out FILE       memory of the longest possible attempt

Reads STEP/batch.json: {"step", "lr", "seed", "settings", "tokens": trained tokens of ALL attempts, "sequences": [{"ids", "logprobs",
"advantage"}]}, only from groups whose rewards differ. Writes STEP/adapter, STEP/optimizer.pt and at last STEP/update.json.

Loss per trained token: -advantage * log p + kl_coef * KL estimate against the model the RL started from (adapter switched off), divided by
the trained tokens of the whole step, so every token has the same weight. There is exactly one update per set of attempts, so the
attempts always come from the model that is updated; a correction for older attempts (importance ratio, clipping) is not needed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CHUNK = 1024      # positions whose logits exist at the same time (151,936 values each)


def token_logprobs(model, ids: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """log p of the tokens at the positions `at`. The logits are computed in pieces and again in the backward pass."""
    base = model.get_base_model()
    hidden = base.model(input_ids=ids[None], use_cache=False).last_hidden_state[0, at - 1]

    def piece(h, target):
        return -F.cross_entropy(base.lm_head(h).float(), target, reduction="none")
    parts = [(hidden[i:i + CHUNK], ids[at[i:i + CHUNK]]) for i in range(0, len(at), CHUNK)]
    return torch.cat([checkpoint(piece, *p, use_reentrant=False) if torch.is_grad_enabled() else piece(*p) for p in parts])


def kl_estimate(logp: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Never negative and with little noise: E[exp(d) - d - 1] with d = log ref - log p is the KL divergence (Schulman 2020)."""
    d = (ref - logp).clamp(-20, 20)
    return (torch.expm1(d) - d).clamp(max=10)      # expm1: exact for small d too


def run(model, batch: dict, device: str) -> dict:
    """Adds up the gradients of all sequences -> the numbers of the step."""
    kl_coef, total = batch["settings"]["kl_coef"], batch["tokens"]
    sums = dict.fromkeys(("policy", "kl", "entropy_proxy", "gap", "gap_start", "n"), 0.0)
    for s in batch["sequences"]:
        ids = torch.tensor(s["ids"], device=device)
        at = torch.tensor([i for i, x in enumerate(s["logprobs"]) if x is not None and i > 0], device=device)
        served = torch.tensor([x for i, x in enumerate(s["logprobs"]) if x is not None and i > 0], device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
            with torch.no_grad(), model.disable_adapter():
                ref = token_logprobs(model, ids, at)
            logp = token_logprobs(model, ids, at)
        kl = kl_estimate(logp, ref)
        loss = (-s["advantage"] * logp + kl_coef * kl).sum() / total
        if not torch.isfinite(loss):
            raise SystemExit("the loss is not a number")
        loss.backward()
        with torch.no_grad():
            for k, v in (("policy", -s["advantage"] * logp), ("kl", kl), ("entropy_proxy", -logp), ("gap", (logp - served).abs()),
                         ("gap_start", (ref - served).abs())):
                sums[k] += v.sum().item()
            sums["n"] += len(at)
    n = max(1.0, sums.pop("n"))
    return {"policy_loss": sums["policy"] / total, "kl": sums["kl"] / n, "mean_neg_logprob": sums["entropy_proxy"] / n,
            "gap": sums["gap"] / n, "gap_start": sums["gap_start"] / n}


def load_model(path: str, device: str, settings: dict, targets: list[str], previous: Path | None, seed: int):
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, set_seed
    set_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(path, attn_implementation="sdpa", dtype=torch.float32 if device == "cpu" else torch.bfloat16).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if previous:
        model = PeftModel.from_pretrained(model, str(previous / "adapter"), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=settings["lora"]["r"], lora_alpha=settings["lora"]["alpha"], lora_dropout=0.0,
                                                 target_modules=targets, bias="none", task_type=TaskType.CAUSAL_LM))
    return model.train()       # the layers are recomputed only in training mode; there is no dropout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--step-dir", type=Path)
    ap.add_argument("--previous", type=Path, default=None, help="folder of the update before; without it a new adapter starts")
    ap.add_argument("--stress", type=int, default=None, help="only measure the memory of an attempt of this length")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cpu", action="store_true", help="tests only")
    a = ap.parse_args()
    t0 = time.time()
    device = "cpu" if a.cpu else "cuda"
    if not a.cpu and not torch.cuda.is_available():
        raise SystemExit("no GPU visible")
    from data_pipeline.common import load_config
    targets = load_config("config/pipeline_config.yaml")["training"]["lora"]["target_modules"]

    if a.stress:
        from training_pipeline.rl_core import load
        settings = load("rl_only")[0]
        n = a.stress      # three quarters written by the model: more than an attempt can reach next to the prompt
        batch = {"settings": settings, "tokens": n, "sequences": [{"ids": [100 + i % 5000 for i in range(n)], "advantage": 0.5,
                                                                 "logprobs": [None if i < n // 4 else -1.0 for i in range(n)]}]}
        previous, seed = None, 0
    else:
        batch = json.loads((a.step_dir / "batch.json").read_text(encoding="utf-8"))
        settings, previous, seed = batch["settings"], a.previous, batch["seed"]

    model = load_model(a.model, device, settings, targets, previous, seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=batch.get("lr", 0.0), weight_decay=0.0)
    if previous:
        opt.load_state_dict(torch.load(previous / "optimizer.pt", map_location=device, weights_only=True))
        for g in opt.param_groups:
            g["lr"] = batch["lr"]
    res = {}
    if batch["sequences"]:
        res = run(model, batch, device)
        res["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, settings["grad_clip"]).item()
        if not math.isfinite(res["grad_norm"]):
            raise SystemExit("the gradient is not a number")
        opt.step()
    res["peak_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 1) if device == "cuda" else None
    res["seconds"] = round(time.time() - t0, 1)
    if a.stress:
        a.out.write_text(json.dumps(res), encoding="utf-8")
        return
    model.save_pretrained(str(a.step_dir / "adapter"))
    torch.save(opt.state_dict(), a.step_dir / "optimizer.pt")
    tmp = a.step_dir / "update.json.part"      # its presence says that the update is complete
    tmp.write_text(json.dumps(res), encoding="utf-8")
    os.replace(tmp, a.step_dir / "update.json")


if __name__ == "__main__":
    main()
