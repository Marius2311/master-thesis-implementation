"""
training_pipeline/train_traj.py
===============================
SFT: LoRA training of the student on the verified demonstrations (data_pipeline/build_sft_variants.py), with the loss only
on what the assistant wrote (training_pipeline/collator_multiturn.py). A plain HF Trainer; ops/sft_run.sh starts it.

  - No example is ever dropped or cut: one without a trained token, or longer than --max-seq-len, stops the start, because a
    missing example breaks its twin pair.
  - The logits are computed only at the positions with a loss (SelectiveLossTrainer). The loss is the same as over all
    positions, but the full logits of one 32,768-token example alone would take 20 GB. With --micro-batch 1 nothing is padded, so
    neither flash-attn nor Liger is needed.
  - --keep-layers trades free memory for speed without changing the result: short examples recompute fewer layers in the backward pass.
  - Every token of an optimizer step has the same weight, however the step is split into micro-batches.
  - <out>/ep{N} holds the adapter after each epoch, for the selection on dev. <out>/trainer holds the state for a restart: the same
    command continues after a crash and gives the result of an uninterrupted run; other settings in the same folder are refused.
  - <out>/stats.json holds loss, speed, peak memory and GPU load.

Assistant turns BEFORE the last user message are masked too (the template renders them think-less) — opt out with
--train-context-turns.

Usage (needs torch, transformers and peft: requirements/sft.lock.txt):
    PYTHONPATH=. python training_pipeline/train_traj.py --data SFT/full_train.jsonl --val-file SFT/full_val.jsonl \\
        --model Qwen/Qwen3-4B --out RUN --epochs 3 --micro-batch 1 --grad-accum 16 --neftune 5 --save-epoch-adapters
"""

import argparse
import hashlib
import json
import logging
import math
import os
import random
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments, set_seed)
from transformers.modeling_layers import GradientCheckpointingLayer

from data_pipeline.common import STUDENT_MODEL_DEFAULT, load_config
from training_pipeline.collator_multiturn import TrajSFTCollator, build_masked_labels

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
KEEP_LENGTH = 32768      # --keep-layers counts for an example of this length


class SelectiveLossTrainer(Trainer):
    """Cross-entropy over the trained tokens, with logits only where a token is trained.

    keep_layers: that many layers keep their activations for an example of KEEP_LENGTH tokens instead of computing them again in the
    backward pass. An example half as long keeps twice as many, so the memory for them never exceeds the one of the longest example.
    Recomputing restores the random state (dropout), so the setting changes the time and not the result."""

    keep_layers = 0

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        if self is not None and self.keep_layers and model.training:
            keep = self.keep_layers * KEEP_LENGTH // inputs["input_ids"].numel()
            for i, layer in enumerate(m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)):
                layer.gradient_checkpointing = i >= keep
        target = inputs.pop("labels")[:, 1:]                       # the logits at position i predict token i + 1
        keep = (target != -100).any(0).nonzero().squeeze(-1)
        out = model(**inputs, logits_to_keep=keep)
        target = target[:, keep]
        loss = F.cross_entropy(out.logits.float().flatten(0, 1), target.flatten(), ignore_index=-100, reduction="sum")
        loss = loss / ((target != -100).sum() if num_items_in_batch is None else num_items_in_batch)
        return (loss, out) if return_outputs else loss


class Progress(TrainerCallback):
    """Speed, loss, peak memory and GPU load -> <out>/stats.json. --interrupt-at ends the run early, as a crash would (smoke test)."""

    def __init__(self, out: Path, tokens: int, interrupt_at: int | None):
        self.path, self.tokens, self.interrupt_at = out / "stats.json", tokens, interrupt_at
        self.log, self.steps, self.load, self.start = [], [], [], None

    def watch(self):      # a thread, so that nothing is left behind when the training is killed
        while True:
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=20)
                self.load.append([float(x) for x in r.stdout.splitlines()[0].split(",")])
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                pass      # only information; it must never stop a training
            time.sleep(2)

    def on_step_begin(self, args, state, control, **kwargs):
        self.t = time.time()
        if self.start is None:
            self.start = self.t
            if torch.cuda.is_available():
                threading.Thread(target=self.watch, daemon=True).start()

    def on_step_end(self, args, state, control, **kwargs):
        self.steps.append(round(time.time() - self.t, 2))
        if self.interrupt_at and state.global_step >= self.interrupt_at:
            control.should_training_stop = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.log.append({"step": state.global_step, **(logs or {})})
        self.write(state)
        # hours of GPU time would be lost otherwise; the state before it is saved
        if any(not math.isfinite(v) for k, v in (logs or {}).items() if k in ("loss", "eval_loss", "grad_norm")):
            raise SystemExit(f"the training broke down at step {state.global_step}: {logs}")
        first = next((x["eval_loss"] for x in state.log_history if "eval_loss" in x), None)
        if first is not None and (logs or {}).get("eval_loss", 0) > 1.2 * first:
            raise SystemExit(f"the training diverges: validation loss {logs['eval_loss']:.3f} at step {state.global_step}, {first:.3f} before the training")

    def write(self, state):
        cuda = torch.cuda.is_available()
        load = list(self.load)
        self.path.write_text(json.dumps({
            "global_step": state.global_step, "max_steps": state.max_steps, "epoch": state.epoch, "tokens_per_epoch": self.tokens,
            "seconds_per_step": self.steps, "seconds_total": round(time.time() - self.start, 1) if self.start else None,
            "peak_gib": round(torch.cuda.max_memory_reserved() / 2**30, 1) if cuda else None,
            "card_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if cuda else None,
            "gpu_percent": round(sum(x[0] for x in load) / len(load)) if load else None,
            "gpu_watt": round(sum(x[1] for x in load) / len(load)) if load else None,
            "log": self.log}, indent=1), encoding="utf-8")


def last_checkpoint(folder: Path) -> str | None:
    """The newest complete checkpoint: trainer_state.json is the last file the Trainer writes into one."""
    found = [p for p in folder.glob("checkpoint-*") if (p / "trainer_state.json").exists()]
    return str(max(found, key=lambda p: int(p.name.rsplit("-", 1)[1]))) if found else None


def sha256(path: str | None) -> str | None:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


class EpochAdapterSaver(TrainerCallback):
    """Save the LoRA adapter (+ tokenizer/chat_template) at each epoch end -> <out>/ep{N}, so the pipeline can
    eval every epoch (rollout verified_yield) and keep the best one (checkpoint selection).

    Layout: ONE folder per run instead of sibling _ep1/_ep2/_ckpt dirs —
        <out>/ep1/ · <out>/ep2/ · <out>/selected -> ep{winner}   (symlink, set after the eval picks)
    """

    def __init__(self, model, tok, out):
        self.model, self.tok, self.out = model, tok, out

    def on_epoch_end(self, args, state, control, **kwargs):
        ep = round(state.epoch)
        if abs(state.epoch - ep) > 1e-6:      # stopped inside an epoch (--max-steps, --interrupt-at): no candidate
            return
        dst = Path(self.out) / f"ep{ep}"
        dst.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(dst))
        self.tok.save_pretrained(str(dst))
        logger.info(f"✅ epoch-{ep} adapter saved -> {dst}")


class MlflowExtraParams(TrainerCallback):
    """Log LoRA config + run provenance that HF's MLflowCallback misses (LoraConfig lives in the PEFT model,
    not TrainingArguments, so r/alpha/targets are otherwise untracked). Runs after MLflowCallback started the run."""

    def __init__(self, params):
        self.params = params

    def on_train_begin(self, args, state, control, **kwargs):
        try:
            import mlflow
            if mlflow.active_run():
                mlflow.log_params(self.params)
                logger.info(f"[mlflow] extra params logged: {self.params}")
        except Exception as e:  # never let tracking break training
            logger.warning(f"[mlflow] extra-params log skipped: {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/pipeline_config.yaml")
    ap.add_argument("--data", required=True, help="<variant>_train.jsonl of build_sft_variants.py")
    ap.add_argument("--model", default=STUDENT_MODEL_DEFAULT)  # dense, text-only, thinking (NOT the MM hybrid 3.5)
    ap.add_argument("--out", default="data/final/checkpoints/db_bahn_traj_lora")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-seq-len", type=int, default=32768,
                    help="an example of this length or more stops the start. Default: the context of the data generation, which "
                         "no episode can exceed")
    ap.add_argument("--seed", type=int, default=None, help="LoRA start values, order and dropout; default: seed of the config")
    ap.add_argument("--save-steps", type=int, default=100, help="how often the state for a restart is saved")
    ap.add_argument("--val-file", default=None, help="held-out val JSONL -> eval_loss (never in gradient)")
    ap.add_argument("--eval-steps", type=int, default=100)  # watches overfitting; the checkpoint is chosen on dev
    ap.add_argument("--attn", default=None,
                    help="attention impl; default = the hardware profile's sft.attn_implementation "
                         "(HW_PROFILE / --hw-profile). Falls back to sdpa if it fails to load; the impl in use "
                         "is logged to MLflow, so a fallback is visible in the run record")
    ap.add_argument("--hw-profile", default=None,
                    help="hardware profile (config/hardware/<name>.yaml); default $HW_PROFILE, else generic")
    ap.add_argument("--liger", action="store_true",
                    help="fused linear cross-entropy (Liger) -> no full-seq logit tensor; unlocks micro_batch>4 @12k")
    ap.add_argument("--grad-checkpointing", default="on", choices=["on", "off"],
                    help="recompute activations in the backward pass to save memory (default on). "
                         "off -> ~20-30%% faster if it fits (128GB unified) — throughput knob, no quality effect.")
    ap.add_argument("--keep-layers", type=int, default=0,
                    help=f"with checkpointing on: layers whose activations are kept for an example of {KEEP_LENGTH} tokens, "
                         "proportionally more for shorter ones. Faster, more memory, same result; ops/sft_run.sh test measures the value")
    ap.add_argument("--micro-batch", type=int, default=None, help="smoke: override config micro_batch_size")
    ap.add_argument("--grad-accum", type=int, default=None, help="smoke: override config gradient_accumulation_steps")
    ap.add_argument("--neftune", type=float, default=None,
                    help="NEFTune noise alpha (noisy input embeddings, train-time only, no serving cost); None=off")
    ap.add_argument("--train-context-turns", action="store_true",
                    help="opt-out: also take gradient on assistant turns BEFORE the last user message. "
                         "Those render think-less (Qwen3 template) — only for A/B measurements.")
    ap.add_argument("--save-epoch-adapters", action="store_true",
                    help="save adapter+tok to <out>/ep{N} at each epoch end (for per-epoch checkpoint selection)")
    ap.add_argument("--max-samples", type=int, default=None, help="smoke: a fixed random sample of this size")
    ap.add_argument("--stress-len", type=int, default=None,
                    help="smoke: the longest examples, each repeated up to this length: the memory of the longest possible one")
    ap.add_argument("--interrupt-at", type=int, default=None, help="smoke: stop after this step, to test the restart")
    ap.add_argument("--cpu", action="store_true", help="tests only: train on the CPU")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke: cap steps")
    ap.add_argument("--run-name", default=None, help="MLflow run name (default: traj_sft_<model>_<epochs>ep)")
    ap.add_argument("--no-mlflow", action="store_true", help="disable MLflow tracking (report_to=[])")
    args = ap.parse_args()

    # MLflow (HF-native via report_to): the training container sets MLFLOW_TRACKING_URI=file:///app/mlruns;
    # default the experiment here so it also works outside compose. Metrics/params are auto-logged by HF's
    # MLflowCallback every logging_steps. File-based logs (console/logs/*.log) stay the source of truth.
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "db_bahn_traj_sft")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # mlflow>=3.14 gates the file backend
    report_to = [] if args.no_mlflow else ["mlflow"]
    run_name = args.run_name or f"traj_sft_{Path(args.model).name}_{args.epochs:g}ep"

    config = load_config(args.config) if Path(args.config).exists() else {}
    t_cfg = config.get("training", {})
    lora_cfg = t_cfg.get("lora", {})
    seed = args.seed if args.seed is not None else config.get("seed", 42)
    set_seed(seed)
    torch.manual_seed(seed)

    if not args.cpu and not torch.cuda.is_available():
        raise SystemExit("no GPU visible")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # a restart must continue the same run: same data, same settings (--keep-layers does not change the result)
    run = {**{k: v for k, v in vars(args).items() if k not in ("interrupt_at", "no_mlflow", "run_name", "out", "keep_layers")}, "seed": seed,
           "training": t_cfg, "data_sha256": sha256(args.data), "val_sha256": sha256(args.val_file)}
    run = json.loads(json.dumps(run))
    if (out / "run.json").exists() and (old := json.loads((out / "run.json").read_text(encoding="utf-8"))) != run:
        raise SystemExit(f"{out} holds a run with other settings: {sorted(k for k in old.keys() | run.keys() if old.get(k) != run.get(k))}")
    (out / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")

    from peft import LoraConfig, TaskType, get_peft_model

    logger.info(f"Tokenizer/Model: {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token, tok.pad_token_id = tok.eos_token, tok.eos_token_id

    # pre-tokenize with assistant-only masks (shared by train + val)
    final_turns_only = not args.train_context_turns
    logger.info(f"context-turn masking: {'ON' if final_turns_only else 'OFF (--train-context-turns)'} — "
                f"gradient only on assistant turns after the last user message")

    def pretokenize(path, cap=None):
        exs = [json.loads(l) for l in open(path) if l.strip()]
        if cap and cap < len(exs):
            exs = random.Random(0).sample(exs, cap)
        # per-leg accounting: without it the effect of the masking is invisible (a single global mean
        # hides that db_bahn is untouched while AReaL loses ~78% of its trained tokens).
        feats, refused, mask_frac, srcs = [], [], [], Counter()
        legs = {}
        for ex in exs:
            ids, labels = build_masked_labels(tok, ex["messages"], final_turns_only=final_turns_only, tools=ex.get("tools"))
            if len(ids) >= args.max_seq_len or all(l == -100 for l in labels):
                refused.append(f"{(ex.get('_meta') or {}).get('task_id')} ({len(ids)} tokens)")
                continue
            feats.append({"input_ids": ids, "labels": labels, "length": len(ids)})  # length -> group_by_length
            src = (ex.get("_meta") or {}).get("mix_source", "unknown")
            srcs[src] += 1
            trained = sum(1 for l in labels if l != -100)
            mask_frac.append(trained / len(labels))
            st = legs.setdefault(src, Counter())
            st["n"] += 1
            st["fwd"] += len(ids)
            st["trained"] += trained
            # DIAGNOSTIC ONLY (no behaviour change): a last assistant turn without its own <think> gets
            # Qwen3's canonical empty "<think>\n\n</think>" wrapper (template `loop.last` branch).
            tail = ex["messages"][-1]
            if tail.get("role") == "assistant" and "<think>" not in (tail.get("content") or ""):
                st["empty_think_wrapper"] += 1
        if refused:
            raise SystemExit(f"{path}: {len(refused)} examples are too long or have no trained token, e.g. {refused[:5]}. None may be "
                             f"dropped, because that breaks its pair; --max-seq-len is {args.max_seq_len}")
        return feats, (sum(mask_frac) / max(1, len(mask_frac))), srcs, legs

    def log_legs(tag, legs):
        tot = max(1, sum(s["trained"] for s in legs.values()))
        for src, s in sorted(legs.items()):
            logger.info(f"  [{tag}] {src:8s} n={s['n']:6d} fwd={s['fwd']:10d} trained={s['trained']:9d} "
                        f"({100*s['trained']/s['fwd']:4.1f}% of own fwd, {100*s['trained']/tot:4.1f}% of gradient) "
                        f"empty-think-wrapper={s['empty_think_wrapper']}")

    feats, frac, mix_counts, legs = pretokenize(args.data, args.max_samples)
    logger.info(f"train examples -> {len(feats)}, longest {max(f['length'] for f in feats)} tokens; mean assistant-token frac {frac:.0%}; "
                f"mix {dict(mix_counts)}")
    log_legs("train", legs)
    if args.stress_len:
        feats = sorted(feats, key=lambda f: -f["length"])[:16]
        for f in feats:
            n = args.stress_len // f["length"] + 1
            f.update({k: (f[k] * n)[:args.stress_len] for k in ("input_ids", "labels")}, length=args.stress_len)
        if any(all(l == -100 for l in f["labels"]) for f in feats):
            raise SystemExit("--stress-len is too short: an example without a trained token measures nothing")
    ds = Dataset.from_list(feats)
    eval_ds, n_val = None, 0
    if args.val_file:
        vfeats, vfrac, _, _ = pretokenize(args.val_file, args.max_samples)
        eval_ds, n_val = Dataset.from_list(vfeats), len(vfeats)
        logger.info(f"val examples -> {len(vfeats)}; frac {vfrac:.0%}")

    from training_pipeline import hw_profile
    hw = hw_profile.load(args.hw_profile)
    args.attn = args.attn or hw["sft"]["attn_implementation"]
    device = "cpu" if args.cpu else "cuda"
    logger.info(f"Loading model (bf16, {device}, attn={args.attn}, hardware profile {hw['name']})...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, trust_remote_code=True, attn_implementation=args.attn,
            dtype=torch.bfloat16).to(device)
    except Exception as e:  # FA2 may be unbuilt for this GPU -> fallback, recorded as attn_in_use below
        logger.warning(f"attn={args.attn} load failed ({type(e).__name__}: {str(e)[:80]}); falling back to sdpa")
        model = AutoModelForCausalLM.from_pretrained(
            args.model, trust_remote_code=True, attn_implementation="sdpa",
            dtype=torch.bfloat16).to(device)
    logger.info(f"attn_implementation in use: {getattr(model.config, '_attn_implementation', '?')}")
    model.enable_input_require_grads()
    model.config.use_cache = False
    lora = LoraConfig(r=lora_cfg.get("r", 16), lora_alpha=lora_cfg.get("alpha", 32),
                      lora_dropout=lora_cfg.get("dropout", 0.05),
                      target_modules=lora_cfg.get("target_modules",
                                                  ["q_proj", "k_proj", "v_proj", "o_proj",
                                                   "gate_proj", "up_proj", "down_proj"]),
                      bias="none", task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    micro = args.micro_batch or t_cfg.get("micro_batch_size", 2)
    ta = TrainingArguments(
        output_dir=str(out / "trainer"),
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=args.grad_accum or t_cfg.get("gradient_accumulation_steps", 4),
        learning_rate=float(t_cfg.get("learning_rate", 2.0e-4)),
        lr_scheduler_type=t_cfg.get("lr_scheduler", "cosine"), warmup_ratio=0.03,
        bf16=True, gradient_checkpointing=(args.grad_checkpointing == "on"), logging_steps=5, logging_first_step=True, logging_nan_inf_filter=False,  # a NaN must show
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=2, use_cpu=args.cpu,
        # batches of similar length save padding, but mix less; without padding (micro-batch 1) there is nothing to save
        train_sampling_strategy="group_by_length" if micro > 1 else "random", length_column_name="length",
        eval_strategy=("steps" if eval_ds is not None else "no"), eval_steps=args.eval_steps, eval_on_start=eval_ds is not None,
        per_device_eval_batch_size=1, use_liger_kernel=args.liger, neftune_noise_alpha=args.neftune,
        report_to=report_to, run_name=run_name, seed=seed)
    # echo the EFFECTIVE knobs (read back from ta, not args) — proves what actually reached the trainer
    logger.info(f"[cfg] gradient_checkpointing={ta.gradient_checkpointing} "
                f"micro_batch={ta.per_device_train_batch_size} grad_accum={ta.gradient_accumulation_steps} "
                f"(eff {ta.per_device_train_batch_size * ta.gradient_accumulation_steps}) attn={args.attn} "
                f"liger={ta.use_liger_kernel} neftune={ta.neftune_noise_alpha} max_steps={ta.max_steps}")
    progress = Progress(out, sum(len(f["input_ids"]) for f in feats), args.interrupt_at)
    callbacks = [progress]
    if args.save_epoch_adapters:
        callbacks.append(EpochAdapterSaver(model, tok, args.out))
    if not args.no_mlflow:  # log the LoRA/provenance params HF's MLflowCallback misses
        extra = {"lora_r": lora_cfg.get("r", 16), "lora_alpha": lora_cfg.get("alpha", 32),
                 "lora_targets": len(lora.target_modules), "base_model": args.model,
                 "data_file": args.data, "train_n": len(feats), "val_n": n_val,
                 "longest": max(f["length"] for f in feats), "seed": seed, "data_sha256": run["data_sha256"], "hardware": f"{hw['name']}: {hw['gpu']}",
                 "attn_in_use": getattr(model.config, "_attn_implementation", "?"),
                 "final_turns_only": final_turns_only}
        extra.update({f"mix_{k}": v for k, v in mix_counts.items()})  # per-source composition of the mix
        extra.update({f"trained_tok_{k}": s["trained"] for k, s in legs.items()})  # gradient share per leg
        callbacks.append(MlflowExtraParams(extra))
    # Liger brings its own loss
    trainer = (Trainer if args.liger else SelectiveLossTrainer)(model=model, args=ta, train_dataset=ds, eval_dataset=eval_ds,
                                                               data_collator=TrajSFTCollator(tok), callbacks=callbacks)
    if args.grad_checkpointing == "on":
        trainer.keep_layers = args.keep_layers
    logger.info(f"keep_layers={args.keep_layers}")
    logger.info(f"Training: {len(feats)} traces, {args.epochs} epochs, "
                f"eff.batch {ta.per_device_train_batch_size * ta.gradient_accumulation_steps}")
    resume = last_checkpoint(out / "trainer")
    logger.info(f"continuing from {resume}" if resume else "starting from the beginning")
    trainer.train(resume_from_checkpoint=resume)
    progress.write(trainer.state)
    if trainer.state.global_step < trainer.state.max_steps:
        logger.info(f"stopped at step {trainer.state.global_step} of {trainer.state.max_steps}; the same command continues")
        return

    if args.save_epoch_adapters:
        missing = [n for n in range(1, int(args.epochs) + 1) if not (out / f"ep{n}/adapter_config.json").exists()]
        if missing and args.max_steps < 0:
            raise SystemExit(f"no adapter was saved for epoch {missing}")
    else:
        model.save_pretrained(str(out))
        tok.save_pretrained(str(out))
    (out / "done").touch()
    logger.info(f"training complete -> {out}")


if __name__ == "__main__":
    main()
