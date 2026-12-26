"""
tests/test_train_traj.py
========================
The SFT training end to end on the CPU with a tiny random Qwen3 model and the real tokenizer: the loss equals the usual one, the
split into micro-batches does not matter, a restart gives the result of an uninterrupted run, and no example is lost silently.
Needs torch, transformers, peft and datasets (requirements/sft.lock.txt; CI job collator-test). SFT_TEST_TOKENIZER names a local
tokenizer; default: the one of the student.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("datasets")
from data_pipeline.common import STUDENT_MODEL_DEFAULT  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TOOLS = [{"type": "function", "function": {"name": "close_order", "description": "Closes an order.", "parameters": {
    "type": "object", "properties": {"order": {"type": "string"}}}}}]


def row(i: int) -> dict:
    def call(order):
        return {"id": order, "type": "function", "function": {"name": "close_order", "arguments": {"order": order}}}
    return {"messages": [
        {"role": "system", "content": "You close orders."}, {"role": "user", "content": f"Close order {i}." + " Thanks." * (i % 5 * 9)},
        {"role": "assistant", "content": f"<think>\nOrder {i}.\n</think>\n\n<plan>\n1. close | expect: closed\n</plan>",
         "tool_calls": [call(f"A{i}"), call("ALTERED")], "mask": {"calls": [1]}},
        {"role": "tool", "tool_call_id": f"A{i}", "content": "{}"}, {"role": "tool", "tool_call_id": "ALTERED", "content": "{}"},
        {"role": "assistant", "content": f'<think>\nDone.\n</think>\n\n<check step="1">ok</check>\nOrder {i} is closed.'}],
        "tools": TOOLS, "_meta": {"task_id": f"t{i}", "mix_source": "full"}}


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("sft")
    tok = transformers.AutoTokenizer.from_pretrained(os.environ.get("SFT_TEST_TOKENIZER") or STUDENT_MODEL_DEFAULT)
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, tie_word_embeddings=True))
    model.save_pretrained(d / "model")
    tok.save_pretrained(d / "model")
    for name, ids in (("train", range(22)), ("val", range(30, 33))):
        (d / f"{name}.jsonl").write_text("\n".join(json.dumps(row(i)) for i in ids), encoding="utf-8")
    config = (REPO / "config/pipeline_config.yaml").read_text(encoding="utf-8")
    assert "dropout: 0.05" in config
    (d / "no_dropout.yaml").write_text(config.replace("dropout: 0.05", "dropout: 0.0"), encoding="utf-8")
    return d


def train(work: Path, out: str, *flags: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "training_pipeline/train_traj.py", "--cpu", "--no-mlflow", "--model", str(work / "model"),
                           "--data", str(work / "train.jsonl"), "--out", str(work / out), "--attn", "sdpa", *flags],
                          cwd=REPO, capture_output=True, text=True, timeout=600,
                          env={**os.environ, "PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"})


def adapter(folder: Path) -> dict:
    from safetensors.torch import load_file
    return load_file(str(folder / "adapter_model.safetensors"))


def distance(a: dict, b: dict) -> float:
    assert a.keys() == b.keys()
    return max((a[k] - b[k]).abs().max().item() for k in a)


def test_loss_at_the_trained_positions_equals_the_usual_loss(work):
    from training_pipeline.collator_multiturn import TrajSFTCollator, build_masked_labels
    from training_pipeline.train_traj import SelectiveLossTrainer
    tok = transformers.AutoTokenizer.from_pretrained(work / "model")
    model = transformers.AutoModelForCausalLM.from_pretrained(work / "model", dtype=torch.float32)
    feats = [dict(zip(("input_ids", "labels"), build_masked_labels(tok, row(i)["messages"], tools=TOOLS))) for i in (1, 4)]
    batch = TrajSFTCollator(tok)(feats)
    n = (batch["labels"][:, 1:] != -100).sum()
    selective = SelectiveLossTrainer.compute_loss(None, model, batch)
    assert torch.allclose(selective, model(**batch).loss, atol=1e-5)
    assert torch.allclose(SelectiveLossTrainer.compute_loss(None, model, batch, num_items_in_batch=2 * n), selective / 2)


def test_training_is_the_same_with_another_split_and_after_a_restart(work):
    base = ("--config", str(work / "no_dropout.yaml"), "--epochs", "2", "--save-epoch-adapters")
    runs = {"whole": ("--micro-batch", "1", "--grad-accum", "4", "--neftune", "5", "--config", "config/pipeline_config.yaml"),
            "split": ("--micro-batch", "1", "--grad-accum", "4", "--neftune", "5", "--config", "config/pipeline_config.yaml", "--save-steps", "3")}
    for name, flags in runs.items():
        extra = ("--save-steps", "3") if name == "whole" else ("--interrupt-at", "8")
        r = train(work, name, *base, "--val-file", str(work / "val.jsonl"), *flags, *extra)
        assert r.returncode == 0, r.stderr[-3000:]
    # 22 examples, 4 per step: 6 steps per epoch, the last one with only 2; stopped at step 8, the last state is from step 6
    assert not (work / "split/done").exists() and not (work / "split/ep2").exists() and (work / "split/ep1").exists()
    r = train(work, "split", *base, "--val-file", str(work / "val.jsonl"), *runs["split"])
    assert r.returncode == 0 and "continuing from" in r.stderr, r.stderr[-3000:]
    for ep in ("ep1", "ep2"):
        assert distance(adapter(work / "whole" / ep), adapter(work / "split" / ep)) == 0
    assert distance(adapter(work / "whole/ep1"), adapter(work / "whole/ep2")) > 0
    stats = json.loads((work / "whole/stats.json").read_text())
    assert stats["global_step"] == stats["max_steps"] == 12 and [x for x in stats["log"] if "eval_loss" in x]
    r = train(work, "split", *base, *runs["split"], "--seed", "7")
    assert r.returncode != 0 and "other settings" in r.stderr and "seed" in r.stderr


def test_kept_layers_change_the_time_and_not_the_result(work):
    # with dropout and noise, as in the real training; 32,768 / length: 1 keeps every layer of these short examples
    for name, keep in (("keep0", "0"), ("keep1", "1")):
        r = train(work, name, "--epochs", "1", "--micro-batch", "1", "--grad-accum", "4", "--neftune", "5", "--keep-layers", keep)
        assert r.returncode == 0 and f"keep_layers={keep}" in r.stderr, r.stderr[-3000:]
    assert distance(adapter(work / "keep0"), adapter(work / "keep1")) == 0


def test_kept_layers_follow_the_length():
    from transformers.modeling_layers import GradientCheckpointingLayer
    from training_pipeline.train_traj import KEEP_LENGTH, SelectiveLossTrainer
    model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size=50, hidden_size=8, intermediate_size=8, num_hidden_layers=6, num_attention_heads=1, num_key_value_heads=1, head_dim=8))
    model.gradient_checkpointing_enable()
    model.train()
    trainer = SelectiveLossTrainer.__new__(SelectiveLossTrainer)
    trainer.keep_layers = 1
    layers = [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]
    assert len(layers) == 6
    for length, kept in ((KEEP_LENGTH // 4, 4), (KEEP_LENGTH // 4 + 1, 3), (KEEP_LENGTH // 16, 6), (KEEP_LENGTH // 3, 3)):
        ids = torch.ones(1, length, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        labels[0, 5] = 1
        with torch.no_grad():
            trainer.compute_loss(model, {"input_ids": ids, "labels": labels})
        assert [m.gradient_checkpointing for m in layers] == [False] * kept + [True] * (6 - kept)


def test_micro_batches_weigh_every_token_the_same(work):
    # one step over all examples, so that the order plays no part; SGD-like comparison of the first update
    for name, micro, accum in (("m1", 1, 22), ("m11", 11, 2)):
        r = train(work, name, "--config", str(work / "no_dropout.yaml"), "--epochs", "1", "--micro-batch", str(micro), "--grad-accum", str(accum))
        assert r.returncode == 0, r.stderr[-3000:]
    a, b = (json.loads((work / n / "stats.json").read_text())["log"][0] for n in ("m1", "m11"))
    assert a["loss"] == pytest.approx(b["loss"], rel=2e-3) and a["grad_norm"] == pytest.approx(b["grad_norm"], rel=2e-2)


def test_no_example_is_lost_silently(work):
    r = train(work, "short", "--epochs", "1", "--max-seq-len", "200")
    assert r.returncode != 0 and "None may be dropped" in r.stderr
    r = train(work, "none", "--epochs", "1", "--val-file", str(work / "missing.jsonl"))
    assert r.returncode != 0


def test_stress_length(work):
    r = train(work, "stress", "--stress-len", "700", "--max-steps", "1", "--micro-batch", "1", "--grad-accum", "2")
    assert r.returncode == 0 and "longest" in r.stderr, r.stderr[-3000:]
    assert json.loads((work / "stress/stats.json").read_text())["tokens_per_epoch"] == 16 * 700


def test_the_merged_adapter_answers_like_the_trained_model(work):
    r = train(work, "merge", "--epochs", "1", "--micro-batch", "1", "--grad-accum", "4")
    assert r.returncode == 0, r.stderr[-3000:]
    m = subprocess.run([sys.executable, "serving/merge_adapter.py", "--adapter-path", str(work / "merge"), "--output-path", str(work / "merged")],
                       cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": ""})
    assert m.returncode == 0, m.stderr[-3000:]
    from peft import PeftModel
    load = transformers.AutoModelForCausalLM.from_pretrained
    ids = torch.arange(100, 140)[None]
    trained = PeftModel.from_pretrained(load(work / "model", dtype=torch.float32), work / "merge")(ids).logits
    merged, base = (load(work / d, dtype=torch.float32)(ids).logits for d in ("merged", "model"))
    assert (trained - merged).abs().max() < 0.2 * (trained - base).abs().max()
    a, b = (transformers.AutoTokenizer.from_pretrained(work / d) for d in ("model", "merged"))
    msgs = row(1)["messages"]
    msgs = [{k: v for k, v in m.items() if k != "mask"} for m in msgs]
    assert a.apply_chat_template(msgs, tools=TOOLS, tokenize=False) == b.apply_chat_template(msgs, tools=TOOLS, tokenize=False)


def test_a_broken_training_stops(tmp_path):
    from types import SimpleNamespace
    from training_pipeline.train_traj import Progress
    state = SimpleNamespace(global_step=100, max_steps=1200, epoch=.1, log_history=[{"eval_loss": 1.0}])
    p = Progress(tmp_path, 1, None)
    p.on_log(None, state, None, logs={"loss": .9, "grad_norm": 1.0})
    p.on_log(None, state, None, logs={"eval_loss": 1.1})
    for bad in ({"loss": float("nan")}, {"grad_norm": float("inf")}, {"eval_loss": 1.3}):
        with pytest.raises(SystemExit):
            p.on_log(None, state, None, logs=bad)
