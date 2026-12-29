"""
tests/test_rl_update.py
=======================
The mathematics of one RL update on the CPU with a tiny random model (training_pipeline/rl_update.py). Needs torch, transformers and peft
(requirements/sft.lock.txt).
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
from training_pipeline import rl_update  # noqa: E402
from training_pipeline.rl_core import load  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
S = load("sft_rl")[0]
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("rl") / "model"
    torch.manual_seed(0)
    transformers.Qwen3ForCausalLM(transformers.Qwen3Config(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                                          num_key_value_heads=1, head_dim=16)).save_pretrained(d)
    return d


def usual_logprobs(model, ids):
    """log p of every token after the first, from the full logits."""
    logits = model(input_ids=torch.tensor([ids])).logits[0, :-1].float()
    return torch.log_softmax(logits, -1).gather(1, torch.tensor(ids[1:])[:, None]).squeeze(1)


def batch(model, step=1, lr=1e-2, settings=S):
    seqs = []
    for i, adv in enumerate((0.5, -0.5)):
        ids = [(7 * i + 3 * k) % 290 for k in range(40)]
        with torch.no_grad():
            lp = usual_logprobs(model, ids)
        seqs.append({"ids": ids, "advantage": adv, "logprobs": [None if k < 10 or 20 <= k < 25 else lp[k - 1].item() for k in range(40)]})
    return {"step": step, "lr": lr, "seed": 42, "settings": settings, "tokens": 100, "sequences": seqs}


def test_gradient_equals_the_usual_formula(tiny, monkeypatch):
    monkeypatch.setattr(rl_update, "CHUNK", 7)      # several pieces
    model = rl_update.load_model(str(tiny), "cpu", S, TARGETS, None, 1)
    for n, p in model.named_parameters():      # not at the start, where the KL is zero
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.02)
    b = batch(model)
    res = rl_update.run(model, b, "cpu")
    got = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    model.zero_grad()
    total = 0.0
    for s in b["sequences"]:
        at = [i for i, x in enumerate(s["logprobs"]) if x is not None]
        with torch.no_grad(), model.disable_adapter():
            ref = usual_logprobs(model, s["ids"])[[i - 1 for i in at]]
        lp = usual_logprobs(model, s["ids"])[[i - 1 for i in at]]
        d = ref - lp
        total = total + (-s["advantage"] * lp + S["kl_coef"] * (d.exp() - d - 1)).sum() / 100
    total.backward()
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.allclose(got[n], p.grad, atol=1e-6, rtol=1e-3), n
    assert res["gap"] < 1e-4 < res["gap_start"] and res["kl"] > 0


def step(tiny, out, b, previous=None, ok=True):
    out.mkdir(parents=True, exist_ok=True)
    (out / "batch.json").write_text(json.dumps(b))
    r = subprocess.run([sys.executable, "training_pipeline/rl_update.py", "--cpu", "--model", str(tiny), "--step-dir", str(out),
                        *(["--previous", str(previous)] if previous else [])], cwd=REPO, capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "2"})
    assert (r.returncode == 0) == ok, r.stderr
    return json.loads((out / "update.json").read_text()) if ok else r.stderr


def weights(folder):
    from safetensors.torch import load_file
    return load_file(str(folder / "adapter/adapter_model.safetensors"))


def test_updates_raise_good_and_lower_bad_attempts_and_can_be_repeated(tiny, tmp_path):
    from peft import PeftModel
    start = transformers.AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float32)
    b = batch(start)
    res = step(tiny, tmp_path / "1", b)
    assert res["gap"] < 1e-3 and res["kl"] == pytest.approx(0, abs=1e-6) and res["grad_norm"] > 0
    step(tiny, tmp_path / "2", {**b, "step": 2}, tmp_path / "1")
    step(tiny, tmp_path / "2b", {**b, "step": 2}, tmp_path / "1")
    a, c, one = weights(tmp_path / "2"), weights(tmp_path / "2b"), weights(tmp_path / "1")
    assert all(torch.equal(a[k], c[k]) for k in a) and any(not torch.equal(a[k], one[k]) for k in a)
    new = PeftModel.from_pretrained(start, str(tmp_path / "2/adapter"))
    good, bad = (usual_logprobs(new, s["ids"])[[i - 1 for i, x in enumerate(s["logprobs"]) if x is not None]].sum().item()
                 - sum(x for x in s["logprobs"] if x is not None) for s in b["sequences"])
    assert good > 0 > bad


def test_a_step_without_a_signal_changes_nothing(tiny, tmp_path):
    start = transformers.AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float32)
    step(tiny, tmp_path / "1", batch(start))
    step(tiny, tmp_path / "2", {**batch(start, 2), "sequences": []}, tmp_path / "1")
    a, b = weights(tmp_path / "1"), weights(tmp_path / "2")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_a_broken_number_saves_nothing(tiny, tmp_path):
    start = transformers.AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float32)
    b = batch(start)
    b["sequences"][0]["advantage"] = float("nan")
    assert "not a number" in step(tiny, tmp_path / "1", b, ok=False) and not (tmp_path / "1/adapter").exists()
