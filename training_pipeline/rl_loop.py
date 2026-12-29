"""
training_pipeline/rl_loop.py
============================
RL (GRPO) of the student (spec: docs/rl-training.md). Per step: the current model attempts 16 tickets eight times each with the harness of
the evaluation (sdg_pipeline/db_bahn/rollout.py, one attempt, no retries), the reward of the condition is computed, and rl_update.py updates
the LoRA adapter. Runs in the tau2 environment; ops/rl_run.sh starts it and provides the paths.

    PYTHONPATH=. python training_pipeline/rl_loop.py --condition sft_rl --seed 42 --model START --out RUN \\
        --vllm VENV/bin/vllm --train-python VENV/bin/python --port 8000

RUN/run.json        settings; another setting in the same folder is refused
RUN/steps/0007/     episodes.jsonl (every attempt with messages, score, reward), adapter, update.json (written last: the step is complete)
RUN/stats.jsonl     one line per step
RUN/done            all updates are finished

The same command continues after a stop: complete steps stay, and of an incomplete one the finished attempts are used again.
The model server sleeps during the update, which frees the card. If that does not work or the update runs out of memory, the server is stopped
and started again instead: slower, same result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from agent_format.harness import parse_aids
from ops.lib.setup_flags import frozen_aids
from sdg_pipeline.db_bahn.action_injection import MARK
from sdg_pipeline.db_bahn.rollout import make_teacher_call, run_rollout
from sdg_pipeline.db_bahn.tau2_domain.environment import DATA_DIR
from training_pipeline.rl_core import CONFIG, advantages, learning_rate, load, reward, sequences, ticket_plan

KEEP_STATES = 2      # adapters and optimizer states kept for a restart, besides the saved candidates


def write(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def lines(path: Path) -> list[dict]:
    """A killed run may leave half a line at the end; it is ignored."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def server_failed(e: dict) -> bool:
    """A refused request (HTTP 400) after the first one means that the context is full, which is the fault of the attempt and ends it unsolved,
    as in the evaluation. Every other failed request is one of the server and must not count as a bad attempt."""
    return e["finish"].startswith("teacher_error") and not ("HTTP 400" in e["finish"] and e["turns"])


class Server:
    """vLLM with the starting model and, from the second step on, the current adapter."""

    def __init__(self, a, s: dict):
        self.a, self.s, self.proc, self.name, self.can_sleep = a, s, None, None, True
        self.api = f"http://127.0.0.1:{a.port}"
        self.log = a.out / "vllm.log"

    def post(self, path: str, body: dict | None = None, timeout: float = 600) -> None:
        r = httpx.post(self.api + path, json=body, timeout=timeout, trust_env=False)
        if r.status_code >= 400:
            raise RuntimeError(f"{path}: HTTP {r.status_code} {r.text[:200]}")

    def start(self) -> None:
        cmd = [self.a.vllm, "serve", str(self.a.model), "--dtype", "bfloat16", "--served-model-name", "start", "--max-model-len",
               str(self.s["context"]), "--gpu-memory-utilization", str(self.a.gpu_share), "--max-num-seqs", str(self.a.concurrency),
               "--host", "127.0.0.1", "--port", str(self.a.port), "--enable-lora", "--max-lora-rank", str(self.s["lora"]["r"]),
               "--enable-sleep-mode"]
        env = {**os.environ, "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True", "VLLM_SERVER_DEV_MODE": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
        with open(self.log, "ab") as log:
            self.proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        self.name = None
        t0 = time.time()
        while time.time() - t0 < 1200:
            if self.proc.poll() is not None:
                break
            try:
                if httpx.get(self.api + "/health", timeout=10, trust_env=False).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(self.a.poll)
        self.stop()
        raise SystemExit(f"the model server did not start, see {self.log}")

    def stop(self) -> None:
        if self.proc is None:
            return
        for sig, wait in ((signal.SIGTERM, 60), (signal.SIGKILL, 30)):
            try:
                os.killpg(self.proc.pid, sig)
                self.proc.wait(wait)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        self.proc = None

    def sleep(self) -> None:
        """Frees the card for the update."""
        if self.can_sleep:
            try:
                return self.post("/sleep?level=1")
            except (httpx.HTTPError, RuntimeError) as e:
                self.no_sleep(f"{type(e).__name__}: {e}")
        self.stop()

    def no_sleep(self, why: str) -> None:
        self.can_sleep = False
        print(f"the server is restarted for every step from now on, because sleeping failed ({why[:200]})", flush=True)

    def ready(self, adapter: Path | None, step: int) -> str:
        """Awake, with exactly this adapter -> the model name for the requests. Every adapter gets a name of its own: vLLM keeps computed
        prompts per name, and those of the old weights must not be used again."""
        if self.proc is not None:
            try:
                self.post("/wake_up")
                if self.name:
                    self.post("/v1/unload_lora_adapter", {"lora_name": self.name})
                    self.name = None
            except (httpx.HTTPError, RuntimeError) as e:
                self.no_sleep(f"{type(e).__name__}: {e}")
                self.stop()
        if self.proc is None:
            self.start()
        if adapter is None:
            return "start"
        self.post("/v1/load_lora_adapter", {"lora_name": f"step{step}", "lora_path": str(adapter.resolve())})
        self.name = f"step{step}"
        return self.name


class Loop:
    def __init__(self, a):
        self.a = a
        self.s, self.c = load(a.condition, a.config)
        for k in ("steps", "save_every", "tickets_per_step", "learning_rate", "warmup_steps"):      # the GPU test only
            if getattr(a, k) is not None:
                self.s[k] = getattr(a, k)
        self.tasks = {t["id"]: t for t in json.loads((DATA_DIR / "tasks.json").read_text(encoding="utf-8"))}
        self.keys = json.loads((DATA_DIR / "answer_keys.json").read_text(encoding="utf-8"))
        splits = json.loads((DATA_DIR / "split_tasks.json").read_text(encoding="utf-8"))
        self.plan = ticket_plan(splits, self.keys, self.s["steps"], self.s["tickets_per_step"], a.seed, self.c.get("clean_tickets", False))
        allowed = set(splits["rl_train"]) | (set(splits["rl_extra_clean"]) if self.c.get("clean_tickets") else set())
        if off := {t for step in self.plan for t in step} - allowed:
            raise SystemExit(f"{len(off)} tickets are not from the RL split")
        self.aids = parse_aids("react") if self.c.get("react") else frozen_aids()
        self.server = Server(a, self.s)
        self.lock = threading.Lock()
        self.updating = None

    def check_run(self) -> None:
        """A restart must continue the same run."""
        pool = hashlib.sha256()
        for f in ("tasks.json", "answer_keys.json", "db.json", "split_tasks.json"):
            pool.update((DATA_DIR / f).read_bytes())
        run = json.loads(json.dumps({"condition": self.a.condition, "definition": self.c, "settings": self.s, "seed": self.a.seed, "aids": self.aids,
                                     "model": str(self.a.model), "pool_sha256": pool.hexdigest(), "plan": self.plan}))
        f = self.a.out / "run.json"
        if f.exists():
            old = json.loads(f.read_text(encoding="utf-8"))
            if old != run:
                raise SystemExit(f"{self.a.out} holds a run with other settings: {sorted(k for k in old.keys() | run.keys() if old.get(k) != run.get(k))}")
        else:
            write(f, run)

    # --- attempts ---------------------------------------------------------------------------------------------------
    def attempt(self, step: int, tid: str, sample: int, model: str) -> dict:
        s, key = self.s, self.keys[tid]
        cfg = {"api_base": self.server.api + "/v1", "model": model, "api_key": "local", "max_tokens": s["max_tokens_per_turn"],
               "temperature": s["temperature"], "top_p": s["top_p"], "top_k": s["top_k"], "min_p": 0.0, "presence_penalty": 0.0,
               "enable_thinking": True, "native_tools": True, "tool_parser": "client", "harness": self.aids, "record_tokens": True,
               "seed": self.a.seed}
        call = make_teacher_call(cfg, timeout=1800, seed_key=("rl", step, tid, sample))
        res = run_rollout(self.tasks[tid], key, call, s["max_turns"], 1800, native=True, harness=self.aids)
        # without the answer of the assistant that belongs to it, a request has no place in the trajectory; there is one answer per request
        answers = [m for m in res["messages"] if m["role"] == "assistant"]
        if len(answers) != len(call.tokens):
            raise SystemExit(f"{tid}: {len(answers)} answers but {len(call.tokens)} recorded requests")
        altered = {i for i, m in enumerate(answers) if m.get(MARK)}
        return {"task_id": tid, "sample": sample, "template": key["template"], "finish": res["finish_reason"], "wall_s": res["wall_s"],
                "reward": reward(self.c["reward"], res["score"], res["messages"], key), "score": res["score"], "messages": res["messages"],
                "turns": call.tokens, "altered": sorted(altered)}

    def attempts(self, step: int, folder: Path, adapter: Path | None) -> list[dict]:
        raw = folder / "attempts.jsonl"
        order = [(t, k) for t in self.plan[step - 1] for k in range(self.s["attempts"])]
        for round_ in range(4):
            done = {(e["task_id"], e["sample"]): e for e in lines(raw)}
            todo = [x for x in order if x not in done]
            if not todo:
                return [done[x] for x in order]
            if round_ == 3:
                raise SystemExit(f"step {step}: {len(todo)} attempts failed three times because of the model server, see {self.server.log}")
            if round_:      # a crashed server answers nothing any more
                print(f"step {step}: {len(todo)} attempts are repeated after a failure of the server", flush=True)
                self.server.stop()
            model = self.server.ready(adapter, step)
            broken = threading.Event()
            if raw.exists() and not raw.read_bytes().endswith(b"\n"):
                with open(raw, "ab") as f:
                    f.write(b"\n")
            with open(raw, "a", encoding="utf-8") as f, ThreadPoolExecutor(self.a.concurrency) as pool:
                def work(x):
                    if broken.is_set():
                        return
                    try:
                        e = self.attempt(step, *x, model)
                    except BaseException:
                        broken.set()      # an error of the program: the other attempts need not be finished first
                        raise
                    if server_failed(e):
                        print(f"step {step}, {x[0]}: {e['finish']}", flush=True)
                        return broken.set()
                    with self.lock:
                        f.write(json.dumps(e, ensure_ascii=False) + "\n")
                        f.flush()
                for r in [pool.submit(work, x) for x in todo]:
                    r.result()

    # --- update -----------------------------------------------------------------------------------------------------
    def update(self, step: int, folder: Path, episodes: list[dict]) -> dict:
        n = self.s["attempts"]
        seqs, tokens, informative, n_all, total_len = [], 0, 0, 0, 0
        for g in range(0, len(episodes), n):
            group = episodes[g:g + n]
            adv = advantages([e["reward"] for e in group])
            informative += any(adv)
            for e, x in zip(group, adv):
                parts = sequences(e["turns"], set(e["altered"])) if e["turns"] else []
                n_all += len(parts)
                tokens += sum(v is not None for p in parts for v in p["logprobs"])
                if x:
                    seqs += [{**p, "advantage": x} for p in parts]
                    total_len += sum(len(p["ids"]) for p in parts)
        write(folder / "batch.json", {"step": step, "lr": learning_rate(self.s, step), "seed": self.a.seed, "settings": self.s,
                                      "tokens": max(1, tokens), "sequences": seqs})
        cmd = [self.a.train_python, "training_pipeline/rl_update.py", "--model", str(self.a.model), "--step-dir", str(folder)]
        if step > 1:
            cmd += ["--previous", str(self.folder(step - 1))]
        if self.a.cpu:
            cmd.append("--cpu")
        (folder / "update.json").unlink(missing_ok=True)
        self.server.sleep()
        log = self.a.out / "update.log"
        for _ in range(2):
            before = log.stat().st_size if log.exists() else 0
            with open(log, "ab") as f:
                rc = self.child(cmd, f)
            if rc == 0 and (folder / "update.json").exists():
                break
            with open(log, "rb") as f:
                f.seek(before)
                text = f.read().decode(errors="replace")
            if "OutOfMemoryError" not in text or self.server.proc is None:
                raise SystemExit(f"step {step}: the update failed: {text.strip().splitlines()[-1] if text.strip() else rc}; details: {log}")
            self.server.no_sleep("the update ran out of memory next to the sleeping server")
            self.server.stop()
        res = json.loads((folder / "update.json").read_text(encoding="utf-8"))
        return {**res, "informative_groups": informative / (len(episodes) // n), "sequences_per_attempt": n_all / len(episodes),
                "trained_tokens": tokens, "forward_tokens": total_len, "longest": max((len(x["ids"]) for x in seqs), default=0)}

    def child(self, cmd: list[str], log) -> int:
        self.updating = subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
        rc = self.updating.wait()
        self.updating = None
        return rc

    def quit(self, *_) -> None:
        """A stop from outside: at once, without waiting for the running attempts. Everything finished is already on disk."""
        if self.updating:
            self.updating.kill()
        self.server.stop()
        os._exit(143)

    def stress(self, tokens: int) -> dict:
        """GPU test: the memory of an update with an attempt of this length, next to the sleeping server."""
        self.server.ready(None, 0)
        self.server.sleep()
        out = self.a.out / "stress.json"
        out.unlink(missing_ok=True)
        cmd = [self.a.train_python, "training_pipeline/rl_update.py", "--model", str(self.a.model), "--stress", str(tokens), "--out", str(out)]
        slept = self.server.proc is not None
        with open(self.a.out / "update.log", "ab") as f:
            ok = self.child(cmd + ["--cpu"] * self.a.cpu, f) == 0
        res = {**(json.loads(out.read_text()) if ok else {}), "ok": ok, "tokens": tokens, "server_slept": slept}
        write(out, res)
        return res

    def folder(self, step: int) -> Path:
        return self.a.out / "steps" / f"{step:04d}"

    def tidy(self, step: int) -> None:
        for old in range(1, step - KEEP_STATES + 1):
            f = self.folder(old)
            (f / "optimizer.pt").unlink(missing_ok=True)
            if old % self.s["save_every"] and (f / "adapter").exists():
                shutil.rmtree(f / "adapter")

    def run(self) -> None:
        self.check_run()
        stats = self.a.out / "stats.jsonl"
        for step in range(1, self.s["steps"] + 1):
            folder = self.folder(step)
            if (folder / "stats.json").exists():
                continue
            if self.a.stop_after and step > self.a.stop_after:
                print(f"stopped before step {step}; the same command continues")
                return
            folder.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            episodes = self.attempts(step, folder, self.folder(step - 1) / "adapter" if step > 1 else None)
            t1 = time.time()
            row = self.update(step, folder, episodes)
            if row.get("gap", 0) > self.a.max_gap:
                raise SystemExit(f"step {step}: the server and the training disagree about the probabilities (mean difference {row['gap']:.3f}). "
                                 "The training would learn from attempts of another model")
            mean = lambda f: sum(f(e) for e in episodes) / len(episodes)      # noqa: E731
            row = {"step": step, "lr": learning_rate(self.s, step), "reward": mean(lambda e: e["reward"]), "solved": mean(lambda e: e["score"]["outcome_score"]),
                   "format_valid": mean(lambda e: e["score"]["format_valid"]), "zero_reward": mean(lambda e: e["reward"] == 0),
                   "check_score": mean(lambda e: e["score"]["check_score"]), "miss_rate": mean(lambda e: e["score"]["miss_rate"]),
                   "false_alarm_rate": mean(lambda e: e["score"]["false_alarm_rate"]), "cut_off": mean(lambda e: e["finish"] == "truncated"),
                   "context_full": mean(lambda e: e["finish"].startswith("teacher_error")),
                   "verifier_errors": sum(str(e["score"].get("error") or "").startswith("verifier_exception") for e in episodes),
                   "attempt_seconds": round(t1 - t0, 1), "update_seconds": round(time.time() - t1, 1), **row}
            with open(folder / "episodes.jsonl", "w", encoding="utf-8") as f:
                for e in episodes:      # the tokens are only needed for the update
                    f.write(json.dumps({k: v for k, v in e.items() if k != "turns"}, ensure_ascii=False) + "\n")
            write(folder / "stats.json", row)
            (folder / "attempts.jsonl").unlink()
            (folder / "batch.json").unlink()
            stats.write_text("".join(json.dumps(json.loads((self.folder(i) / "stats.json").read_text())) + "\n" for i in range(1, step + 1)))
            self.tidy(step)
            print(f"step {step} of {self.s['steps']}: reward {row['reward']:.3f}, solved {row['solved']:.1%}, format-valid {row['format_valid']:.1%}, "
                  f"groups with a signal {row['informative_groups']:.0%}, {row['attempt_seconds']:.0f} + {row['update_seconds']:.0f} s", flush=True)
        (self.a.out / "done").touch()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, required=True, help="order of the tickets, sampling, start values of the adapter")
    ap.add_argument("--model", type=Path, required=True, help="the model the RL starts from (merged)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vllm", required=True)
    ap.add_argument("--train-python", required=True, help="python of the SFT environment")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--gpu-share", type=float, default=0.85)
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--poll", type=float, default=3.0)
    ap.add_argument("--max-gap", type=float, default=0.2, help="largest mean difference of log p between server and training")
    ap.add_argument("--stop-after", type=int, default=None, help="GPU test: end after this step, to test the restart")
    for k, t in (("steps", int), ("save-every", int), ("tickets-per-step", int), ("learning-rate", float), ("warmup-steps", int)):
        ap.add_argument(f"--{k}", type=t, default=None, help="GPU test only; default: config/rl.yaml")
    ap.add_argument("--stress", type=int, default=None, help="GPU test: only the memory of an update with an attempt of this length -> stress.json")
    ap.add_argument("--cpu", action="store_true", help="tests only")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    loop = Loop(a)
    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(s, loop.quit)
    try:
        if a.stress:
            print(json.dumps(loop.stress(a.stress)))
        else:
            loop.run()
    finally:
        loop.server.stop()


if __name__ == "__main__":
    main()
