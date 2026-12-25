"""
ops/harness_selection.py
========================
Runs the selection of the harness aids and the sampling from start to end (docs/harness-selection.md): starts and stops the
model server, makes every run, applies the rules of evaluation/harness_selection.py between the stages and packs
the result. Started by ops/smoke/harness_selection.sh, which knows the paths of the H100 machine.

    python ops/harness_selection.py --work WORK --data POOL --student MODEL --teacher MODEL --vllm .../bin/vllm

Stages (one swap of the model):
    0  a few tickets with every setting: does each aid reach the model?
    1  sampling: three settings, small model
    2  each change alone against the plain harness, and three reference runs that cannot be adopted
    3  the adopted changes together, then backward elimination
    4  the large model: plain harness at two temperatures, and the chosen setup

Continues when started again with the same WORK: finished rollouts are kept, a record with a server error is repeated, and
every decision is computed again from the stored runs, so it comes out the same. Only dev tickets are used.

WORK/progress.txt    what is running and how much is left
WORK/runs/           all rollouts        WORK/rows/   the same as compact rows, from which the rules can be repeated
WORK/chosen.json     the chosen setup    WORK/report.md, result.json
WORK/harness_results.tgz   the file to send back: report, rows, times, logs and some complete rollouts of every run
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from evaluation import harness_selection as rules  # noqa: E402

SEED = 42
K, K_REFERENCE, K_TEACHER = 3, 2, 2
CHECK_TICKETS = 8
MAX_PASSES = 6             # repetitions of the records with a server error
MAX_ERROR_SHARE = 0.01     # what may remain after that; more stops the script
MAX_STARTS = 5             # server starts per run setting
SAMPLE_TICKETS = 15        # complete rollouts per run in the file to send back


def server_error(record: dict) -> bool:
    """The server or the harness failed, not the model. HTTP 4xx is the model's own doing (its context is full)."""
    f = str(record.get("finish_reason"))
    return f.startswith("error:") or (f.startswith("teacher_error:") and "HTTP 4" not in f)


def read_records(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:   # half a line of a killed run
                continue
    return out


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class Stop(Exception):
    """The script cannot go on; the message says why."""


class Lab:
    """One work folder: the server, the runs in it and their rows."""

    def __init__(self, a: argparse.Namespace):
        self.a, self.work = a, Path(a.work).resolve()
        for d in ("runs", "rows", "check"):
            (self.work / d).mkdir(parents=True, exist_ok=True)
        self.data = Path(a.data).resolve()
        self.keys = json.loads((self.data / "answer_keys.json").read_text(encoding="utf-8"))
        ids = json.loads((self.data / "split_tasks.json").read_text(encoding="utf-8"))["dev"]
        # whole clusters, spread over all templates, if only a part is wanted (tests of this script)
        if a.n_tasks:
            from sdg_pipeline.db_bahn.rollout import mixed_order
            ids = mixed_order(ids, self.keys, a.n_tasks)
        self.ids = ids
        self.server: subprocess.Popen | None = None
        self.served = None
        self.rows: dict[str, list[dict]] = {}
        self.stage = ""
        self.seed = SEED
        self.max_turns = 20

    # --- log and progress ---
    def say(self, text: str) -> None:
        line = f"== {datetime.now():%d %b %H:%M} {text}"
        print(line, flush=True)
        with open(self.work / "selection.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def progress(self, now: str, done: int = 0, total: int = 0, since: float | None = None, before: int = 0) -> None:
        lines = [f"{datetime.now():%d %b %H:%M}  {self.stage}", now]
        if total:
            lines.append(f"rollouts of this run: {done} of {total}")
            if since and done > before and time.time() - since > 60:
                left = (time.time() - since) / (done - before) * (total - done)
                lines.append(f"this run ends at about {datetime.now() + timedelta(seconds=left):%H:%M}")
        times = json.loads(p.read_text()) if (p := self.work / "times.json").exists() else {}
        lines.append(f"finished runs: {len(times)} ({sum(t['minutes'] for t in times.values()) / 60:.1f} h)")
        write_atomic(self.work / "progress.txt", "\n".join(lines) + "\n")

    # --- server ---
    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.a.port}/health", timeout=10) as r:
                return r.status == 200
        except OSError:
            return False

    def stop_server(self) -> None:
        if self.server and self.server.poll() is None:
            os.killpg(self.server.pid, signal.SIGTERM)
            try:
                self.server.wait(60)
            except subprocess.TimeoutExpired:
                pass
        if self.server:
            try:       # a worker may outlive the server and keep the GPU memory
                os.killpg(self.server.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.server.wait()
        self.server = self.served = None

    def serve_flags(self, model: str) -> list[str]:
        """Further flags of the server for one model; a repeated flag replaces the general one."""
        return []

    def serve(self, model: str) -> None:
        if self.served == model and self.server.poll() is None and self.healthy():
            return
        if self.server:
            self.stop_server()
            time.sleep(self.a.poll)
        if self.healthy():
            raise Stop(f"port {self.a.port} is already in use; stop that server first")
        slots = self.a.slots_teacher if model == self.a.teacher else self.a.slots
        self.say(f"serving {model} ({slots} slots)")
        cmd = [self.a.vllm, "serve", model, "--dtype", "bfloat16", "--served-model-name", model, "--max-model-len", "32768",
               "--gpu-memory-utilization", str(self.a.gpu_util), "--max-num-seqs", str(slots),
               *shlex.split(os.environ.get("HW_GDN_ARGS", "")), "--host", "127.0.0.1", "--port", str(self.a.port), *self.serve_flags(model)]
        env = {**os.environ, "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
               "VLLM_USE_FLASHINFER_SAMPLER": os.environ.get("HW_VLLM_USE_FLASHINFER_SAMPLER", "0")}
        with open(self.work / "vllm.log", "ab") as log:
            self.server = subprocess.Popen(cmd, stdout=log, stderr=log, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        self.served = model
        for _ in range(int(3600 / self.a.poll)):
            if self.healthy():
                return
            if self.server.poll() is not None:
                break
            time.sleep(self.a.poll)
        self.stop_server()
        raise Stop(f"{model} could not be served, see {self.work / 'vllm.log'}")

    # --- one run ---
    def label(self, model: str) -> str:
        return "27B" if model == self.a.teacher else "4B"

    def name(self, model: str, sampling: str, changes: tuple[str, ...]) -> str:
        return f"{self.label(model)}_{sampling}_{'+'.join(changes) or 'plain'}"

    def rollouts(self, model: str, sampling: str, changes: tuple[str, ...], k: int, ids: list[str], out: Path) -> None:
        """All rollouts of a setting into `out`. Several processes share the work, because one Python process cannot keep
        the server busy (about 0.7 s of CPU per rollout). Repeats what a failing server spoilt."""
        want = {(t, s) for t in ids for s in range(k)}
        parts = [out.with_name(f"{out.stem}.part{i}.jsonl") for i in range(min(self.a.shards, len(ids)))]
        slots = self.a.concurrency_teacher if model == self.a.teacher else self.a.concurrency
        if "vote" in changes:       # five candidates per request
            slots = max(1, min(slots, self.a.slots // 5))
        for i, part in enumerate(parts):
            part.with_suffix(".ids").write_text("\n".join(ids[i::len(parts)]) + "\n", encoding="utf-8")

        starts = 0
        for n_pass in range(1, MAX_PASSES + 1):
            failed: list[dict] = []
            good: dict[tuple, dict] = {}
            for part in parts:
                keep = []
                for r in read_records(part):
                    (failed if server_error(r) else keep).append(r)
                good.update({(r["task_id"], r["sample_idx"]): r for r in keep})
                if part.exists():
                    write_atomic(part, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
            if want <= good.keys():
                break
            if n_pass > 1:
                self.say(f"{out.stem}: {len(want - good.keys())} rollouts open, pass {n_pass}")
            while True:
                try:
                    self.serve(model)
                    break
                except Stop:
                    starts += 1
                    if starts >= MAX_STARTS:
                        raise
                    time.sleep(self.a.poll * 2)
            self.run_parts(model, sampling, changes, k, parts, slots, len(good), len(want), out.stem)
        else:
            good, failed = {}, []
            for part in parts:
                for r in read_records(part):
                    good[r["task_id"], r["sample_idx"]] = r
                    if server_error(r):
                        failed.append(r)
            if want - good.keys() or len(failed) > MAX_ERROR_SHARE * len(want):
                why = failed[0]["finish_reason"] if failed else "rollouts are missing"
                raise Stop(f"{out.stem}: {len(want - good.keys())} rollouts missing, {len(failed)} with a server error ({why})")
            self.say(f"{out.stem}: {len(failed)} rollouts keep a server error and count as not solved")
        rank = {t: i for i, t in enumerate(ids)}
        write_atomic(out, "".join(json.dumps(good[p], ensure_ascii=False) + "\n"
                                  for p in sorted(want, key=lambda p: (rank[p[0]], p[1]))))
        for part in parts:
            part.unlink(missing_ok=True)
            part.with_suffix(".ids").unlink(missing_ok=True)

    def run_parts(self, model, sampling, changes, k, parts, slots, before, total, title) -> None:
        env = {**os.environ, "DB_BAHN_DATA": str(self.data), "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"}
        procs = []
        since = time.time()
        with open(self.work / "rollout.log", "ab") as log:
            for i, part in enumerate(parts):
                cmd = [sys.executable, str(REPO / "sdg_pipeline/db_bahn/rollout.py"), "--config", str(REPO / "config/pipeline_config.yaml"),
                       "--model", model, "--teacher-name", self.label(model), "--native-tools", "--tool-parser", "client",
                       "--api-base", f"http://localhost:{self.a.port}/v1", "--split", "dev", "--order", "round",
                       "--task-ids-file", str(part.with_suffix(".ids")), "--k", str(k), "--max-regen", "0", "--max-turns", str(self.max_turns),
                       "--max-tokens-per-turn", "3072", "--rollout-timeout-s", "1800", "--request-timeout-s", "1800",
                       "--concurrency", str(slots // len(parts) + (i < slots % len(parts)) or 1), "--seed", str(self.seed),
                       "--output", str(part), *rules.rollout_flags(sampling, changes)]
                procs.append(subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL))
            try:
                while any(p.poll() is None for p in procs):
                    time.sleep(self.a.poll)
                    done = sum(sum(1 for _ in open(p, "rb")) for p in parts if p.exists())
                    self.progress(f"running: {title}", done, total, since, before)
            finally:
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
        if codes := [p.returncode for p in procs if p.returncode]:
            self.say(f"{title}: rollout.py ended with exit code {codes[0]}, see {self.work / 'rollout.log'}")

    def run(self, model: str, sampling: str, changes: tuple[str, ...] = (), k: int = K) -> list[dict]:
        """The rows of one setting; made if they are not there yet."""
        name = self.name(model, sampling, changes)
        if name in self.rows:
            return self.rows[name]
        rows, out = self.work / "rows" / f"{name}.json", self.work / "runs" / f"{name}.jsonl"
        if not rows.exists():
            if not out.exists():
                self.say(f"run {name}: {len(self.ids)} tickets, {k} times each")
                t0 = time.time()
                self.rollouts(model, sampling, changes, k, self.ids, out)
                p = self.work / "times.json"
                times = json.loads(p.read_text()) if p.exists() else {}
                times[name] = {"minutes": round((time.time() - t0) / 60, 1), "rollouts": len(self.ids) * k}
                write_atomic(p, json.dumps(times, indent=1))
            data = rules.load_run(out, self.keys)
            write_atomic(rows, json.dumps(data, ensure_ascii=False))
        self.rows[name] = json.loads(rows.read_text(encoding="utf-8"))
        r = self.rows[name]
        self.say(f"done {name}: {sum(x['solved'] for x in r) / len(r):.1%} solved")
        return r

    # --- stage 0 ---
    def check_settings(self) -> None:
        """Every setting of the small model on a few tickets, before hours are spent: does the aid reach the model?"""
        done = self.work / "check.json"
        if done.exists():
            return
        from sdg_pipeline.db_bahn.rollout import mixed_order
        ids = mixed_order(self.ids, self.keys, min(CHECK_TICKETS, len(self.ids)))
        found = {}
        for changes in [(), *((c,) for c in rules.CANDIDATES + rules.REFERENCES)]:
            out = self.work / "check" / f"{'+'.join(changes) or 'plain'}.jsonl"
            if not out.exists():
                self.rollouts(self.a.student, rules.DEFAULT_SAMPLING, changes, 1, ids, out)
            found[out.stem] = check_records(read_records(out), changes)
        found["template_keeps_earlier_reasoning"] = self.keeps_reasoning()
        problems = {n: f["problem"] for n, f in found.items() if isinstance(f, dict) and f.get("problem")}
        write_atomic(self.work / "check_details.json", json.dumps(found, indent=1, ensure_ascii=False))
        self.say(f"stage 0: {json.dumps(found, ensure_ascii=False)}")
        if problems:
            raise Stop(f"stage 0 found a problem, nothing else was started: {problems}")
        write_atomic(done, "{}")

    def keeps_reasoning(self) -> bool | None:
        """Does the chat template send the reasoning of earlier turns at all? If not, drop_thinking changes nothing."""
        self.serve(self.a.student)
        sizes = []
        for reasoning in ("", "word " * 200):
            turn = {"role": "assistant", "content": "x", "reasoning": reasoning, "reasoning_content": reasoning,
                    "tool_calls": [{"id": "a", "type": "function", "function": {"name": "t", "arguments": "{}"}}]}
            body = {"model": self.a.student, "messages": [{"role": "user", "content": "x"}, turn,
                                                         {"role": "tool", "tool_call_id": "a", "content": "y"}]}
            req = urllib.request.Request(f"http://127.0.0.1:{self.a.port}/tokenize", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    sizes.append(json.load(r)["count"])
            except (OSError, ValueError, KeyError):
                return None
        return sizes[1] > sizes[0] + 100

    # --- the whole selection ---
    def select(self) -> dict:
        a, S = self.a, rules
        base_s = S.DEFAULT_SAMPLING
        self.stage = "stage 1 of 4: sampling"
        for s in S.SAMPLINGS:
            self.run(a.student, s)
        against = {s: S.compare(self.run(a.student, base_s), self.run(a.student, s), a.n_boot) for s in S.SAMPLINGS if s != base_s}
        sampling, why_s = S.choose_sampling(against)
        self.say(f"sampling: {sampling} ({why_s})")

        self.stage = "stage 2 of 4: each change alone"
        base = self.run(a.student, sampling)
        singles, adopted = {}, []
        for c in S.CANDIDATES + S.REFERENCES:
            rows = self.run(a.student, sampling, (c,), K if c in S.CANDIDATES else K_REFERENCE)
            cmp = S.compare(base, rows, a.n_boot)
            ok, why = S.adopt(cmp)
            if c in S.REFERENCES:
                ok, why = False, "reference run, cannot be adopted"
            singles[c] = {"adopted": ok, "why": why, "against_plain": cmp}
            adopted += [c] if ok else []
            self.say(f"{c}: {'ADOPTED' if ok else 'not adopted'} ({why})")

        self.stage = "stage 3 of 4: the adopted changes together"
        final, steps = S.combine(adopted, lambda changes: self.run(a.student, sampling, changes), base, a.n_boot)
        self.say(f"chosen setup: sampling {sampling}, changes: {', '.join(final) or 'none'}")
        chosen = {"sampling": sampling, **S.SAMPLINGS[sampling], "top_p": 0.95, "top_k": 20, "changes": list(final),
                  "rollout_flags": S.rollout_flags(sampling, final)}
        write_atomic(self.work / "chosen.json", json.dumps(chosen, indent=1))

        self.stage = "stage 4 of 4: the large model"
        lines = [(s, base_s) for s in dict.fromkeys([base_s, "t1.0", sampling])]
        for s, _ in lines:
            self.run(a.teacher, s, (), K_TEACHER)
        teacher = {}
        if sampling != base_s or final:
            rows = self.run(a.teacher, sampling, final, K_TEACHER)
            cmp = S.compare(self.run(a.teacher, base_s, (), K_TEACHER), rows, a.n_boot)
            ok, why = S.teacher_check(cmp)
            teacher = {"passed": ok, "why": why, "against_plain": cmp}
        else:
            teacher = {"passed": True, "why": "the chosen setup is the plain harness at 0.6", "against_plain": None}
        self.say(f"large model: {'no harm' if teacher['passed'] else 'TO DECIDE BY HAND'} ({teacher['why']})")
        return {"chosen": chosen, "sampling": {"why": why_s, "against_default": against}, "singles": singles,
                "combination": steps, "teacher": teacher}

    def report(self, res: dict) -> None:
        a, S = self.a, rules
        small, large = (lambda s, c=(): self.name(a.student, s, tuple(c))), (lambda s, c=(): self.name(a.teacher, s, tuple(c)))
        chosen, base_s = res["chosen"], S.DEFAULT_SAMPLING
        s = chosen["sampling"]
        final = chosen["changes"]
        plain = small(s)
        md = ["# Selection of the harness", "", f"Version: {(self.work / 'version.txt').read_text().strip()}", "",
              f"**Chosen:** sampling {s} (temperature {chosen['temperature']}, presence penalty {chosen['presence_penalty']}, "
              f"top-p 0.95, top-k 20); changes: {', '.join(final) or 'none'}.",
              f"**Large model:** {'no harm' if res['teacher']['passed'] else 'to decide by hand'} ({res['teacher']['why']}).", "",
              "Development tickets, untrained models. Values in percent, differences in points against the plain harness with the "
              "paired 95% interval over tickets.", "", "## Sampling (4B, plain harness)", "",
              S.table(self.rows, [(n, small(n), None if n == base_s else small(base_s), "chosen" if n == s else "") for n in S.SAMPLINGS], a.n_boot),
              "", "## Single changes (4B)", "",
              S.table(self.rows, [("plain", plain, None, "")] + [
                  (c, small(s, (c,)), plain, "adopted" if v["adopted"] else v["why"]) for c, v in res["singles"].items()], a.n_boot),
              "", "## Combination (4B)", ""]
        combos = [n for n in self.rows if n.startswith(f"4B_{s}_") and "+" in n]
        md += [S.table(self.rows, [(n.split("_", 2)[2], n, plain, "chosen" if n == small(s, final) else "") for n in combos], a.n_boot)
               if combos else "No combination was needed.", ""]
        md += [f"- {', '.join(x['set'])}: " + (f"dropped {x['dropped']}" if x["dropped"] else "kept") + f" ({x['why']})"
               for x in res["combination"]]
        names = [n for n in self.rows if n.startswith("27B_")]
        md += ["", "## Large model (27B)", "",
               S.table(self.rows, [(n.split("_", 1)[1], n, None if n == large(base_s) else large(base_s), "") for n in names], a.n_boot),
               "", "## Choosing among complete runs (upper limit)", "",
               "| Run | Runs per ticket | Solved in all | On average | In at least one |", "|---|---|---|---|---|"]
        limits = {n: S.upper_limits(r) for n, r in self.rows.items()}
        md += [f"| {n} | {u['k']} | {u['all']:.1%} | {u['mean']:.1%} | {u['any']:.1%} |" for n, u in limits.items()]
        votes = S.vote_cost(self.rows.get(small(s, ("vote",)), []))
        if votes:
            md += ["", f"Voting: {votes['unanimous']:.0%} of {votes['turns']} turns were unanimous; stopping at a clear majority "
                       f"would need {votes['needed_on_average']:.1f} instead of {votes['candidates']} candidates."]
        md += ["", "Rollouts returned by format_fix, final checks and verdicts of the verifier: see result.json (aid_use)."]
        use = {n: {"fixes": sum(x["fixes"] for x in r), "final_checks": sum(x["final_check"] for x in r),
                   "verdicts": {v: sum(x["verdicts"].get(v, 0) for x in r) for v in ("ok", "deviation", "unreadable")}}
               for n, r in self.rows.items()}
        times = json.loads(p.read_text()) if (p := self.work / "times.json").exists() else {}
        write_atomic(self.work / "result.json", json.dumps(
            {**res, "upper_limits": limits, "votes": votes, "aid_use": use, "times": times}, indent=1, ensure_ascii=False))
        write_atomic(self.work / "report.md", "\n".join(md) + "\n")

    def pack(self) -> None:
        """What to send back. The complete rollouts stay on the machine; a sample of them goes along for diagnosis."""
        from sdg_pipeline.db_bahn.rollout import mixed_order
        some = set(mixed_order(self.ids, self.keys, min(SAMPLE_TICKETS, len(self.ids))))
        lines = [json.dumps({"run": p.stem, **r}, ensure_ascii=False) for p in sorted((self.work / "runs").glob("*.jsonl"))
                 if ".part" not in p.name for r in read_records(p) if r["task_id"] in some and r["sample_idx"] == 0]
        write_atomic(self.work / "sample_rollouts.jsonl", "\n".join(lines) + "\n")
        for log in ("vllm.log", "rollout.log"):      # the end is what explains a failure
            if (p := self.work / log).exists():
                write_atomic(self.work / f"end_of_{log}", p.read_bytes()[-200_000:].decode("utf-8", "replace"))
        target = self.work / "harness_results.tgz"
        with tarfile.open(target.with_suffix(".tmp"), "w:gz") as t:
            for n in ("report.md", "result.json", "chosen.json", "version.txt", "settings.json", "times.json", "check_details.json",
                      "selection.log", "sample_rollouts.jsonl", "end_of_vllm.log", "end_of_rollout.log", "check", "rows"):
                if (self.work / n).exists():
                    t.add(self.work / n, arcname=n)
        target.with_suffix(".tmp").replace(target)


def check_records(records: list[dict], changes: tuple[str, ...]) -> dict:
    """What a few rollouts show about a setting; `problem` if the aid did not work at all."""
    from agent_format.harness import NOTE
    from agent_format.prompt import prompt_sha
    tool = [m for r in records for m in r["messages"] if m["role"] == "tool"]
    logs = [r.get("harness_log") or {} for r in records]
    verdicts = [v["verdict"] for g in logs for v in g.get("verdicts", [])]
    out = {"solved": sum(r["score"]["score"] == 1.0 for r in records), "of": len(records), "tool_results": len(tool),
           "notes": sum(NOTE in m for m in tool), "fixes": sum(g.get("fixes", 0) for g in logs),
           "final_checks": sum(bool(g.get("final_check")) for g in logs), "votes": sum(len(g.get("votes", [])) for g in logs),
           "verdicts": len(verdicts), "unreadable_verdicts": verdicts.count("unreadable"),
           "prompts": sorted({prompt_sha(r["messages"][0]["content"]) for r in records}),
           "with_reasoning": sum(any("<think>" in (m.get("content") or "") for m in r["messages"]) for r in records)}
    problem = None
    if not tool:
        problem = "no tool was called"
    elif "reminder" in changes and not out["notes"]:
        problem = "no note was added"
    elif "vote" in changes and not out["votes"]:
        problem = "the server returned one candidate only"
    elif "verifier" in changes and (not verdicts or out["unreadable_verdicts"] > len(verdicts) / 2):
        problem = "the verdicts of the verifier cannot be read"
    elif rules.NO_THINKING in changes and out["with_reasoning"]:
        problem = "the model still reasons"
    elif not changes and not out["with_reasoning"]:
        problem = "the model does not reason"
    return {k: v for k, v in out.items() if v} | ({"problem": problem} if problem else {})


def replay(work: Path) -> None:
    """The rules and the report again from the stored rows, without a model (evaluation/harness_selection.py --work)."""
    a = argparse.Namespace(**json.loads((work / "settings.json").read_text(encoding="utf-8")))
    lab = object.__new__(Lab)
    lab.a, lab.work, lab.stage, lab.ids, lab.rows = a, work, "", [], {}
    stored = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (work / "rows").glob("*.json")}

    def run(model, sampling, changes=(), k=K):
        name = lab.name(model, sampling, tuple(changes))
        if name not in stored:
            raise SystemExit(f"the run {name} is missing in {work / 'rows'}")
        return lab.rows.setdefault(name, stored[name])
    lab.run, lab.say = run, lambda text: print(text)
    lab.report(lab.select())
    print(f"written: {work / 'report.md'}")


def start(a: argparse.Namespace, work: Path, now: str, kind: type = Lab) -> Lab | None:
    """The lab of a work folder, or None if the folder is in use or belongs to another version."""
    lock = open(work / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"another run is active in {work}")
        return None
    stamp = work / "version.txt"
    if stamp.exists() and stamp.read_text().strip() != now:
        print(f"WORK belongs to another version, use a new folder.\nthere: {stamp.read_text().strip()}\nnow:   {now}")
        return None
    stamp.write_text(now + "\n")
    os.environ["DB_BAHN_DATA"] = str(Path(a.data).resolve())
    settings = work / "settings.json"
    if settings.exists():       # the split into processes decides which file holds a rollout, so it must not change
        a.shards = json.loads(settings.read_text())["shards"]
    write_atomic(settings, json.dumps(vars(a), indent=1))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # so that `finally` stops the server
    lab = kind(a)
    lab.lock = lock
    return lab


def version(data: Path, a: argparse.Namespace) -> str:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    h = hashlib.sha256()
    for n in ("db", "tasks", "answer_keys", "split_tasks"):
        h.update((data / f"{n}.json").read_bytes())
    models = [str(m).rstrip("/").split("models--")[-1] for m in (a.student, a.teacher)]
    return f"commit {commit or 'unknown'} pool {h.hexdigest()[:16]} models {' '.join(models)} tickets {a.n_tasks or 'all'}"


def arguments(doc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--data", required=True, help="the task pool")
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--vllm", required=True, help="the vllm executable")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--slots", type=int, default=128, help="parallel sequences of the server, small model")
    ap.add_argument("--slots-teacher", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=48, help="parallel rollouts, small model")
    ap.add_argument("--concurrency-teacher", type=int, default=24)
    ap.add_argument("--shards", type=int, default=max(1, min(6, (os.cpu_count() or 2) // 2)), help="rollout processes per run")
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--n-tasks", type=int, default=None, help="only this many dev tickets (to test the script itself)")
    ap.add_argument("--n-boot", type=int, default=rules.N_BOOT)
    ap.add_argument("--poll", type=float, default=5.0, help="seconds between two looks at the processes")
    return ap


def main() -> int:
    a = arguments(__doc__).parse_args()
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    now = version(Path(a.data), a)
    lab = start(a, work, now)
    if lab is None:
        return 1
    lab.say(f"start: {now}")
    try:
        lab.stage = "stage 0 of 4: quick check of every setting"
        lab.check_settings()
        lab.report(lab.select())
        lab.pack()
        lab.stage = "finished"
        lab.progress(f"send back {work / 'harness_results.tgz'}")
        lab.say(f"ALL DONE - send back {work / 'harness_results.tgz'}")
        return 0
    except Stop as e:
        lab.stop_server()
        lab.pack()
        lab.progress(f"STOPPED: {e}")
        lab.say(f"STOPPED: {e}. Start the same command again to continue; if it stops again, send back {work / 'harness_results.tgz'}")
        return 1
    finally:
        lab.stop_server()


if __name__ == "__main__":
    sys.exit(main())
