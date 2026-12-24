"""
ops/model_check.py
==================
Short check of the other models with the prompt and the harness the prompt round chose, before both are frozen
(docs/harness-selection.md, §6). Started by ops/smoke/model_check.sh. It decides nothing by itself.

    python ops/model_check.py --prompt-round FOLDER --work WORK --data POOL --student M --teacher M --vllm .../bin/vllm [--list]

First looks whether the models are on the machine; a missing small model ends the script before anything starts. Per model:
  1. does its chat template show the model the tools, its earlier calls, the results and its earlier reasoning? Measured with the
     running server: a longer text in that place must make the prompt longer. If something is hidden and the template can be
     patched (agent_format/chat_template.py), the patched template is served from here on and measured again;
  2. N dev tickets, 2 runs each, with the chosen setup and the seeds of the prompt round;
  3. do calls get read, does the model reason, does everything fit the context, how much is solved.
WORK/report.md holds the numbers and the beginning of one run per model. Continues when started again.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agent_format.chat_template import patch, read_template  # noqa: E402
from evaluation import harness_selection as S  # noqa: E402
from ops.harness_selection import Lab, Stop, arguments, read_records, server_error, start, version, write_atomic  # noqa: E402
from ops.prompt_round import CELL_SEED, ready  # noqa: E402

N_TICKETS, RUNS = 48, 2
CONTEXT, PER_TURN = 32768, 3072
GPU_GB = 93.0              # what CUDA reports as usable on the H100 NVL (config/hardware/h100.yaml)
# label, repository, size of the download in GB, flags of the server, may be missing
MODELS = (
    ("SmolLM3-3B", "HuggingFaceTB/SmolLM3-3B", 6, [], False),
    ("Qwen3-1.7B", "Qwen/Qwen3-1.7B", 4, [], False),
    # 16 bit does not fit on the card; this is the compressed version of the publisher
    ("Qwen3.5-122B", "Qwen/Qwen3.5-122B-A10B-GPTQ-Int4", 80,
     ["--language-model-only", "--quantization", "moe_wna16", "--gpu-memory-utilization", "0.95"], True),
)


def caches() -> list[Path]:
    b = os.environ.get("B", "/data/msc")
    return [Path(c) for c in dict.fromkeys(filter(None, (os.environ.get("HF_HOME"), "/data/slm/cache/hf", f"{b}/cache/hf")))]


def find_model(repo: str, folders: list[Path]) -> tuple[Path | None, str]:
    """(folder of a complete copy, what was found)."""
    note = "not on the machine"
    for c in folders:
        for d in sorted((c / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots").glob("*")):
            index = d / "model.safetensors.index.json"
            files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
            gone = [f for f in files if not (d / f).exists()]
            if (d / "config.json").exists() and not gone:
                size = sum((d / f).stat().st_size for f in files) / 2 ** 30
                return d, f"{size:.1f} GiB in {d}"
            note = f"incomplete in {d}: {len(gone)} of {len(files)} weight files missing"
    return None, note


class CheckLab(Lab):
    def __init__(self, a):
        super().__init__(a)
        self.models: dict[str, tuple[str, list[str]]] = {}      # folder -> label, flags
        self.templates: dict[str, Path] = {}

    def label(self, model):
        return self.models[model][0]

    def serve_flags(self, model):
        return self.models[model][1] + (["--chat-template", str(self.templates[model])] if model in self.templates else [])

    def count(self, model: str, messages: list[dict], tools: list[dict]) -> int:
        body = {"model": model, "messages": messages, "tools": tools, "chat_template_kwargs": {"enable_thinking": True}}
        req = urllib.request.Request(f"http://127.0.0.1:{self.a.port}/tokenize", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)["count"]
        except urllib.error.HTTPError as e:
            raise Stop(f"/tokenize: HTTP {e.code} {e.read()[:200]!r}") from e

    def visible(self, model: str) -> dict[str, bool]:
        """What the chat template shows the model: 200 more words in a place must reach the prompt."""
        def size(**long):
            t = {k: "word " * 200 if k in long else "word" for k in ("tools", "calls", "results", "reasoning")}
            call = {"id": "a", "type": "function", "function": {"name": "find", "arguments": json.dumps({"q": t["calls"]})}}
            tools = [{"type": "function", "function": {"name": "find", "description": t["tools"],
                                                       "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
            return self.count(model, [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                                      {"role": "assistant", "content": "x", "reasoning": t["reasoning"],
                                       "reasoning_content": t["reasoning"], "tool_calls": [call]},
                                      {"role": "tool", "tool_call_id": "a", "content": t["results"]}], tools)
        short = size()
        return {k: size(**{k: True}) > short + 100 for k in ("tools", "calls", "results", "reasoning")}


def measure(records: list[dict], rows: list[dict], longest: int) -> dict:
    from sdg_pipeline.db_bahn.rollout import extract_think
    turns = [m for r in records for m in r["messages"] if m["role"] == "assistant"]
    calls = sum(len(m.get("tool_calls") or []) for m in turns)
    lost = sum(r.get("n_unparsed_calls", 0) for r in records)
    n = len(records)
    return {"runs": n, "solved": sum(r["solved"] for r in rows) / n, "format_valid": sum(r["m"]["format_valid"][0] for r in rows) / n,
            "calls": calls, "unreadable_calls": lost,
            "runs_without_a_call": sum(not any(m.get("tool_calls") for m in r["messages"]) for r in records) / n,
            "turns_with_reasoning": sum(bool(extract_think(m.get("content") or "")[0]) for m in turns) / max(1, len(turns)),
            "cut_off_turns": sum(bool(r.get("truncated")) for r in records), "longest_run_tokens": longest,
            "ended": dict(Counter(str(r["finish_reason"])[:60] for r in records).most_common()),
            "server_errors": sum(map(server_error, records)), "context_errors": sum("HTTP 4" in str(r["finish_reason"]) for r in records)}


def problems(seen: dict[str, bool], m: dict) -> list[str]:
    """What has to be looked at before the setup is frozen. The limits only point to it, they are no rule of the thesis."""
    out = [f"the model does not see: {', '.join(k for k, v in seen.items() if not v)}"] if not all(seen.values()) else []
    if m["unreadable_calls"] > 0.05 * max(1, m["calls"] + m["unreadable_calls"]):
        out.append(f"{m['unreadable_calls']} of {m['calls'] + m['unreadable_calls']} calls cannot be read")
    if m["runs_without_a_call"] > 0.2:
        out.append(f"{m['runs_without_a_call']:.0%} of the runs never call a tool")
    if m["turns_with_reasoning"] < 0.5:
        out.append(f"only {m['turns_with_reasoning']:.0%} of the messages contain reasoning")
    if m["cut_off_turns"] > 0.1 * m["runs"]:
        out.append(f"{m['cut_off_turns']} runs were cut off at {PER_TURN} tokens in one message")
    if m["context_errors"] or m["longest_run_tokens"] > CONTEXT - PER_TURN:
        out.append(f"the context is too small (longest run {m['longest_run_tokens']} tokens, {m['context_errors']} refused requests)")
    if m["server_errors"]:
        out.append(f"{m['server_errors']} runs ended with a server error")
    return out


def beginning(record: dict) -> list[str]:
    out = []
    for m in record["messages"][1:8]:
        text = " ".join((m.get("content") or "").split()).encode("ascii", "replace").decode()
        out.append(f"    {m['role']}: {text[:350]}{' [..] ' + text[-150:] if len(text) > 500 else text[350:]}")
        out += [f"      CALL {c['function']['name']} {c['function']['arguments'][:200]}" for c in m.get("tool_calls") or []]
    return out


def check(lab: CheckLab, model: str, sampling: str, changes: tuple[str, ...]) -> dict:
    from agent_format.harness import wire_view
    from sdg_pipeline.db_bahn.rollout import openai_tools, to_wire
    from sdg_pipeline.db_bahn.tau2_domain.environment import get_environment
    label = lab.label(model)
    done = lab.work / f"{label}.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    lab.stage = f"checking {label}"
    lab.progress("starting the server")
    out: dict = {"label": label, "template": "as published"}
    lab.serve(model)
    out["seen_as_published"] = seen = lab.visible(model)
    lab.say(f"{label}: the model sees {seen}")
    if not all(seen.values()) and (new := patch(read_template(Path(model)) or "")):
        lab.templates[model] = lab.work / f"{label}_chat_template.jinja"
        write_atomic(lab.templates[model], new)
        lab.stop_server()
        lab.serve(model)
        out["template"], seen = f"patched: {lab.templates[model]}", lab.visible(model)
        lab.say(f"{label}: with the patched template {seen}")
    out["seen"] = seen
    runs = lab.work / "runs" / f"{lab.name(model, sampling, changes)}.jsonl"
    if not runs.exists():
        lab.rollouts(model, sampling, changes, RUNS, lab.ids, runs)
    lab.serve(model)
    records, tools = read_records(runs), openai_tools(get_environment(solo_mode=True))
    longest = max(lab.count(model, to_wire(wire_view(r["messages"], changes)), tools) for r in records)
    out["measured"] = measure(records, S.load_run(runs, lab.keys), longest)
    out["problems"] = problems(seen, out["measured"])
    out["example"] = beginning(records[0])
    write_atomic(done, json.dumps(out, indent=1, ensure_ascii=False))
    return out


def report(lab: CheckLab, results: list[dict], sampling: str, changes: tuple[str, ...], small: list[dict]) -> str:
    md = ["# Other models with the chosen setup", "", f"Setup: sampling {sampling}; changes: {', '.join(changes) or 'none'}. "
          f"{len(lab.ids)} dev tickets, {RUNS} runs each. A check of the technique, no result of the thesis.", ""]
    if small:
        md += [f"For comparison, the 4B on the same tickets and seeds: {sum(r['solved'] for r in small) / len(small):.1%} solved, "
               f"{sum(r['m']['format_valid'][0] for r in small) / len(small):.1%} format-valid.", ""]
    for r in results:
        md.append(f"## {r['label']}")
        if "skipped" in r:
            md += [f"NOT CHECKED: {r['skipped']}", ""]
            continue
        m = r["measured"]
        md += ["LOOK AT: " + "; ".join(r["problems"]) if r["problems"] else "no problem found",
               f"- chat template: {r['template']}",
               "- the model sees, as published: " + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in r["seen_as_published"].items())]
        if r["seen"] != r["seen_as_published"]:
            md.append("- the model sees, patched: " + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in r["seen"].items()))
        md += [f"- solved {m['solved']:.1%}, format-valid {m['format_valid']:.1%}, {m['runs']} runs",
               f"- calls read {m['calls']}, unreadable {m['unreadable_calls']}, runs without a call {m['runs_without_a_call']:.0%}",
               f"- messages with reasoning {m['turns_with_reasoning']:.0%}, runs cut off in one message {m['cut_off_turns']}",
               f"- longest run {m['longest_run_tokens']} of {CONTEXT} tokens, refused requests {m['context_errors']}",
               f"- ended: {m['ended']}", "- beginning of one run:", *r["example"], ""]
    write_atomic(lab.work / "report.md", "\n".join(md) + "\n")
    return "\n".join(md)


def main() -> int:
    ap = arguments(__doc__)
    ap.add_argument("--prompt-round", required=True, help="work folder of the prompt round; it is only read")
    ap.add_argument("--list", action="store_true", help="only look for the models")
    a = ap.parse_args()
    a.n_tasks = a.n_tasks or N_TICKETS
    found = {label: (repo, gb, flags, optional, *find_model(repo, caches())) for label, repo, gb, flags, optional in MODELS}
    missing = []
    for label, (repo, gb, _, optional, folder, note) in found.items():
        print(f"{'found  ' if folder else 'MISSING'} {label}: {note}")
        if not folder:
            print(f"        download, about {gb} GB: HF_HOME=/data/slm/cache/hf {Path(a.vllm).parent}/hf download {repo}")
            missing += [] if optional else [label]
    if a.list or missing:
        if missing:
            print(f"nothing was started: {', '.join(missing)} missing")
        return 0 if a.list else 2
    source = Path(a.prompt_round).resolve()
    if not ready(source):
        print(f"the prompt round in {source} has not finished; nothing was started")
        return 2
    chosen = json.loads((source / "chosen.json").read_text(encoding="utf-8"))
    sampling, changes = chosen["sampling"], tuple(chosen["changes"])
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    big = found["Qwen3.5-122B"][4]
    if big:             # a few sequences only: the weights nearly fill the card
        a.teacher, a.slots_teacher, a.concurrency_teacher = str(big), 8, 8
    lab = start(a, work, f"{version(Path(a.data), a)} setup {sampling} {'+'.join(changes) or 'plain'}", CheckLab)
    if lab is None:
        return 1
    lab.seed, results = CELL_SEED, []
    p = source / "rows" / f"4B_{sampling}_{'+'.join(changes) or 'plain'}.json"
    wanted = set(lab.ids)
    small = [r for r in json.loads(p.read_text(encoding="utf-8")) if r["task_id"] in wanted and r["sample"] < RUNS] if p.exists() else []
    try:
        for label, (_, _, flags, _, folder, note) in found.items():
            if not folder:
                results.append({"label": label, "skipped": note})
                continue
            size = sum(f.stat().st_size for f in folder.glob("*.safetensors")) / 2 ** 30
            if size > 0.95 * GPU_GB - 4:
                results.append({"label": label, "skipped": f"{size:.0f} GiB of weights leave no room on the card ({GPU_GB:.0f} GiB)"})
                continue
            lab.models[str(folder)] = (label, flags)
            try:
                results.append(check(lab, str(folder), sampling, changes))
            except Stop as e:        # one model that cannot run must not stop the others
                log = lab.work / "vllm.log"
                errors = [x for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if "Error" in x][-3:] if log.exists() else []
                results.append({"label": label, "skipped": " | ".join([str(e), *(x[-250:] for x in errors)])})
                lab.say(f"{label}: {e}")
            lab.stop_server()
            report(lab, results, sampling, changes, small)
        print(report(lab, results, sampling, changes, small), flush=True)
        lab.stage = "finished"
        lab.progress(f"result: {work / 'report.md'}")
        lab.say(f"ALL DONE - copy {work / 'report.md'}")
        return 0
    finally:
        lab.stop_server()


if __name__ == "__main__":
    sys.exit(main())
