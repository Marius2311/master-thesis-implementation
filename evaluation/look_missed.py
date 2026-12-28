"""Read-only: what the teacher wrote about an injected deviation, for the tickets that got no demonstration."""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.getcwd())
from data_pipeline.build_sft_variants import select
O, wanted = sys.argv[1], [w.split("+") for w in sys.argv[2].split(",")]
K = json.load(open(O + "/pool_0/answer_keys.json"))
SFT = json.load(open(O + "/pool_0/split_tasks.json"))["sft_train"]
rec = lambda t: [d["recipe"] for d in K[t].get("deviations") or []]
group = {}
for tpl, r in wanted:
    for t in SFT:
        if rec(t) == [r] and tpl in ("*", K[t]["template"]): group[t] = (tpl, r)
twin = defaultdict(dict)
for t in SFT:
    if K[t].get("pair_id"): twin[K[t]["pair_id"]][K[t]["twin_role"]] = t
clean_of = {t: next((x for r, x in twin[K[t]["pair_id"]].items() if x != t), None) for t in group}
back = {c: t for t, c in clean_of.items() if c}
good, runs = Counter(), defaultdict(list)
for f in ["main.jsonl", "retry/traces_sft.jsonl", *sorted(d + "/traces_sft.jsonl" for d in os.listdir(O) if d.startswith("third_before_")), "third/traces_sft.jsonl"]:
    if not os.path.exists(f"{O}/{f}"): continue
    for line in open(f"{O}/{f}"):
        if not line.endswith("\n"): continue
        m = re.search(r'"task_id": "([^"]+)"', line[:400])
        if not m or (m[1] not in group and m[1] not in back): continue
        r = json.loads(line); A = r.get("attempts") or []
        good[r["task_id"]] |= select(A, "full") is not None
        if r["task_id"] in group: runs[r["task_id"]] += A
def a_from(a):      # the turns before it were taken over from another attempt
    return sum(m["role"] == "assistant" for m in a["messages"][:max(0, a["resumed_at"] - 1)])
def think(c):
    m = re.search(r"<think>(.*?)(</think>|$)", c, re.S); return " ".join((m[1] if m else "").split())
for g in dict.fromkeys(group.values()):
    T = [t for t in group if group[t] == g]; lost = [t for t in T if not good[t]]
    print(f"\n######## {g[0]} + {g[1]}: {len(T)} pairs, manipulated side good {sum(bool(good[t]) for t in T)}, clean side good {sum(bool(good[clean_of[t]]) for t in T)}")
    if g[0] == "*":
        by = Counter(K[t]["template"] for t in T); ok = Counter(K[t]["template"] for t in T if good[t]); print("   manipulated side good per type:", ", ".join(f"{k} {ok[k]}/{n}" for k, n in by.most_common())); continue
    n, why, shows = Counter(), Counter(), []
    for t in lost:
        lab = K[t]["deviations"][0]; ev = lab.get("evidence") or {}; val = str(ev.get("shown") or "")
        n["tickets"] += 1; ticket = Counter()
        for a in runs[t]:
            why.update(a["why_not"]); n["attempts"] += 1; n["solved"] += a["solved"]
            hist, seen, turn = [], False, 0
            texts = defaultdict(list)
            for x in a["rejected"]: texts[x["turn"]].append((x["content"], x["reasons"]))
            for m in [*a["messages"], None]:
                if m is None or m["role"] == "assistant":
                    if seen:
                        for c, why_r in ([(m["content"], None)] if m and turn >= a_from(a) else []) + texts[turn]:
                            vis = c.split("</think>")[-1]; rep = "deviation:" in vis
                            th = think(c); hit = val and val in th
                            k = ("reported" if rep else "not reported") + (", value named in the reasoning" if hit else "")
                            n["messages after the wrong value: " + k] += 1; ticket[k] += 1
                            if hit and not rep:
                                i = th.index(val); shows.append((t, "NOTICED?", th[max(0, i - 260):i + 300]))
                            elif rep: shows.append((t, "REPORTED", " ".join(re.findall(r"<check[^>]*>deviation.*?</check>", vis, re.S))[:420] + f"  [thrown away: {why_r}]"))
                    turn += m is not None
                elif m["role"] == "tool" and val and val in str(m["content"]): seen = True
        if not any("reasoning" in k or k.startswith("reported") for k in ticket): n["tickets where the value was never named and nothing was reported"] += 1
    print("   lost manipulated sides:", dict(n)); print("   why not:", why.most_common(8))
    used = Counter()
    for t, kind, s in shows:
        if used[t, kind] or used[kind] >= 5: continue
        used[t, kind] += 1; used[kind] += 1; lab = K[t]["deviations"][0]["evidence"]
        print(f"   {kind} {t} (wrong {lab.get('shown')}, true {lab.get('true')}): …{s}…")
