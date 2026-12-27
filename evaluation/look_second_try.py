import json, sys, os
from collections import Counter, defaultdict
sys.path.insert(0, os.getcwd())
from evaluation.rejected_turns import tries_per_turn, lines
O = sys.argv[1]
K = json.load(open(O + "/pool_0/answer_keys.json"))
ids = open(O + "/retry_ids.txt").read().split()
queue = Counter(K[i]["template"] for i in ids)
done, ok, wall, att, need, passed, why, later, ex, seg, tok = (defaultdict(Counter) for _ in range(11))
total = Counter()
for l in open(O + "/retry/traces_sft.jsonl"):
    if not l.endswith("\n"): continue
    r = json.loads(l); t = r["template"]; A = r["attempts"]; good = r["generation"]["usable"]
    done[t]["n"] += 1; done[t]["ok"] += good; wall[good]["n"] += 1; wall[good]["h"] += r["wall_s"] / 3600
    wall[t]["h"] += r["wall_s"] / 3600; seg[good][len(A)] += 1
    done[t]["got_plan"] += any(a["kind"] != "free" and any(m["role"] == "assistant" for m in a["messages"]) for a in A)
    total["tokens"] += (r.get("usage") or {}).get("completion_tokens", 0)
    for a in A:
        total["kind " + a["kind"]] += 1; total["accepted samples"] += sum(m["role"] == "assistant" for m in a["messages"]) if not a["resumed_at"] else 0
        total["thrown samples"] += len(a["rejected"])
        for turn, thrown, took in tries_per_turn(a):
            p = turn == 0
            for n in range(1, thrown + took + 1):
                b = 1 if n < 5 else 2
                need[t, p][b] += 1; need["ALL", p][b] += 1
            if took:
                b = 1 if thrown + 1 < 5 else 2
                passed[t, p][b] += 1; passed["ALL", p][b] += 1
        for t0 in a.get("helped", []): total["turns accepted with help"] += 1
        n = Counter()
        for x in a["rejected"]:
            n[x["turn"]] += 1
            if n[x["turn"]] >= 5:
                (why if x["turn"] == 0 else later)[t].update(x["reasons"])
                if x["turn"] == 0:
                    for c, text in lines(a, x): ex[t].setdefault((r["task_id"], c), text)
print("finished", sum(c["n"] for c in done.values()), "of", len(ids), dict(total))
for g in (True, False): print("usable" if g else "lost", wall[g]["n"], "tickets,", round(wall[g]["h"], 1), "h slot time; attempts per ticket", sorted(seg[g].items()))
pc = lambda a, b: f"{100 * a / b:3.0f}% of {b:<5}" if b else "   -        "
print("\nSHARE OF SAMPLES accepted: plan tries 1-4 | plan with examples (5-12) | later turns 1-4 | later with examples")
for t in ["ALL"] + sorted(done, key=lambda t: done[t]["ok"] / done[t]["n"]):
    print(f"{t:37}", " | ".join(pc(passed[t, p][b], need[t, p][b]) for p in (True, False) for b in (1, 2)))
print("\ntype: finished, usable, with an accepted plan | still in the queue | slot hours")
for t in sorted(queue, key=lambda t: -queue[t]):
    print(f"{t:37} {done[t]['n']:3} {done[t]['ok']:3} {done[t]['got_plan']:3} | {queue[t] - done[t]['n']:3} | {wall[t]['h']:.1f}")
print("\nREJECTED THOUGH THE EXAMPLES WERE SHOWN (tries 5-12)")
for t in sorted(done, key=lambda t: -sum(why[t].values()))[:10]:
    print(t, "plan", why[t].most_common(5), "later", later[t].most_common(4))
    for (tid, c), text in list(ex[t].items())[:7]: print("     ", c, "|", text[:230])
