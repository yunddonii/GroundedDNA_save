"""(2026-12-01, supervision 4a item 1; SUPPLEMENTAL) Side-by-side: the PRIMARY caption-selected set (all frozen conditions) and the
query-confirmed subset (conditions whose query image the same blind model judge answers 'yes' for the action / scene question).
The subset is a secondary reading only; it does not replace the primary set. The query judgement is a model judgement, not human
truth. Per type: counts and exclusion reasons; per model macro lower; paired CURRENT_sX - OFF_sX per seed (query-cluster bootstrap;
it does not include training-seed variation of the baselines, which have one seed). Usage: supp_query_summary.py SCORE.json SUPPDIR OUT.md"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fgr_core as C  # noqa: E402
r = json.load(open(sys.argv[1])); sd = sys.argv[2]; out = sys.argv[3]; assert not os.path.exists(out)
q = {}
for fn in ("query_answers.jsonl",):
    tasks = {(t["image_id"], t["question"]): t for t in map(json.loads, open(os.path.join(sd, "query_tasks.jsonl")))}
    for a in map(json.loads, open(os.path.join(sd, fn))):
        q[tasks[(a["image_id"], a["question"])]["condition_id"]] = a["answer"]
for t in map(json.loads, open(os.path.join(sd, "query_reused.jsonl"))):
    q[t["condition_id"]] = t["answer"]
M = r["models"]; L = ["# FGR supplemental: query-confirmed subset (secondary reading; the primary set is all frozen conditions)", "",
     "Query judgement = the same blind model judge (Qwen2.5-VL-7B), not human truth. OA confirms that an actor of the category doing the",
     "verb exists; it does not test patient / theme, instance identity or relation roles.", ""]
L += ["| type | conditions | query yes | query no | query unknown |", "|---|---|---|---|---|"]
for t in ("OA", "OS"):
    ids = [c for c in q if c.startswith(t)]
    L.append(f"| {t} | {len(ids)} | {sum(q[c] == 'yes' for c in ids)} | {sum(q[c] == 'no' for c in ids)} | {sum(q[c] == 'unknown' for c in ids)} |")
L.append("")
for t in ("OA", "OS", "all"):
    keep = lambda c: (t == "all" or c.startswith(t))
    L += [f"## {t}", "", "| model | primary set: n / lower | query-confirmed: n / lower |", "|---|---|---|"]
    for m, d in M.items():
        a = [x for x in d["rows"] if keep(x["condition_id"])]; b = [x for x in a if q[x["condition_id"]] == "yes"]
        L.append(f"| {m} | {len(a)} / {np.mean([x['lower'] for x in a]):.3f} | {len(b)} / {np.mean([x['lower'] for x in b]):.3f} |")
    L += ["", "| pair (same seed) | primary: lower diff [95 %] | query-confirmed: lower diff [95 %] |", "|---|---|---|"]
    for s in (42, 43, 44):
        cells = []
        for sub in (False, True):
            a = [x for x in M[f"CURRENT_s{s}"]["rows"] if keep(x["condition_id"]) and (not sub or q[x["condition_id"]] == "yes")]
            b = {x["condition_id"]: x for x in M[f"OFF_s{s}"]["rows"]}; bb = [b[x["condition_id"]] for x in a]
            p = C.paired_bootstrap([x["lower"] for x in a], [x["lower"] for x in bb], [x["query_image"] for x in a])
            cells.append(f"{p['mean']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] (n {p['n_rows']})")
        L.append(f"| CURRENT_s{s} - OFF_s{s} | {cells[0]} | {cells[1]} |")
    L.append("")
json.dump(q, open(os.path.join(sd, "query_confirm_by_condition.json"), "x"), indent=1)
open(out, "x").write("\n".join(L) + "\n"); print("\n".join(L))
