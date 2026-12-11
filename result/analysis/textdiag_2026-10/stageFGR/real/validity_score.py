"""(2026-12-01) Judge reliability: agreement of the blind judge with the approximate references of validity_tasks.jsonl, per kind.
Reports n, yes-precision (ref yes | judge yes), yes-recall (judge yes | ref yes), no-recall, unknown rate, and accuracy on answered
items. Usage: validity_score.py TASKS.jsonl ANSWERS.jsonl OUT.json"""
import json, os, sys
t = [json.loads(l) for l in open(sys.argv[1])]; a = {(r["image_id"], r["question"]): r["answer"] for r in map(json.loads, open(sys.argv[2]))}
out = {}
for kind in ("object", "action", "scene"):
    rows = [(x["ref"], a[(x["image_id"], x["question"])]) for x in t if x["kind"] == kind]
    n = len(rows); yy = sum(r == "yes" and j == "yes" for r, j in rows); jy = sum(j == "yes" for _, j in rows); ry = sum(r == "yes" for r, _ in rows)
    nn = sum(r == "no" and j == "no" for r, j in rows); rn = sum(r == "no" for r, _ in rows); unk = sum(j == "unknown" for _, j in rows)
    ans_ = [(r, j) for r, j in rows if j != "unknown"]
    out[kind] = {"n": n, "yes_precision": yy / jy if jy else None, "yes_recall": yy / ry if ry else None, "no_recall": nn / rn if rn else None,
                 "unknown_rate": unk / n, "accuracy_answered": sum(r == j for r, j in ans_) / len(ans_) if ans_ else None}
json.dump(out, open(sys.argv[3], "x"), indent=1); print(json.dumps(out, indent=1))
