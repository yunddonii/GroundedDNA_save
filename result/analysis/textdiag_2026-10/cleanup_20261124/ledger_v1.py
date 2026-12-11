"""(2026-11-24) Metadata-only ledger of the 481 v1 actions (480 logged + 1 manual record) and the 274 runs they touched, built with the v3 keep set
and the v3 survivor rule. Opens no checkpoint except the one manually recorded file (load only, to confirm it is a readable slim dict).
Writes ledger_v1.json and manual_recovery_v1_action481.json; v1 files are read, never rewritten."""
import json, os, sys, time, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cleanup_discarded_ckpts_v3 as V
import torch
P = json.load(open("plan_at_run.json")); A = [json.loads(l) for l in open("actions.jsonl")]
assert [(a["op"], a["path"]) for a in A] == [(a["op"], a["path"]) for a in P[:len(A)]], "logged actions differ from the v1 plan prefix"
x = P[len(A)]; p = x["path"]
sd = torch.load(p, map_location="cpu", weights_only=False)
man = {"action_index_0based": len(A), "run": x["run"], "op": x["op"], "path": p, "checked_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
       "evidence": {"size_bytes": os.path.getsize(p), "temp_file_present": os.path.exists(p + ".slim_tmp"), "loads_as_dict": isinstance(sd, dict),
                    "keys": len(sd), "backbone_keys": sum("backbone." in k for k in sd), "non_backbone_tensors": sum(torch.is_tensor(v) and "backbone." not in k for k, v in sd.items())},
       "method": "file metadata + one torch.load of the current file; the traceback in the tmux log shows the interrupt raised inside os.replace",
       "limits": "not in actions.jsonl; the in-process reload check result was not logged; the removed backbone values cannot be compared after the fact; not independently confirmed by the supervision"}
json.dump(man, open("manual_recovery_v1_action481.json", "w"), indent=1)
done = [dict(a, source="actions.jsonl") for a in A] + [dict(x, source="manual_recovery_v1_action481.json", result="slim completed (manual record)")]
res = collections.Counter()
for a in done:
    r = a.get("result", "")
    res[(a["op"], "converted" if r.startswith("ok") else ("skipped: no backbone keys" if r.startswith("skipped: no backbone") else r[:40]))] += 1
runs = sorted({a["run"] for a in done}); led = []
for r in runs:
    rd = os.path.join(V.ROOT, r); code = next(a["code"] for a in done if a["run"] == r); s = V.survivor(rd, code)
    sp = s["path"]
    led.append({"run": r, "code": code, "protected_v3": V.keep(code), "survivor_kind": s["kind"], "survivor_path": sp, "survivor_exists": bool(sp) and os.path.isfile(sp),
                "end_epoch": s["end_epoch"], "final_dir": s["final_dir"], "final_runtime_epoch": s["final_runtime_epoch"], "root_exists": s["root_exists"],
                "root_runtime_epoch": s["root_runtime_epoch"], "match": s["kind"] is not None,
                "actions": collections.Counter(a["op"] for a in done if a["run"] == r)})
out = {"actions_total": len(done), "actions_logged": len(A), "manual": 1, "result_counts": {f"{k[0]} / {k[1]}": v for k, v in sorted(res.items())},
       "runs_total": len(runs), "runs_logged_only": len({a['run'] for a in A}), "protected_hits_v3": [l["run"] for l in led if l["protected_v3"]],
       "runs_with_matching_survivor": sum(l["match"] and l["survivor_exists"] for l in led), "survivor_kinds": dict(collections.Counter(l["survivor_kind"] for l in led)),
       "runs_without_matching_survivor": [l for l in led if not (l["match"] and l["survivor_exists"])], "ledger": led}
json.dump(out, open("ledger_v1.json", "w"), indent=1, default=dict)
print({k: v for k, v in out.items() if k not in ("ledger", "runs_without_matching_survivor")}); print("without survivor:", len(out["runs_without_matching_survivor"]))
print("manual record:", man["evidence"])
