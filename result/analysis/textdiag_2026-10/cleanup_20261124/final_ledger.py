"""(2026-11-24) Read-only post-run ledger for the whole cleanup (v1 actions + v4 actions): reconcile the v4 summary with actions_v3.jsonl, recompute
protected hits with the v4 keep set, and for every touched run record the surviving weight file (v4 survivor rule), its existence, end epoch,
runtime epoch, and whether it loads as a dict with non-backbone tensors (one torch.load per survivor). Writes final_ledger.json."""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cleanup_discarded_ckpts_v4 as V
import torch
S = json.load(open("summary_v3.json")); L = [json.loads(l) for l in open("actions_v3.jsonl")]
acts = [x for x in L if "op" in x and "result" in x]; svc = [x for x in L if "survivor_check" in x]
cnt = collections.Counter(x["result"] for x in acts)
rec = {"summary": S, "log_action_records": len(acts), "log_survivor_checks": len(svc), "log_result_counts": dict(cnt),
       "summary_matches_log": {k: S["counts"].get(k, 0) == cnt.get(k, 0) for k in ("deleted", "slimmed", "skipped", "failed")},
       "uncertain_records": sum(1 for x in L if x.get("result") == "uncertain - check manually")}
v1 = [json.loads(l) for l in open("actions.jsonl")] + [json.load(open("plan_at_run.json"))[480]]
runs = sorted({x["run"] for x in v1} | {x["run"] for x in acts})
led = []; prot = []
for r in runs:
    rd = os.path.join(V.ROOT, r)
    code = next((x["code"] for x in acts + v1 if x["run"] == r), None)
    if V.keep(code): prot.append(r)
    s = V.survivor(rd, code); ok_load = None; nb = None
    if s["path"] and os.path.isfile(s["path"]):
        sd = torch.load(s["path"], map_location="cpu", weights_only=False)
        nb = sum(1 for k, v in sd.items() if "backbone." not in k and torch.is_tensor(v)); ok_load = isinstance(sd, dict) and nb > 0
    led.append({"run": r, "code": code, "survivor_kind": s["kind"], "survivor_path": s["path"], "end_epoch": s["end_epoch"], "final_dir": s["final_dir"],
                "final_runtime_epoch": s["final_runtime_epoch"], "root_exists": s["root_exists"], "root_runtime_epoch": s["root_runtime_epoch"],
                "loads_with_non_backbone_tensors": ok_load, "non_backbone_tensors": nb,
                "touched_by": sorted({"v1" for x in v1 if x["run"] == r} | {"v4" for x in acts if x["run"] == r and x["result"] in ("deleted", "slimmed")})})
rec.update(runs=len(runs), protected_hits=prot, survivor_kinds=dict(collections.Counter(l["survivor_kind"] for l in led)),
           runs_with_loadable_end_epoch_survivor=sum(1 for l in led if l["survivor_kind"] and l["loads_with_non_backbone_tensors"]),
           runs_without=[l["run"] for l in led if not (l["survivor_kind"] and l["loads_with_non_backbone_tensors"])], ledger=led)
json.dump(rec, open("final_ledger.json", "w"), indent=1)
print({k: v for k, v in rec.items() if k not in ("ledger", "summary")})
