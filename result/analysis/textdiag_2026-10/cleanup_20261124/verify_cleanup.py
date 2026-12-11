"""(2026-11-24) Read-only verification of the stopped checkpoint cleanup, per the supervision's follow-up: protected runs, path containment and
symlinked parents, which final weights remain per run and whether they match the run's end epoch, and frozen-backbone evidence of slimmed runs.
Opens no checkpoint; reads args.txt / runtime json / file metadata only. Writes verify_report.json."""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cleanup_discarded_ckpts as C
ROOT = os.path.realpath(C.ROOT)
P = json.load(open("plan_at_run.json")); A = [json.loads(l) for l in open("actions.jsonl")]
done = A + [dict(P[len(A)], result="completed after the reload check (os.replace finished before the interrupt; not logged)")]


def args_of(run):
    d = {}
    for l in open(os.path.join(C.ROOT, run, "args.txt")):
        m = re.match(r"^(\S+?)-{2,}(.*)$", l.rstrip("\n"))
        if m: d[m.group(1)] = m.group(2)
    return d


def runtime_epoch(p):
    try: return json.load(open(p)).get("checkpoint_epoch_zero_based")
    except Exception: return None


rep = {"actions_total_plan": len(P), "actions_done": len(done), "protected_hit": [], "containment_or_symlink": [], "final_check": [], "slim_check": [], "intermediate_check": []}
runs_done = {}
for a in done:
    run = a["run"]; rd = os.path.join(C.ROOT, run)
    if C.keep(a["code"]): rep["protected_hit"].append(a["path"])
    rel = os.path.relpath(a["path"], rd)
    if rel.startswith(".."): rep["containment_or_symlink"].append(("outside run", a["path"]))
    cur = rd
    for part in rel.split(os.sep)[:-1]:
        cur = os.path.join(cur, part)
        if os.path.islink(cur): rep["containment_or_symlink"].append(("symlinked parent", cur))
    if os.path.islink(rd) or not os.path.realpath(rd).startswith(ROOT + os.sep): rep["containment_or_symlink"].append(("run dir", rd))
    runs_done.setdefault(run, []).append(a)
for run, acts in runs_done.items():
    rd = os.path.join(C.ROOT, run); ar = args_of(run)
    stop = ar.get("stop_after_epoch"); ep = ar.get("epoch"); end = int(stop) if stop not in (None, "None", "") else (int(ep) - 1 if ep else None)
    ed = os.path.join(rd, "epoch_ckpt"); finals = sorted(e for e in (os.listdir(ed) if os.path.isdir(ed) else []) if os.path.isfile(os.path.join(ed, e, "model_state_dict.pth")))
    root_rt = runtime_epoch(os.path.join(rd, "model_state_dict.pth.runtime.json"))
    for a in acts:
        if a["op"] == "delete" and a["why"].startswith("root full"):
            fin = a["why"].split("final slim ")[1].split(" ")[0]
            fin_rt = runtime_epoch(os.path.join(ed, fin, "model_state_dict.pth.runtime.json"))
            rep["final_check"].append({"run": run, "kept_final": fin, "final_exists": os.path.isfile(os.path.join(ed, fin, "model_state_dict.pth")),
                                       "final_runtime_epoch": fin_rt, "root_runtime_epoch": root_rt, "args_end_epoch": end,
                                       "match": (fin_rt == root_rt) and (fin == f"e{root_rt:03d}" if isinstance(root_rt, int) else False)})
        elif a["op"] == "delete" and a["why"].startswith("intermediate"):
            rep["intermediate_check"].append({"run": run, "deleted": a["path"].split("/epoch_ckpt/")[1], "finals_now": finals[-1:] , "root_exists": os.path.isfile(os.path.join(rd, "model_state_dict.pth"))})
        elif a["op"] == "slim":
            rep["slim_check"].append({"run": run, "result": a["result"], "size_now": os.path.getsize(a["path"]) if os.path.exists(a["path"]) else None,
                                      "freeze_backbone": ar.get("freeze_backbone"), "backbone_type": ar.get("backbone_type"),
                                      "clip_model": ar.get("clip_model_name") or ar.get("clip_backbone") or ar.get("siglip2_backbone"), "root_runtime_epoch": root_rt, "args_end_epoch": end})
# remaining plan: symlinked parents?
rem = P[len(done):]; rs = []
for a in rem:
    rd = os.path.join(C.ROOT, a["run"]); cur = rd
    for part in os.path.relpath(a["path"], rd).split(os.sep)[:-1]:
        cur = os.path.join(cur, part)
        if os.path.islink(cur): rs.append(cur)
rep["remaining_plan"] = {"actions": len(rem), "symlinked_parents": sorted(set(rs))}
json.dump(rep, open("verify_report.json", "w"), indent=1)
fc = rep["final_check"]; sc = rep["slim_check"]; ic = rep["intermediate_check"]
print("done actions", len(done), "| protected hits", len(rep["protected_hit"]), "| containment / symlink issues", len(rep["containment_or_symlink"]))
print("root-full deletions", len(fc), "| final exists", sum(x["final_exists"] for x in fc), "| runtime epoch match", sum(bool(x["match"]) for x in fc),
      "| mismatches", [(x["run"][:60], x["kept_final"], x["root_runtime_epoch"], x["final_runtime_epoch"], x["args_end_epoch"]) for x in fc if not x["match"]][:8])
print("intermediate deletions", len(ic), "| runs without any remaining weights", sorted({x["run"][:70] for x in ic if not x["finals_now"] and not x["root_exists"]})[:5])
print("slims", len(sc), "| results", sorted({x["result"].split(":")[0] for x in sc}), "| freeze_backbone values", sorted({str(x["freeze_backbone"]) for x in sc}),
      "| backbone_type", sorted({str(x["backbone_type"]) for x in sc}), "| clip model fields", sorted({str(x["clip_model"]) for x in sc})[:4])
print("remaining plan", rep["remaining_plan"]["actions"], "| symlinked parents in remaining plan", len(rep["remaining_plan"]["symlinked_parents"]))
