"""Terminal refit completion summary (2026-11-05; decision_vg_completed_refit_only_20261105). Metadata only: logs, args, statuses, file sizes. Loads no checkpoint, reads no official file, prints no eval value.
  summarize_refit.py [--bundle B --result R --runs RUNS --out OUT]   Exit 0 = every smoke and cell complete, 1 = not. File counts alone never pass."""
import argparse, csv, glob, json, math, os, re, subprocess, sys
ON = "td1_coco_V6c1fK64apG0PSLT10W15RF"; OFF = "td1_coco_S2cK64G0OFFW15RF"; SEEDS = (42, 43, 44); SUF = "+bs+64+e+60+proj_lr+0.001"; TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; WT = "/home/yschoi/gdna_textdiag"
def args_of(d):
    a = {}
    for line in open(os.path.join(d, "args.txt")):
        m = re.match(r"^([A-Za-z0-9_]+)-+(.*)$", line.strip())
        if m:
            a[m.group(1)] = m.group(2)
    return a
def cells(b):
    p = os.path.join(b, "cells.txt"); out = {}
    if os.path.exists(p):
        for ln in open(p):
            x = ln.strip().split("|", 2)
            if len(x) >= 2:
                out.setdefault(x[1], []).append(x[0])
    return out
def check(tag, seed, off, stop, rows_want, B, R, CE):
    chk = {}; m = glob.glob(os.path.join(R, f"*_{tag}{SUF}")); chk["exactly one run dir on the /data route"] = len(m) == 1; chk["no run dir on /home"] = not (glob.glob(f"{WT}/result/*_{tag}+*") + glob.glob(f"/home/yschoi/GroundedDNA/result/*_{tag}+*")); chk["rc 0, recorded once"] = CE.get(tag) == ["0"]; info = {"tag": tag, "seed": seed, "arm": "OFF" if off else "ON"}
    lp = os.path.join(B, tag + ".log"); log = open(lp, errors="replace").read() if os.path.exists(lp) else ""
    chk["official test isolation line"] = "[p0-stage2] OFFICIAL TEST ISOLATED" in log; chk["no extraction or final-eval line"] = bool(log) and "[final-eval]" not in log and "[extraction]" not in log; chk["route entry line"] = "[entry_route] route=" in log; chk["cell log ends rc=0"] = re.search(r"^rc=0$", log, re.M) is not None
    if len(m) == 1:
        d = m[0]; info["run_dir"] = d; a = args_of(d); want = {"tag": f"['{tag}']", "random_seed": str(seed), "stop_after_epoch": str(stop), "val_split_ratio": "0.0", "selection_mode": "refit", "final_epoch_eval": "True", "evaluation": "False", "hash_target_mode": "siglip_cos", "use_gumbel_softmax": "False", "num_semantic_parts": "5", "num_codebooks": "5", "lambda_wasserstein": "0.15", "disable_text_supervision": str(off), "dataset": "MSCOCO"}
        bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}; chk["recipe, seed, epoch, text arm in args"] = not bad; info["args_mismatch"] = bad
        rows = list(csv.DictReader(open(os.path.join(d, "log.csv")))) if os.path.exists(os.path.join(d, "log.csv")) else []; chk[f"{rows_want} log rows, epochs 0-{rows_want - 1}"] = [int(float(r["epoch"])) for r in rows] == list(range(rows_want)) if rows and "epoch" in rows[0] else False
        tr = [k for k in (rows[0] if rows else {}) if k.startswith("train_")]; miss = sum(1 for r in rows for k in tr if r[k] in ("", None)); nonfin = sum(1 for r in rows for k in tr if r[k] not in ("", None) and not math.isfinite(float(r[k]))); chk["train columns finite"] = bool(tr) and nonfin == 0; info["train_columns"] = len(tr); info["train_blank_values"] = miss
        ev = sum(1 for r in rows for k, v in r.items() if k.startswith("eval_") and v not in ("", None)); info["eval_values_present"] = ev; chk["no eval value in log.csv"] = ev == 0
        fin = os.path.join(d, "model_state_dict.pth"); ce = os.path.join(d, "epoch_ckpt", f"e{stop:03d}", "model_state_dict.pth"); info["final_bytes"] = os.path.getsize(fin) if os.path.exists(fin) else None; info["epoch_ckpt_bytes"] = os.path.getsize(ce) if os.path.exists(ce) else None; chk["final file present"] = bool(info["final_bytes"])
        if rows_want == 45:   # the runner's smoke check also reads only the run-dir weights; a smoke need not save an epoch checkpoint
            chk["e044 checkpoint and args present"] = bool(info["epoch_ckpt_bytes"]) and os.path.exists(os.path.join(os.path.dirname(ce), "args.txt")) and os.path.getsize(os.path.join(os.path.dirname(ce), "args.txt")) > 0
    else:
        chk["recipe, seed, epoch, text arm in args"] = False
    info["checks"] = chk; info["ok"] = all(chk.values()); return info
def pins():
    ok = True
    for f in ("stageV6/SOURCE_DIGESTS_amend21.txt", "stageT/TERMINAL_PINS_20261102.txt", "stageT/route_r2/TERMINAL_PINS_r2.txt"):
        ok = ok and subprocess.run(["sha256sum", "-c", "--quiet", os.path.join(TD, f)], cwd=WT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    return ok
def statuses(runs):
    top = os.path.join(runs, "terminal_refit.status"); t = open(top).read() if os.path.exists(top) else ""; q = sorted(glob.glob(os.path.join(runs, "rtc_*_q*.status"))); rq = [re.search(r"^rc=(\d+)", open(x).read(), re.M) for x in q]
    return {"runner_rc0": re.search(r"^rc=0$", t, re.M) is not None, "queue_status_files": len(q), "queue_rc0": sum(1 for x in rq if x and x.group(1) == "0")}
def main(argv=None):
    p = argparse.ArgumentParser(); p.add_argument("--bundle", default="/data/yschoi/gdna_terminal_route/bundle"); p.add_argument("--result", default="/data/yschoi/gdna_terminal_route/result"); p.add_argument("--runs", default="/data/yschoi/gdna_p3exec_authority/runs"); p.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__))); p.add_argument("--smoke_only", action="store_true"); a = p.parse_args(argv)
    CE = cells(a.bundle); sm = [check(f"{t}_smoke1_s42", 42, t == OFF, 1, 2, a.bundle, a.result, CE) for t in (ON, OFF)]; res = {"smokes": sm}; L = ["# Terminal COCO refit — completion metadata", "", "Refit phase only (decision_vg_completed_refit_only_20261105). No official image, code, label or value was used or is reported. No checkpoint was loaded for this summary. Refit weights, codebook and codes are new: validation semantic evidence does not carry over, and refit completion does not establish decoding, composition or collision goals.", "", "## Smokes (ON and OFF, seed 42, epochs 0 and 1)", "", "| arm | rc 0 | 2 rows | args | train finite | isolation | no extraction | checkpoint | run dir |", "|---|---|---|---|---|---|---|---|---|"]
    def row(x, n):
        c = x["checks"]; return f"| {x['arm']} | {c.get('rc 0, recorded once')} | {c.get(n)} | {c.get('recipe, seed, epoch, text arm in args')} | {c.get('train columns finite')} | {c.get('official test isolation line')} | {c.get('no extraction or final-eval line')} | {c.get('final file present')} | {x.get('run_dir', 'none')} |"
    for x in sm:
        L.append(row(x, "2 log rows, epochs 0-1"))
    ok = all(x["ok"] for x in sm)
    if a.smoke_only:
        print("\n".join(L)); print("smokes ok:", ok); [print(x["tag"], {k: v for k, v in x["checks"].items() if not v}, "args", x.get("args_mismatch"), "eval values", x.get("eval_values_present")) for x in sm]; return 0 if ok else 1
    fu = [check(f"{t}_N44_s{s}", s, t == OFF, 44, 45, a.bundle, a.result, CE) for t in (ON, OFF) for s in SEEDS]; res["cells"] = fu
    L += ["", "## Full cells (e044)", "", "| arm | seed | rc 0 | 45 rows, epochs 0-44 | args | train finite | no eval value | isolation | no extraction | e044 checkpoint, bytes | run dir |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in fu:
        c = x["checks"]; L.append(f"| {x['arm']} | {x['seed']} | {c.get('rc 0, recorded once')} | {c.get('45 log rows, epochs 0-44')} | {c.get('recipe, seed, epoch, text arm in args')} | {c.get('train columns finite')} | {c.get('no eval value in log.csv')} | {c.get('official test isolation line')} | {c.get('no extraction or final-eval line')} | {x.get('epoch_ckpt_bytes')} | {os.path.basename(x.get('run_dir', 'none'))} |")
    pn = pins(); st = statuses(a.runs); res.update(pins=pn, statuses=st); fails = [f"{x['tag']}: {k}" for x in sm + fu for k, v in x["checks"].items() if not v]; ok = ok and all(x["ok"] for x in fu) and pn and st["runner_rc0"] and st["queue_status_files"] == 6 and st["queue_rc0"] == 6; res["complete"] = ok; res["failures"] = fails
    L += ["", f"Pins held after the run (amend21, r1, r2): {pn}. Runner status rc 0: {st['runner_rc0']}. Queue statuses rc 0: {st['queue_rc0']} of {st['queue_status_files']} (6 expected).", "", f"**{'All 2 smokes and 6 cells complete.' if ok else 'NOT complete: ' + '; '.join(fails)}** Encode, score, limit-64 and R2 were not run. Official access stays closed."]
    open(os.path.join(a.out, "SUMMARY_REFIT.md"), "w").write("\n".join(L) + "\n"); json.dump(res, open(os.path.join(a.out, "summary_refit.json"), "w"), indent=1); print("\n".join(L)); return 0 if ok else 1
if __name__ == "__main__":
    sys.exit(main())
