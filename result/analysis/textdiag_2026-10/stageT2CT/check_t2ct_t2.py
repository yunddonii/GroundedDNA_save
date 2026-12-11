"""T2CT T2-cell checker (2026-11-29; PREREGISTRATION_T2CT 74d5679a §1-§3 + AMEND1 05b334da F1; manifests/T2_BASE_MANIFEST_<ARM>.json).
Files only, no model forward, no score: it never reads an mAP / SR / interpretability value. Never overwrites OUT. Reuses the tested
helpers of check_t2ct_gnest.py (sha, args parsing, cells.txt, run-dir listing, the per-stage exception contract) unchanged.

  check_t2ct_t2.py preflight --arm A --manifest M --manifest_sha SHA --out OUT.json
      BEFORE the first dispatch: manifest bytes = SHA; version 1, complete, arm = A; exactly the 9 (dataset, seed) entries; P = 44 / 9 / 9,
      L = 59, checkpoints e004..e059; every entry carries the arm's fixed rule (tags, expected args, changed / new keys, base values);
      the base record (A = CURT2: out/curb/CURB_OK.json, pass, 9 PASS, every base run in its run_dirs; A = CPDT2:
      manifests/GREUSE_MANIFEST.json, complete, every base run = its entry's run and every hashed base file = its recorded sha) has the
      manifest sha; every base file exists with the manifest sha; every base args.txt has random_seed = s, val_split_seed 42, stop 59,
      the base tag and the arm's base values (CUR-B: codon_input_mix top1, routing_plan_detach_pool False; XB: no codon_input_mix key,
      routing_plan_detach_pool True); every base log.csv has epochs 0..59. Any miss = exit 1: no cell may start.
  check_t2ct_t2.py gate --arm A --manifest M --manifest_sha SHA --logdir OUT --res RES --wt_res WT_RES --out OUT.json
      AFTER the 9 cells, EVERY entry is evaluated (per-stage exception contract of check_t2ct_gnest._stage). Per entry:
        base files still = the manifest sha; runner rc 0; exactly one run dir under RES, none under WT_RES; route line; no Traceback;
        args vs the OWN-seed base: no base key missing; new keys = exactly the arm's new keys with their values; shared keys equal except
          save paths / date / tag, apart from exactly the arm's changed keys with exactly base -> T2 values; codon_input_mix =
          top2_weighted; random_seed = s and val_split_seed = 42 in both; stop 59 in both; tag lines;
        log: epochs 0..59 in order; header = the base header plus exactly the 32 codon_mix columns; every base train_* value finite in
          every row; train img / txt and val img mix diagnostics finite; every w1 in [.5, 1] (AMEND1 F1); every changed in [0, 1];
          at least one TRAIN img changed > 0 (the mix-active evidence; validation is not counted);
        checkpoints: e004..e059 each present with bytes = its runtime sidecar sha; at P and at L the same state_dict keys, shapes and
          dtypes as the base checkpoint of that epoch (loadability for the later scoring; tensors are NOT compared and differ).
      An entry failing any item is NOT ESTABLISHED: that dataset / seed's T2 - base comparison at P and at L is not established (no rerun,
      no substitute). exit 0 only when all 9 entries pass."""
import argparse
import csv
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = _mod("check_t2ct_gnest_for_t2", os.path.join(HERE, "check_t2ct_gnest.py"))
IGNORE = {"save_result_path", "save_log_path", "save_model_state_path", "date", "tag"}
L = 59
PMAP = {"coco": 44, "nus": 9, "flickr": 9}
SEEDS = (42, 43, 44)
CKPT_EPOCHS = list(range(4, L + 1, 5))
MIX = "top2_weighted"
SLOTS = (1, 2, 3, 4)
RECIPE = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}
ARMS = {
    "CURT2": {"base": "CURB", "changed": {"codon_input_mix": ["top1", MIX]}, "new": {},
              "base_values": {"codon_input_mix": "top1", "routing_plan_detach_pool": "False"}, "base_absent": []},
    "CPDT2": {"base": "CPDXB", "changed": {}, "new": {"codon_input_mix": MIX},
              "base_values": {"routing_plan_detach_pool": "True"}, "base_absent": ["codon_input_mix"]},
}


def tag(ds, arm, s):
    return f"td1_{ds}_{RECIPE[ds]}{arm}_N{L}_s{s}"


def mix_columns():
    return [f"{p}_codon_mix_{t}_{q}_s{m}" for p in ("train", "val") for t in ("img", "txt") for q in ("w1", "changed") for m in SLOTS]


def load_manifest(path, want_sha, arm):
    ok = {}
    got = G.sha(path) if os.path.isfile(path) else None
    ok["manifest bytes = the fixed sha"] = got == want_sha
    try:
        m = json.load(open(path)) if os.path.isfile(path) else {}
        ok["manifest readable as a JSON object"] = isinstance(m, dict)
    except Exception as ex:                                             # an unreadable manifest is a manifest failure, never an entry
        m, ok["manifest readable as a JSON object"] = {}, False
        ok["manifest error: " + type(ex).__name__ + ": " + str(ex)[:300]] = False
    m = m if isinstance(m, dict) else {}
    rule = ARMS.get(arm)
    ok["manifest version 1, complete, arm = the runner's arm"] = rule is not None and m.get("version") == 1 and \
        m.get("complete") is True and not m.get("missing") and m.get("arm") == arm
    ents = m.get("entries", [])
    keys = [(e.get("dataset"), e.get("seed")) for e in ents]
    ok["exactly the 9 (dataset, seed) entries, each once"] = sorted(keys) == sorted((d, s) for d in PMAP for s in SEEDS)
    ok["P = 44 / 9 / 9, L = 59, checkpoints e004..e059"] = all(
        e.get("P") == PMAP.get(e.get("dataset")) and e.get("L") == L and e.get("ckpt_epochs") == CKPT_EPOCHS for e in ents)
    ok["every entry carries the arm's fixed rule (tags, expected args, changed / new keys, base values)"] = rule is not None and all(
        e.get("arm") == arm and e.get("dataset") in PMAP and e.get("t2_tag") == tag(e["dataset"], arm, e.get("seed"))
        and e.get("base_tag") == tag(e["dataset"], rule["base"], e.get("seed"))
        and e.get("expect") == {"random_seed": str(e.get("seed")), "val_split_seed": "42", "stop_after_epoch": str(L), "codon_input_mix": MIX}
        and e.get("changed") == rule["changed"] and e.get("expected_new_keys") == rule["new"]
        and e.get("base_values") == rule["base_values"] and e.get("base_absent") == rule["base_absent"] for e in ents)
    return m, ok


def base_record_ok(m, arm):
    """The base record named by the manifest: bytes = the recorded sha and content that binds every base run of this arm."""
    path, want = (m.get("base_record") or [None, None])[:2]
    if not (path and os.path.isfile(path) and G.sha(path) == want):
        return False
    rec = json.load(open(path))
    ents = m["entries"]
    if arm == "CURT2":
        return os.path.basename(path) == "CURB_OK.json" and rec.get("pass") is True and len(rec.get("entries", {})) == 9 and \
            all(v == "PASS" for v in rec["entries"].values()) and all(e["base_run"] in rec.get("run_dirs", []) for e in ents)
    g = {(x["dataset"], x["seed"]): x for x in rec.get("entries", [])}
    return os.path.basename(path) == "GREUSE_MANIFEST.json" and rec.get("complete") is True and not rec.get("missing") and all(
        (e["dataset"], e["seed"]) in g and g[(e["dataset"], e["seed"])]["run"] == e["base_run"]
        and g[(e["dataset"], e["seed"])]["cpdb_tag"] == e["base_tag"]
        and all(g[(e["dataset"], e["seed"])]["files"].get(k, {}).get("sha256") == f["sha256"] for k, f in e["files"].items()) for e in ents)


def base_files_ok(e):
    return [k for k, r in e["files"].items() if not (r.get("exists") and os.path.isfile(r["path"]) and G.sha(r["path"]) == r["sha256"])]


def base_content_ok(e):
    ok = {}
    b = G.arg_values(e["files"]["args.txt"]["path"])
    s = str(e["seed"])
    ok["base args: random_seed = s, val_split_seed = 42, stop_after_epoch = 59"] = \
        b.get("random_seed") == s and b.get("val_split_seed") == "42" and b.get("stop_after_epoch") == str(L)
    ok["base args: tag line names the base tag"] = f"['{e['base_tag']}']" in b.get("tag", "")
    ok["base args: the arm's base values"] = all(b.get(k) == v for k, v in e["base_values"].items())
    ok["base args: the arm's absent keys are absent"] = all(k not in b for k in e["base_absent"])
    rows = list(csv.DictReader(open(e["files"]["log.csv"]["path"])))
    ok["base log: epochs 0..59 in order"] = [r.get("epoch") for r in rows] == [str(i) for i in range(L + 1)]
    return ok


def check_args(new_args, base_args, e):
    ok, info = {}, {}
    a, r = G.arg_values(new_args), G.arg_values(base_args)
    s = str(e["seed"])
    ok["no base key missing"] = not sorted(set(r) - set(a))
    exp = e["expected_new_keys"]
    new = {k: a[k] for k in set(a) - set(r)}
    ok["new keys = exactly the arm's new keys"] = set(new) == set(exp)
    ok["every new key carries exactly the expected value"] = set(new) == set(exp) and all(new[k] == v for k, v in exp.items())
    differ = sorted(k for k in set(r) & set(a) if k not in IGNORE and a[k] != r[k])
    ok["shared keys equal except save paths / date / tag, apart from exactly the arm's changed keys"] = set(differ) == set(e["changed"])
    ok["every changed key goes exactly base value -> T2 value"] = all(r.get(k) == b and a.get(k) == t for k, (b, t) in e["changed"].items())
    if set(differ) != set(e["changed"]) or set(new) != set(exp):
        info["args_diff"] = {"differing": [(k, r[k], a[k]) for k in differ[:10]], "new": sorted(new)[:10]}
    ok[f"codon_input_mix = {MIX}"] = a.get("codon_input_mix") == MIX
    ok[f"random_seed = {s} in both"] = a.get("random_seed") == s and r.get("random_seed") == s
    ok["val_split_seed = 42 in both"] = a.get("val_split_seed") == "42" and r.get("val_split_seed") == "42"
    ok[f"stop_after_epoch = {L} in both"] = a.get("stop_after_epoch") == str(L) and r.get("stop_after_epoch") == str(L)
    ok["tag line names the T2 tag"] = f"['{e['t2_tag']}']" in a.get("tag", "")
    return ok, info


def check_log(new_log, base_log):
    ok, info = {}, {}
    with open(new_log, newline="") as f:
        hn = next(csv.reader(f), [])
    with open(base_log, newline="") as f:
        hb = next(csv.reader(f), [])
    rows = list(csv.DictReader(open(new_log)))
    cols = mix_columns()
    ok[f"log.csv epochs 0..{L} in order"] = [r.get("epoch") for r in rows] == [str(i) for i in range(L + 1)]
    ok["header = the base header plus exactly the 32 codon_mix columns"] = bool(hb) and \
        [h for h in hn if h not in set(cols)] == hb and sorted(set(hn) - set(hb)) == sorted(cols) and len(hn) == len(hb) + len(cols)
    base_train = [h for h in hb if h.startswith("train_")]
    ok["every base train_* value present and finite in every row"] = bool(rows) and bool(base_train) and \
        all(G.finite(r.get(h)) for r in rows for h in base_train)
    must = [c for c in cols if c.startswith("train_") or c.startswith("val_codon_mix_img_")]
    ok["train img / train txt / val img mix diagnostics finite in every row"] = bool(rows) and all(G.finite(r.get(c)) for r in rows for c in must)
    w1 = [float(r[c]) for r in rows for c in must if "_w1_" in c and G.finite(r.get(c))]
    ch = [float(r[c]) for r in rows for c in must if "_changed_" in c and G.finite(r.get(c))]
    ok["every observed w1 in [.5, 1] (AMEND1 F1)"] = bool(w1) and all(0.5 - 1e-6 <= v <= 1.0 + 1e-6 for v in w1)
    ok["every observed changed in [0, 1]"] = bool(ch) and all(-1e-9 <= v <= 1.0 + 1e-9 for v in ch)
    tr = [float(r[c]) for r in rows for c in cols if c.startswith("train_codon_mix_img_changed_") and G.finite(r.get(c))]
    ok["at least one TRAIN img changed > 0 (mix-active evidence; val not counted)"] = any(v > 0 for v in tr)
    info["max_train_img_changed"] = max(tr) if tr else None
    return ok, info


def _keys_shapes(p):
    import torch
    sd = torch.load(p, map_location="cpu", weights_only=False)
    return {k: (tuple(v.shape), str(v.dtype)) if torch.is_tensor(v) else ("non-tensor", type(v).__name__) for k, v in sd.items()}


def check_ckpts(d, e):
    ok = {}
    for ep in e["ckpt_epochs"]:
        p = os.path.join(d, "epoch_ckpt", f"e{ep:03d}", "model_state_dict.pth")
        ok[f"e{ep:03d} present and bytes = its runtime sidecar sha"] = G.NG.sidecar_ok(p)
    for ep in (e["P"], e["L"]):
        p = os.path.join(d, "epoch_ckpt", f"e{ep:03d}", "model_state_dict.pth")
        b = e["files"][f"epoch_ckpt/e{ep:03d}/model_state_dict.pth"]["path"]
        ok[f"e{ep:03d} same state_dict keys, shapes and dtypes as the base e{ep:03d}"] = os.path.isfile(p) and _keys_shapes(p) == _keys_shapes(b)
    return ok


def entry_gate(e, logdir, res, wt_res):
    ok, info = {}, {}
    bad = G._stage(ok, info, "base files", base_files_ok, e)
    ok["base files still = the manifest sha"] = bad == []
    if bad:
        info["base_files_changed_or_missing"] = bad
    t, ds = e["t2_tag"], e["dataset"]
    rcs = G._stage(ok, info, "runner rc", G.cells_rc, os.path.join(logdir, "cells.txt"))
    ok["runner rc 0"] = rcs is not None and rcs.get(t) == 0
    dirs = G._stage(ok, info, "run dirs", G.run_dirs, ds, t, res, wt_res)
    main, wt = dirs if dirs is not None else ([], ["<run-dir listing failed>"])
    ok[f"exactly one run dir under {res}, none in the worktree result/"] = len(main) == 1 and not wt
    txt = G._stage(ok, info, "cell log", G._read, os.path.join(logdir, t + ".log")) or ""
    ok["cell log names the round-7 route"] = G.ROUTE_LINE in txt
    ok["cell log has no Traceback"] = bool(txt) and "Traceback" not in txt
    if len(main) == 1 and not wt and bad == []:                      # an ambiguous or changed entry is not read further
        d = main[0]
        r = G._stage(ok, info, "args", check_args, os.path.join(d, "args.txt"), e["files"]["args.txt"]["path"], e)
        if r is not None:
            ok.update({f"args: {k}": v for k, v in r[0].items()})
            info.update(r[1])
        r = G._stage(ok, info, "log", check_log, os.path.join(d, "log.csv"), e["files"]["log.csv"]["path"])
        if r is not None:
            ok.update({f"log: {k}": v for k, v in r[0].items()})
            info.update(r[1])
        r = G._stage(ok, info, "checkpoints", check_ckpts, d, e)
        if r is not None:
            ok.update({f"ckpt: {k}": v for k, v in r.items()})
        info["run_dir"] = d
    elif len(main) == 1:
        info["run_dir"] = main[0]
    return ok, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "gate"):
        p = sub.add_parser(name)
        p.add_argument("--arm", required=True, choices=sorted(ARMS))
        p.add_argument("--manifest", required=True)
        p.add_argument("--manifest_sha", required=True)
        p.add_argument("--out", required=True)
        if name == "gate":
            p.add_argument("--logdir", required=True)
            p.add_argument("--res", required=True)
            p.add_argument("--wt_res", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    m, mok = load_manifest(a.manifest, a.manifest_sha, a.arm)
    rec = {"gate": f"T2 {a.cmd} ({a.arm})", "arm": a.arm, "manifest": [a.manifest, a.manifest_sha], "manifest_checks": mok}
    if not all(mok.values()):
        rec["pass"] = False
        json.dump(rec, open(a.out, "x"), indent=1)
        for k, v in mok.items():
            print(f"[{'PASS' if v else 'FAIL'}] {k}")
        print("FAIL (manifest)")
        return 1
    if a.cmd == "preflight":
        pok, pinfo = {}, {}
        br = G._stage(pok, pinfo, "base record", base_record_ok, m, a.arm)
        pok["the base record has the manifest sha and binds every base run"] = br is True
        problems = {}
        for e in m["entries"]:
            eok, einfo = {}, {}
            b = G._stage(eok, einfo, "base files", base_files_ok, e)
            c = G._stage(eok, einfo, "base content", base_content_ok, e) if b == [] else None
            bad = (list(b) if b is not None else []) + [k for k, v in eok.items() if not v] + \
                  ([k for k, v in c.items() if not v] if c is not None else [])
            if b is not None and b and c is None:
                bad.append("base content not read (a base file is missing or changed)")
            if einfo.get("errors"):
                bad.append("<exception> " + json.dumps(einfo["errors"])[:1500])
            if bad:
                problems[f"{e.get('dataset')}_s{e.get('seed')}"] = bad
        rec.update({"preflight_checks": pok, "base_problems": problems, "errors": pinfo.get("errors", [])})
        rec["pass"] = all(pok.values()) and not problems
        for k, v in list(mok.items()) + list(pok.items()):
            print(f"[{'PASS' if v else 'FAIL'}] {k}")
        print(f"[{'PASS' if not problems else 'FAIL'}] every base file has the manifest sha and the expected content ({len(m['entries'])} entries)")
        for k, v in problems.items():
            print(f"  {k}: {v[:6]}")
    else:
        ents = {}
        for e in m["entries"]:
            try:
                ok, info = entry_gate(e, a.logdir, a.res, a.wt_res)
            except Exception as ex:                                     # outside the stages: the entry fails, the loop goes on
                ok = {"entry: evaluated without an exception": False}
                info = {"errors": [{"stage": "entry", "type": type(ex).__name__, "message": str(ex)[:2000],
                                    "file": getattr(ex, "filename", None)}]}
            key = f"{e.get('dataset')}_s{e.get('seed')}"
            good = bool(ok) and all(ok.values())
            ents[key] = {"status": "PASS" if good else "NOT ESTABLISHED", "checks": ok, "failed": [k for k, v in ok.items() if not v],
                         "info": info}
            print(f"{key}: {ents[key]['status']} ({sum(ok.values())}/{len(ok)})" + (f" failed: {ents[key]['failed'][:4]}" if not good else ""))
        rec["entries"] = ents
        rec["pass"] = all(v["status"] == "PASS" for v in ents.values()) and len(ents) == 9
    json.dump(rec, open(a.out, "x"), indent=1)
    print("PASS" if rec["pass"] else "FAIL", a.out)
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
