"""T2CT gate-1 checkers (2026-11-29; PREREGISTRATION_T2CT §3 + AMEND1). Files only, no model forward.

  check_t2ct.py goff --new RUN --ref REF --out OUT.json
      G-off prefix gate (TCX nest gate N1/N3/N4/N5 reused; N2 adapted: the reference starts with epochs 0..4 and may have more rows,
      the new run has exactly epochs 0..4): same log.csv header, rows 0..4 identical as strings in every column, e004 checkpoint
      check_equal (same keys, bit-identical tensors), new e004 bytes = its runtime sidecar sha.
  check_t2ct.py run --which goff|gmech --logdir OUT --out OUT.json
      cell checks: runner rc 0, exactly one run dir under the routed result root and none in the worktree result/, route line, no
      Traceback; args.txt vs the 11-24 CPD Flickr s42 reference (AMEND1 F2: no reference key missing; differing shared keys only
      path / date / tag / stop_after_epoch; random_seed 42 and val_split_seed 42 equal to the reference; new keys = exactly the 6
      D-a/D-b defaults the TCX BASE run carries + codon_input_mix with the cell's value); log.csv epochs 0..4, every reference train_*
      column present and finite; for gmech the 16 codon_mix columns: train img / txt and val img finite, w1 in [.5, 1] (AMEND1 F1),
      changed in [0, 1], at least one img changed > 0 (the mix-active evidence, separate from w1); val txt recorded as observed.
Exit 0 only when every check passes; the JSON records every item. Never overwrites OUT."""
import argparse
import csv
import importlib.util
import json
import math
import os
import re
import sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
HERE = os.path.dirname(os.path.abspath(__file__))


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


NG = _mod("nest_gate_for_t2ct", os.path.join(TD, "stageTCX", "nest_gate.py"))     # read_log, sidecar_ok, CS (compact_save)
GT = _mod("gen_t2ct_for_check", os.path.join(HERE, "gen_t2ct.py"))
RES = "/home/yschoi/GroundedDNA/result"
WT_RES = "/home/yschoi/gdna_textdiag/result"
SUF = "+bs+64+e+60+proj_lr+0.001"
REF_RUN = os.path.join(RES, "261124+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPD_N9_s42" + SUF)
TCX_BASE_ARGS = os.path.join(RES, "261128+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPDXB_N59_s42" + SUF, "args.txt")
ROUTE_LINE = "[storage_entry] route=/home/yschoi/GroundedDNA;"
IGNORE = {"date", "save_result_path", "save_log_path", "save_model_state_path", "tag", "stop_after_epoch"}
UPTO = 4
MIX_VALUE = {"goff": "top1", "gmech": "top2_weighted"}
SLOTS = (1, 2, 3, 4)


def arg_lines(p):
    d = {}
    for line in open(p):
        m = re.match(r"^([A-Za-z0-9_]+)-", line.rstrip("\n"))
        if m:
            if m.group(1) in d:
                raise ValueError(f"duplicate key {m.group(1)} in {p}")
            d[m.group(1)] = line.rstrip("\n")
    return d


def value(line, key):
    return line[len(key):].lstrip("-")


def finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v)


def goff_gate(new, ref, upto=UPTO):
    ok, info = {}, {}
    hn, rn = NG.read_log(os.path.join(new, "log.csv")) if os.path.isfile(os.path.join(new, "log.csv")) else ([], [])
    hr, rr = NG.read_log(os.path.join(ref, "log.csv")) if os.path.isfile(os.path.join(ref, "log.csv")) else ([], [])
    ok["O1 same log.csv header"] = bool(hn) and hn == hr
    ei_n = hn.index("epoch") if "epoch" in hn else None
    ei_r = hr.index("epoch") if "epoch" in hr else None
    want = [str(e) for e in range(upto + 1)]
    ok[f"O2 reference rows start with epochs 0..{upto}"] = ei_r is not None and [r[ei_r] for r in rr[:upto + 1]] == want
    ok[f"O2 new rows are exactly epochs 0..{upto}"] = ei_n is not None and [r[ei_n] for r in rn] == want
    bad = [e for e in range(upto + 1) if not (e < len(rn) and e < len(rr) and rn[e] == rr[e])]
    ok[f"O3 rows 0..{upto} identical as strings in every column"] = ok["O1 same log.csv header"] and not bad
    if bad:
        info["differing_epochs"] = bad[:10]
        e = bad[0]
        if e < len(rn) and e < len(rr) and hn == hr:
            info["first_differing_columns"] = [hn[i] for i, (x, y) in enumerate(zip(rn[e], rr[e])) if x != y][:10]
    pn = os.path.join(new, "epoch_ckpt", f"e{upto:03d}", "model_state_dict.pth")
    pr = os.path.join(ref, "epoch_ckpt", f"e{upto:03d}", "model_state_dict.pth")
    try:
        same = os.path.isfile(pn) and os.path.isfile(pr) and bool(NG.CS.check_equal(pn, pr))
    except Exception as ex:                                   # unreadable = failed check
        info["e004_error"] = repr(ex)
        same = False
    ok[f"O4 e{upto:03d} same keys and bit-identical tensors (new vs reference)"] = same
    ok[f"O5 new e{upto:03d} bytes = its runtime sidecar sha"] = NG.sidecar_ok(pn)
    info["ref_e004_sidecar_match"] = NG.sidecar_ok(pr)
    info["ref_e004_sha256"] = NG.sha(pr) if os.path.isfile(pr) else None
    return ok, info


def run_dirs(tag, res=RES, wt_res=WT_RES):
    pat = re.compile(r"^\d{6}\+flickr25k_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    main = sorted(os.path.join(res, d) for d in os.listdir(res) if pat.match(d))
    wt = sorted(os.path.join(wt_res, d) for d in os.listdir(wt_res) if pat.match(d)) if os.path.isdir(wt_res) else []
    return main, wt


def cells_rc(p):
    out = {}
    if os.path.isfile(p):
        for line in open(p):
            line = line.strip()
            if line:
                rc, t = line.split("|", 1)
                out[t] = int(rc)
    return out


def mix_columns():
    return [f"codon_mix_{t}_{q}_s{m}" for t in ("img", "txt") for q in ("w1", "changed") for m in SLOTS]


def check_args(a_path, which, ref_args=None, tcx_args=None):
    ok, info = {}, {}
    a = arg_lines(a_path)
    r = arg_lines(ref_args or os.path.join(REF_RUN, "args.txt"))
    x = arg_lines(tcx_args or TCX_BASE_ARGS)
    ok["no 11-24 CPD reference key missing"] = not sorted(set(r) - set(a))
    differ = sorted(k for k in set(r) & set(a) if k not in IGNORE and a[k] != r[k])
    ok["shared keys equal except path / date / tag / stop_after_epoch (seed NOT excepted, AMEND1 F2)"] = not differ
    if differ:
        info["differing_keys"] = [(k, r[k], a[k]) for k in differ[:10]]
    for k, v in (("random_seed", "42"), ("val_split_seed", "42")):
        ok[f"{k} = {v} and = the reference"] = k in a and k in r and value(a[k], k) == v and value(r[k], k) == v
    ok["stop_after_epoch = 4"] = "stop_after_epoch" in a and value(a["stop_after_epoch"], "stop_after_epoch") == "4"
    expected_new = {k: x[k] for k in set(x) - set(r)}                  # the D-a / D-b default keys on this tree (TCX BASE run)
    new = set(a) - set(r)
    ok["new keys = the 6 TCX-BASE default keys + codon_input_mix"] = len(expected_new) == 6 and new == set(expected_new) | {"codon_input_mix"}
    ok["the 6 default keys carry the TCX BASE values"] = all(a.get(k) == v for k, v in expected_new.items())
    ok[f"codon_input_mix = {MIX_VALUE[which]}"] = "codon_input_mix" in a and value(a["codon_input_mix"], "codon_input_mix") == MIX_VALUE[which]
    ok["tag line names the cell tag"] = "tag" in a and f"['{GT.GATE[which][4]}']" in a["tag"]
    info["new_keys"] = sorted(new)
    return ok, info


def check_log(log_path, which, ref_log=None):
    ok, info = {}, {}
    rows = list(csv.DictReader(open(log_path))) if os.path.isfile(log_path) else []
    ok[f"log.csv epochs 0..{UPTO} in order"] = [r.get("epoch") for r in rows] == [str(e) for e in range(UPTO + 1)]
    with open(ref_log or os.path.join(REF_RUN, "log.csv"), newline="") as f:
        ref_train = [h for h in next(csv.reader(f)) if h.startswith("train_")]
    head = list(rows[0].keys()) if rows else []
    ok["every reference train_* column present"] = bool(ref_train) and all(h in head for h in ref_train)
    ok["every reference train_* value finite in every row"] = bool(rows) and all(finite(r.get(h)) for r in rows for h in ref_train)
    cols = mix_columns()
    if which == "goff":
        ok["no codon_mix column (flag off)"] = not any(h.startswith(("train_codon_mix_", "val_codon_mix_")) for h in head)
        return ok, info
    ok["all 16 train_codon_mix and 16 val_codon_mix columns present"] = all(f"{p}_{c}" in head for p in ("train", "val") for c in cols)
    vals = lambda p, c: [r.get(f"{p}_{c}") for r in rows]                 # noqa: E731
    must_finite = [("train", c) for c in cols] + [("val", c) for c in cols if c.startswith("codon_mix_img_")]
    ok["train img / train txt / val img diagnostics finite in every row"] = bool(rows) and all(finite(v) for p, c in must_finite for v in vals(p, c))
    w1 = [float(v) for p, c in must_finite if "_w1_" in c for v in vals(p, c) if finite(v)]
    ch = [float(v) for p, c in must_finite if "_changed_" in c for v in vals(p, c) if finite(v)]
    ok["every observed w1 in [.5, 1] (AMEND1 F1)"] = bool(w1) and all(0.5 - 1e-6 <= v <= 1.0 + 1e-6 for v in w1)
    ok["every observed changed in [0, 1]"] = bool(ch) and all(-1e-9 <= v <= 1.0 + 1e-9 for v in ch)
    # (supervision ea G1-TRAIN-POSITIVE) AMEND1 F1: the mix-active evidence is a positive img changed in the TRAINING log rows only;
    # the validation values are kept as a separate diagnostic and never satisfy this item.
    tr_ch = [float(v) for c in cols if c.startswith("codon_mix_img_changed_") for v in vals("train", c) if finite(v)]
    va_ch = [float(v) for c in cols if c.startswith("codon_mix_img_changed_") for v in vals("val", c) if finite(v)]
    ok["at least one TRAIN img changed > 0 (mix-active evidence; val not counted)"] = any(v > 0 for v in tr_ch)
    info["val_txt_values"] = {c: vals("val", c) for c in cols if c.startswith("codon_mix_txt_")}
    info["max_train_img_changed"] = max(tr_ch) if tr_ch else None
    info["max_val_img_changed (diagnostic only)"] = max(va_ch) if va_ch else None
    return ok, info


def check_run(which, logdir, res=RES, wt_res=WT_RES, ref_args=None, ref_log=None, tcx_args=None):
    ok = {}
    t = GT.GATE[which][4]
    rc = cells_rc(os.path.join(logdir, "cells.txt"))
    ok[f"{t} runner rc 0"] = rc.get(t) == 0
    main, wt = run_dirs(t, res, wt_res)
    ok[f"{t} exactly one run dir under {res}, none in the worktree result/"] = len(main) == 1 and not wt
    logp = os.path.join(logdir, t + ".log")
    txt = open(logp, errors="replace").read() if os.path.isfile(logp) else ""
    ok[f"{t} cell log names the round-7 route"] = ROUTE_LINE in txt
    ok[f"{t} cell log has no Traceback"] = bool(txt) and "Traceback" not in txt
    info = {}
    if len(main) == 1:
        d = main[0]
        oa, ia = check_args(os.path.join(d, "args.txt"), which, ref_args, tcx_args)
        ol, il = check_log(os.path.join(d, "log.csv"), which, ref_log)
        ok.update({f"{t} {k}": v for k, v in oa.items()})
        ok.update({f"{t} {k}": v for k, v in ol.items()})
        info = {"run_dir": d, **ia, **il}
    return ok, info


def _write(out, rec):
    if os.path.exists(out):
        print(f"{out} exists; refusing")
        return False
    json.dump(rec, open(out, "w"), indent=1)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("goff")
    g.add_argument("--new", required=True)
    g.add_argument("--ref", default=REF_RUN)
    g.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--which", required=True, choices=sorted(MIX_VALUE))
    r.add_argument("--logdir", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--res", default=RES)
    r.add_argument("--wt_res", default=WT_RES)
    r.add_argument("--ref_run", default=REF_RUN)
    r.add_argument("--tcx_args", default=TCX_BASE_ARGS)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    if a.cmd == "goff":
        if not os.path.isdir(a.new) or not os.path.isdir(a.ref) or os.path.abspath(a.new) == os.path.abspath(a.ref):
            print("need two different run dirs")
            return 2
        ok, info = goff_gate(a.new, a.ref)
        rec = {"gate": "G-off", "new_run": os.path.abspath(a.new), "ref_run": os.path.abspath(a.ref), "upto": UPTO}
    else:
        ok, info = check_run(a.which, a.logdir, res=a.res, wt_res=a.wt_res, ref_args=os.path.join(a.ref_run, "args.txt"),
                             ref_log=os.path.join(a.ref_run, "log.csv"), tcx_args=a.tcx_args)
        rec = {"gate": f"run checks {a.which}", "logdir": os.path.abspath(a.logdir), "res": a.res, "ref_run": a.ref_run,
               "tcx_args": a.tcx_args}
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    good = bool(ok) and all(ok.values())
    rec.update({"pass": good, "checks": ok, "info": info})
    if not _write(a.out, rec):
        return 2
    print("PASS" if good else "FAIL", a.out)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
