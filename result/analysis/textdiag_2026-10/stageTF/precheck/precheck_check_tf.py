"""Static pre-verification of check_tf.py on REAL artifacts (2026-12-11; PREREGISTRATION_TF.md section 6). Read-only on the real runs;
scratch copies go to a temporary directory that is removed at the end. Prints one line per expectation; exit 0 only if all hold.
  N1 a real stage-TW arm run (window .4/.8) checked as BU0TFS: args fail exactly on the two window items, every other args item passes.
  P1 a scratch copy of the same args.txt with the BU0TFS window written in: every args item passes.
  N2 the same scratch copy with the BU0TFD window .65/.99 replaced by .65/1.0: the "mask applied" item fails (window would be ignored).
  P2 the real TW log checked against the BU0 log (is_arm): every log item passes (mean k < 4 in every row; epoch-0 k differs).
  N3 a scratch log copy with val_routing_mean_effective_k = 4.0 in one row: exactly the val mask-active item fails.
  N4 a scratch log copy whose epoch-0 train_routing_mean_effective_k equals BU0's: exactly the epoch-0 differs item fails."""
import csv, importlib.util, os, shutil, sys, tempfile
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
spec = importlib.util.spec_from_file_location("check_tf_pc", os.path.join(TD, "stageTF", "check_tf.py"))
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
TWG = importlib.util.module_from_spec(importlib.util.spec_from_file_location("gen_tw_pc", os.path.join(TD, "stageTW", "gen_tw.py")))
TWG.__spec__.loader.exec_module(TWG)
ds, s = "flickr", 42
m, w = C.run_dirs(ds, TWG.arm_tag(ds, s)); assert len(m) == 1 and not w
tw = m[0]; bu0 = C.bu0_dir(ds, s)
res = []
def expect(name, cond):
    res.append(cond); print(("OK  " if cond else "BAD ") + name)

ok, _ = C.check_args(os.path.join(tw, "args.txt"), os.path.join(bu0, "args.txt"), True, 59, ds, "BU0TFS")
bad = sorted(k for k, v in ok.items() if not v)
expect(f"N1 TW args as BU0TFS fail exactly the window items: {bad}", bad == sorted(k for k in ok if k.startswith("routing_adaptive_topp_m")) and len(bad) == 2)
tmp = tempfile.mkdtemp(prefix="pc_tf_", dir=os.path.dirname(os.path.abspath(__file__)))
try:
    def rewrite_args(lo, hi):
        p = os.path.join(tmp, f"args_{lo}_{hi}.txt")
        # rewrite by parsing key / value padding exactly as arg_values reads it
        lines = open(os.path.join(tw, "args.txt")).read().split("\n")
        new = []
        for line in lines:
            for key, val in (("routing_adaptive_topp_min", lo), ("routing_adaptive_topp_max", hi)):
                if line.startswith(key + "-"):
                    old = C.arg_values(os.path.join(tw, "args.txt"))[key]
                    assert line.endswith(old), (line, old)
                    line = line[: len(line) - len(old)] + val
            new.append(line)
        open(p, "w").write("\n".join(new))
        return p
    pa = rewrite_args("0.55", "0.9")
    ok, _ = C.check_args(pa, os.path.join(bu0, "args.txt"), True, 59, ds, "BU0TFS")
    bad = sorted(k for k, v in ok.items() if not v)
    expect(f"P1 scratch args with the BU0TFS window pass every args item: {bad}", not bad)
    pb = rewrite_args("0.65", "1.0")
    ok, _ = C.check_args(pb, os.path.join(bu0, "args.txt"), True, 59, ds, "BU0TFD")
    bad = sorted(k for k, v in ok.items() if not v)
    expect(f"N2 window .65/1.0 fails the mask-applied item (and the max item): {bad}", "window 0 < min <= max < 1 (mask applied)" in bad
           and all(k.startswith("routing_adaptive_topp_max") or k.startswith("window") for k in bad))
    ok, info = C.check_log(os.path.join(tw, "log.csv"), os.path.join(bu0, "log.csv"), True, 59)
    bad = sorted(k for k, v in ok.items() if not v)
    expect(f"P2 real TW log passes every log item: {bad}", not bad)
    hdr, body = C.read_rows(os.path.join(tw, "log.csv"))
    col = {h: i for i, h in enumerate(hdr)}
    def write_log(rows, name):
        p = os.path.join(tmp, name)
        with open(p, "w", newline="") as f:
            wr = csv.writer(f); wr.writerow(hdr); wr.writerows(rows)
        return p
    b3 = [list(r) for r in body]; b3[30][col["val_routing_mean_effective_k"]] = "4.0"
    ok, _ = C.check_log(write_log(b3, "log_k4.csv"), os.path.join(bu0, "log.csv"), True, 59)
    bad = sorted(k for k, v in ok.items() if not v)
    expect(f"N3 one val row at k = 4.0 fails exactly the val mask-active item: {bad}", len(bad) == 1 and bad[0].startswith("mechanism: val_routing_mean_effective_k"))
    hb, bb = C.read_rows(os.path.join(bu0, "log.csv")); cb = {h: i for i, h in enumerate(hb)}
    b4 = [list(r) for r in body]; b4[0][col["train_routing_mean_effective_k"]] = bb[0][cb["train_routing_mean_effective_k"]]
    ok, _ = C.check_log(write_log(b4, "log_e0.csv"), os.path.join(bu0, "log.csv"), True, 59)
    bad = sorted(k for k, v in ok.items() if not v)
    expect(f"N4 epoch-0 k equal to BU0's fails exactly the differs item: {bad}", bad == ["mechanism: epoch-0 train_routing_mean_effective_k differs from BU0's"])
finally:
    shutil.rmtree(tmp)
print("ALL OK" if all(res) else "SOME EXPECTATION FAILED", f"{sum(res)}/{len(res)}")
sys.exit(0 if all(res) else 1)
