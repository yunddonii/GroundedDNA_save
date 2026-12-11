"""(2026-11-23, stage V8 R7; audit_R7_implementation items 1 and 3) fixtures of the two stage checkers. Nothing of the stage is written.
  item 3: compare_step.live_checks("SDC", ...) on the stored SDC smoke log (must pass) and on copies with a missing / NaN / +inf / -inf /
          zero validation or training diagnostic (the matching check must fail); HPL: a NaN or out-of-range statistic fails.
  item 1: check_step.main() refuses an R7 arm without v8_<ARM>_cells.status in the given state directory and passes that gate with it;
          status_path() points R7 arms at r7_checks/tmux and earlier arms at the old directory.
Usage: fixture_checkers.py   (exit 0 = every expectation held)"""
import copy, glob, importlib.machinery, importlib.util, io, contextlib, os, sys, tempfile
O = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    ld = importlib.machinery.SourceFileLoader(name, os.path.join(O, name + ".py")); m = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, ld)); ld.exec_module(m); return m


sys.path.insert(0, O); C = _load("compare_step"); K = _load("check_step")
ok = {}


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


for arm, cols in (("SDC", ["val_loss_slot_recon", "val_slot_recon_l0", "val_slot_recon_shuffled", "train_loss_slot_recon", "train_slot_recon_l0", "train_slot_recon_shuffled"]),
                  ("HPL", ["val_routing_pool_empty_frac_s3", "train_routing_pool_slot_share_s1"])):
    d = C.B.rdir(C.G.smoke_tag(arm)); rs = C.B.rows(d); assert len(rs) == 2, (arm, d)
    good = quiet(C.live_checks, arm, "fx", "flickr25k_base", rs)
    ok[f"{arm}: the stored smoke log passes every live check ({len(good)})"] = bool(good) and all(good.values())
    for col in cols:
        bads = ["nan", "inf", "-inf", "", None] + (["0.0"] if arm == "SDC" else ["1.5", "-0.1"])
        for bad in bads + ["<missing column>"]:
            r2 = copy.deepcopy(rs)
            if bad == "<missing column>":
                del r2[1][col]
            else:
                r2[1][col] = bad
            res = quiet(C.live_checks, arm, "fx", "flickr25k_base", r2)
            hit = [k for k, v in res.items() if not v]
            ok[f"{arm}: {col} = {bad!r} at epoch 1 fails its check"] = len(hit) >= 1 and all(f" {col} " in k for k in hit)
# item 1
ok["status_path: R7 arms -> r7_checks/tmux"] = K.status_path("HPL") == os.path.join(O, "r7_checks", "tmux", "v8_HPL_cells.status") and K.status_path("SDC").startswith(os.path.join(O, "r7_checks", "tmux"))
ok["status_path: earlier arms keep the old directory"] = K.status_path("NUL") == "/data/yschoi/gdna_p3exec_authority/runs/v8_NUL_cells.status"
import hashlib
_sha_or_none = lambda q: hashlib.sha256(open(q, "rb").read()).hexdigest() if os.path.isfile(q) else None
_real_before = _sha_or_none(os.path.join(O, "out", "HPL", "COMPARE_CHECKED.md"))
with tempfile.TemporaryDirectory() as t:
    out = os.path.join(t, "out"); runs = os.path.join(t, "runs"); os.makedirs(os.path.join(out, "HPL")); os.makedirs(runs)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = K.main("HPL", out=out, runs=runs)
    ok["no status file -> refused (2) with the status message"] = rc == 2 and "no status file" in buf.getvalue()
    open(os.path.join(runs, "v8_SDC_cells.status"), "w").write("rc=0\n")          # another arm's status does not count
    with contextlib.redirect_stdout(io.StringIO()) as b2:
        rc = K.main("HPL", out=out, runs=runs)
    ok["another arm's status file does not open the gate"] = rc == 2 and "no status file" in b2.getvalue()
    open(os.path.join(runs, "v8_HPL_cells.status"), "w").write("rc=0\n")
    with contextlib.redirect_stdout(io.StringIO()) as b3:
        rc = K.main("HPL", out=out, runs=runs)
    # (2026-11-24) the real out/HPL/COMPARE_CHECKED.md exists since the round-7 chain finished; the fixture works in the temporary out root
    # only, so the real file (if any) must be byte-identical before and after, and nothing "checked" may appear in the temporary root's HPL dir
    # beyond what main() itself reports for a missing comparison.
    ok["with the status file the gate is passed (the next problem is the missing comparison, not the status)"] = "no status file" not in b3.getvalue() and rc in (1, 2)
    ok["the real out/HPL checked report is untouched by the fixture"] = _real_before == _sha_or_none(os.path.join(O, "out", "HPL", "COMPARE_CHECKED.md"))
for k, v in ok.items():
    print(f"[{'PASS' if v else 'FAIL'}] {k}")
print(f"{sum(ok.values())} of {len(ok)} expectations held")
sys.exit(0 if all(ok.values()) else 1)
