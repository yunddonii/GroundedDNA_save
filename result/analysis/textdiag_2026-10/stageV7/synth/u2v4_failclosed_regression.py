"""Whole-path regression for check_u2v4.py (amendment 1, 2026-11-16): the REAL summary() of the unchanged summarize_u2v4.py followed by the
REAL main() of the checker given as argv[1], on synthetic readings in temporary directories. No real run, cache, checkpoint or reading is
touched by the synthetic cases; the last block reads the real pre-launch smoke outputs (out_v4_smoke, read-only) through the validators.
Valid input (verdict and candidate must be those of the chain summary, unchanged):
  FA passing -> VALIDATED, PASS, candidate U2T          FB no E1 gain -> VALIDATED, FAIL
  FC reference count 10 (legitimate low support) -> VALIDATED, NOT ESTABLISHED, no candidate
  FD final usage 10 / 40 / 40 / 40 -> VALIDATED, FAIL, reported-only state PASS
Malformed input (the chain summary may say PASS; the checker must give INCOMPLETE, no verdict, no candidate):
  F1 nan_harm (U2T U1 = NaN)        F2 empty_usage (no slot)        F3 partial_usage (slot 1 only)        [the three supervision reproductions]
  F4 CURRENT seed-43 E1 = NaN       F5 used = 65                    F6 used = 40.0 (not an integer)       F7 used = True
  F8 slots 1, 2, 3, 5               F9 usage measured on 999 rows   F10 usage without the sphere           F11 usage of another checkpoint
  F12 decoding AP with 3 values     F13 mAP@R = NaN                 F14 no-label collision = inf          F15 a reader raises
  F16 near with 5 axes              F17 U2T collision reading missing
Chain summary: F18 missing -> INCOMPLETE      F19 tampered (harm state changed) -> INCOMPLETE      F20 a checked report already exists -> refused (2)
Usage: u2v4_failclosed_regression.py CHECK_U2V4.py     exit 0 only if every expectation holds."""
import contextlib, importlib.machinery, importlib.util, io, json, math, os, sys, tempfile

_ld = importlib.machinery.SourceFileLoader("CK", sys.argv[1]); C = importlib.util.module_from_spec(importlib.util.spec_from_loader(_ld.name, _ld)); _ld.exec_module(C)
S4, S3, B = C.S4, C.S3, C.B; ok = True
REAL = {k: getattr(B, k) for k in ("near", "dec", "coll", "mid", "s4", "positive_controls")}; REAL_USAGE = S3.usage
NAN, INF = float("nan"), float("inf")


def expect(name, cond):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name)


def quiet(f):
    with contextlib.redirect_stdout(io.StringIO()):
        return f()


def usage_rec(g, used=(40, 40, 40, 40), slots=("1", "2", "3", "4"), rows=1000, sphere=True, ckpt=None):
    return {"run": f"/x/261116+ds_setting1_{B.tag(g, 'U2T', 42)}+bs+64+e+60+proj_lr+0.001", "ckpt": ckpt or f"epoch_ckpt/{B.EPOCH[g]}/model_state_dict.pth", "init": False,
            "rows": rows, "K": 64, "rigid_local": True, "u2_meta": {"sphere_local": sphere, "scale": S3.SCALE},
            "slots": {m: {"used": used[i], "perplexity": 20.0} for i, m in enumerate(slots)}}


def readings(cur_count=500, t_e1=.30, usage_kw=None, mut=None):
    """mut(kind, arm, g, s, value) -> value lets a case damage one reading."""
    mut = mut or (lambda kind, arm, g, s, v: v)

    def near(arm, g, s):
        e1 = .20 if arm == "CURRENT" else t_e1
        cnt = cur_count if arm == "CURRENT" else 10 ** 4
        return mut("near", arm, g, s, {i: {"axis": f"ax{i}", "E1": e1 + .001 * (s - 42), "N1": .60, "U1": .02, "U1_count": cnt, "share_pairs": 1000, "pairs": 10 ** 6, "bd": {}} for i in range(4)})

    B.near = near
    B.coll = lambda arm, g, s: mut("coll", arm, g, s, {"U_over_N": .5, "pair_collision": 1e-3, "unrelated_pair_collision": .010, "unrelated_colliding_pairs": cur_count if arm == "CURRENT" else 10 ** 4})
    B.dec = lambda arm, g, s: mut("dec", arm, g, s, {"AP": [.5] * 4, "cov": [.9] * 4, "raw": {}})
    B.mid = lambda arm, g, s: mut("mid", arm, g, s, .70)
    B.s4 = lambda arm, g, s: .30
    S3.usage = lambda g, arms: {a: mut("usage", a, g, 42, usage_rec(g, **(usage_kw or {}))) for a in arms}
    B.positive_controls = lambda: {"synthetic readings (regression)": True}


def run(name, chain=True, tamper=None, pre_existing=False, **kw):
    readings(**kw)
    with tempfile.TemporaryDirectory() as d:
        S4.OUT4 = d; crc = None; cjs = None
        if chain:
            try:
                crc = quiet(S4.summary)
            except Exception as e:                                   # the unchanged chain summary may crash on malformed input; that is its own (closed) failure
                crc = f"raised {type(e).__name__}"
            p = os.path.join(d, "summary_u2.json")
            if os.path.isfile(p):
                cjs = json.load(open(p))
                if tamper:
                    tamper(cjs); json.dump(cjs, open(p, "w"))
        if pre_existing:
            open(os.path.join(d, "SUMMARY_U2_CHECKED.md"), "w").write("old\n")
        rc = quiet(C.main)
        j = os.path.join(d, "summary_u2_checked.json"); m = os.path.join(d, "SUMMARY_U2_CHECKED.md")
        js = json.load(open(j)) if os.path.isfile(j) else None; md = open(m).read() if os.path.isfile(m) else None
    cst = cjs and cjs["verdict"]["U2T"]["state"]
    print(f"case {name}: chain rc {crc} state {cst} candidate {cjs and cjs['candidate']} | checker rc {rc} state {js and js['state']} candidate {js and js['candidate']}")
    return crc, cjs, rc, js, md


def valid(name, want_state, want_cand, **kw):
    crc, cjs, rc, js, md = run(name, **kw)
    expect(f"{name} valid input: VALIDATED, verdict {want_state} and candidate {want_cand} exactly as in the chain summary",
           crc == 0 and rc == 0 and js["state"] == "VALIDATED" and js["verdict"] == cjs["verdict"] and js["verdict"]["U2T"]["state"] == want_state
           and js["candidate"] == cjs["candidate"] == want_cand and "VALIDATED" in md and "INCOMPLETE" not in md)
    return js


def broken(name, needle, chain_pass=None, **kw):
    crc, cjs, rc, js, md = run(name, **kw)
    good = rc == 1 and js is not None and js["state"] == "INCOMPLETE" and js["candidate"] is None and js["verdict"] is None and "INCOMPLETE" in md \
        and "not a scientific FAIL" in md and "VALIDATED" not in md and any(needle in p for p in js["problems"])
    if chain_pass:
        good = good and crc == 0 and cjs["verdict"]["U2T"]["state"] == "PASS" and cjs["candidate"] == "U2T"       # the pre-fix false PASS is reproduced
    expect(f"{name} -> INCOMPLETE, no verdict, no candidate ({needle})" + ("; chain summary alone said PASS / candidate U2T" if chain_pass else ""), good)


def dmg(kind, arm=None, g=None, s=None, f=None):
    def mut(k, a, gg, ss, v):
        if k == kind and (arm is None or a == arm) and (g is None or gg == g) and (s is None or ss == s):
            return f(v)
        return v
    return mut


def setv(v, path, val):
    o = v
    for k in path[:-1]:
        o = o[k]
    o[path[-1]] = val; return v


def raiser(v):
    raise KeyError("per_axis")


valid("FA", "PASS", "U2T")
valid("FB", "FAIL", None, t_e1=.20)
valid("FC", "NOT ESTABLISHED", None, cur_count=10)
js = valid("FD", "FAIL", None, usage_kw={"used": (10, 40, 40, 40)})
expect("FD the reported-only state without the usage floor is carried over (PASS)", js and js["state_without_usage_floor_reported"] == "PASS")
broken("F1 nan_harm", "U1 not a finite value", chain_pass=True, mut=dmg("near", "U2T", f=lambda v: {i: {**a, "U1": NAN} for i, a in v.items()}))
broken("F2 empty_usage", "not exactly local slots 1-4", chain_pass=True, usage_kw={"slots": (), "used": ()})
broken("F3 partial_usage", "not exactly local slots 1-4", chain_pass=True, usage_kw={"slots": ("1",), "used": (40,)})
broken("F4 CURRENT s43 E1 NaN", "CURRENT coco_T10W15 s43 near", mut=dmg("near", "CURRENT", "coco_T10W15", 43, lambda v: setv(v, (2, "E1"), NAN)))
broken("F5 used 65", "used is not an integer in 0..64", usage_kw={"used": (65, 40, 40, 40)})
broken("F6 used 40.0", "used is not an integer in 0..64", usage_kw={"used": (40.0, 40, 40, 40)})
broken("F7 used True", "used is not an integer in 0..64", usage_kw={"used": (True, 40, 40, 40)})
broken("F8 slots 1 2 3 5", "not exactly local slots 1-4", usage_kw={"slots": ("1", "2", "3", "5")})
broken("F9 usage on 999 rows", "rows = 1000", usage_kw={"rows": 999})
broken("F10 usage without the sphere", "sphere_local on", usage_kw={"sphere": False})
broken("F11 usage of another checkpoint", "final epoch checkpoint", usage_kw={"ckpt": "model_state_dict.pth"})
broken("F12 decoding AP with 3 values", "decoding AP", mut=dmg("dec", "U2T", "nus_base", f=lambda v: setv(v, ("AP",), [.5] * 3)))
broken("F13 mAP NaN", "mAP@R", mut=dmg("mid", "U2T", "flickr25k_base", f=lambda v: NAN))
broken("F14 no-label collision inf", "unrelated_pair_collision", mut=dmg("coll", "U2T", f=lambda v: setv(v, ("unrelated_pair_collision",), INF)))
broken("F15 a reader raises", "reader error KeyError", mut=dmg("near", "U2T", "coco_T10W15", f=raiser))
broken("F16 near with 5 axes", "not exactly 4 axes", mut=dmg("near", "U2T", f=lambda v: {**v, 4: dict(v[0])}))
broken("F17 a U2T collision reading is missing", "collision: missing", mut=dmg("coll", "U2T", "nus_base", f=lambda v: None))
broken("F18 chain summary missing", "chain summary", chain=False)
broken("F19 chain summary tampered (harm state)", "disagrees with the guarded recomputation",
       tamper=lambda j: j["groups"]["nus_base"]["arms"]["U2T"].__setitem__("d_harm_state", "untestable"))
crc, cjs, rc, js, md = run("F20", pre_existing=True)
expect("F20 an existing checked report is not overwritten (exit 2)", rc == 2 and js is None and md == "old\n")

# ------------------------------------------------------------------ the validators on REAL scorer output (read-only: out_v4_smoke)
for k, v in REAL.items():
    setattr(B, k, v)
S3.usage = REAL_USAGE; S4.point(S4.SMOKE); g = "flickr25k_base"
for arm in ("CURRENT", "U2T"):
    expect(f"real smoke output {arm}: near / decoding / collision / mAP pass the validators",
           C.v_near(B.near(arm, g, 42)) == [] and C.v_dec(B.dec(arm, g, 42)) == [] and C.v_coll(B.coll(arm, g, 42)) == [] and C.num(B.mid(arm, g, 42)))
u = S3.usage(g, ["U2T"])["U2T"]; bad = C.v_usage(u, g)
expect("real smoke usage file: slots / rows / K / rigid / sphere accepted; refused only as 'not the final epoch checkpoint of this cell'",
       sorted(bad) == sorted(["usage metadata: final epoch checkpoint does not hold", "usage metadata: run of this cell does not hold"]))
S4.point(S4.OUT4)
print("REGRESSION", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
