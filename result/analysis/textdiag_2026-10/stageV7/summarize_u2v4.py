"""Stage V7 U2 v4 summary (2026-11-16; PREREGISTRATION_U2.md + _V3.md + _V4.md): the U2ST seed-42 cells run WITHOUT the usage entry gate
(user decision 2026-11-16, after the v3 gate result U2ST 7 / 12 / 6 / 14 of 64 was known; post hoc). U2STP is not run (the caption-cluster
target is on hold by the same decision). New file; summarize_u2v3.py and summarize_u2.py are unchanged and supply every reader, tolerance,
harm rule and the three-state verdict. Only three things differ from v3:
  - the namespace is out_v4 (cells) / out_v4_smoke (the pre-launch scorer smoke); the run tags and the route are those of the v3 commands;
  - the arm list is fixed to [U2T] by the pre-registration, not read from a gates_ok.json (there is no gate); U2TP keeps every guard of a
    non-admitted arm (never PASS, never a candidate, no reader call, outputs for it give INCOMPLETE) and is labelled NOT RUN;
  - reported only: floor (e) split into its mAP part and its final-usage part, and the same verdict evaluated without the usage part.
  summarize_u2v4.py --check-smoke   every smoke reading parses; CURRENT Flickr s42 reproduces the recorded values -> out_v4_smoke/smoke_ok.json
  summarize_u2v4.py --check-cells   the three U2ST cells (rc 0, args = CURRENT + parser additions + arm flags, provenance, sphere metadata,
                                    checkpoint, finite log); no U2STP cell may exist
  summarize_u2v4.py                 out_v4/SUMMARY_U2.md, out_v4/summary_u2.json; exit 0 complete, 1 otherwise."""
import importlib.machinery, importlib.util, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_ld = importlib.machinery.SourceFileLoader("summarize_u2v3_for_v4", os.path.join(HERE, "summarize_u2v3.py"))
S3 = importlib.util.module_from_spec(importlib.util.spec_from_loader(_ld.name, _ld)); _ld.exec_module(S3)
B = S3.B; GROUPS = S3.GROUPS
RUN_ARMS = ["U2T"]; NOT_RUN = ["U2TP"]
OUT4 = os.path.join(HERE, "out_v4"); SMOKE = os.path.join(HERE, "out_v4_smoke")
V3_SMOKE_USAGE = "7 / 12 / 6 / 14"
GATE_NOTE = ("v4: the usage entry gate was removed by the user (2026-11-16) after its v3 result was known (U2ST Flickr smoke end "
             + V3_SMOKE_USAGE + " of 64 used; a post-hoc change of the entry rule). U2ST (U2T) was run directly; U2STP (U2TP) was NOT RUN "
             "(the caption-cluster target is on hold by the same user decision).")
REPL = [  # (v3 text, v4 text, must occur)
    ("# Stage V7 U2 v3 (U2S: spherical local quantisation) — seed-42 screen (PREREGISTRATION_U2.md + PREREGISTRATION_U2_V3.md)",
     "# Stage V7 U2 v4 — U2ST seed-42 screen run without the usage entry gate (PREREGISTRATION_U2.md + _V3.md + _V4.md)", True),
    ("Armwise admission (prospective v3 rule): admitted U2T; NOT ADMITTED (usage gate at the Flickr smoke end): U2TP.", GATE_NOTE, True),
    ("- U2TP: NOT ADMITTED (usage gate at the Flickr smoke end); no cell ran; its readings are NOT ESTABLISHED, neither a pass nor a zero gain",
     "- U2TP: NOT RUN (caption-cluster target on hold, user decision 2026-11-16); no cell, no reading; neither a pass nor a zero gain", False),
    ("- Added effect U2TP - U2T: NOT ESTABLISHED (an arm was not admitted); not a zero gain and not a passed control",
     "- Added effect U2TP - U2T: NOT ESTABLISHED (U2TP was not run); not a zero gain and not a passed control", False),
    ("Inconsistent: reading outputs exist for an arm that was not admitted:", "Inconsistent: reading outputs exist for an arm that was not run:", False),
    ("was not admitted and its results are NOT ESTABLISHED", "was not run and its results are NOT ESTABLISHED", False),
    ("| not admitted |", "| not run |", False),
    ("only admitted arm, with a verified PASS", "only arm that was run, with a verified PASS", False),
    ("no admitted arm has a verified PASS", "the arm that was run has no verified PASS", False),
    ("NOT ESTABLISHED (an arm was not admitted)", "NOT ESTABLISHED (U2TP was not run)", False),
]


def relabel(s):
    for old, new, _ in REPL:
        s = s.replace(old, new)
    return s


def point(out):
    B.OUT = out; B.U2O = os.path.join(out, "u2")


S3.admitted = lambda: list(RUN_ARMS)          # v4: fixed by PREREGISTRATION_U2_V4.md; no gates_ok.json is read or written
point(OUT4)


def check_smoke():
    """Parse check of the real scorer outputs through the real readers. The CURRENT values are compared with the recorded ones; the U2ST
    values (smoke checkpoint, epoch 2) are only required to parse and be finite -- they are not a reading of the screen."""
    point(SMOKE); g = "flickr25k_base"; ok = {}
    try:
        c = B.coll("CURRENT", g, 42); m = B.mid("CURRENT", g, 42); n = B.near("CURRENT", g, 42); d = B.dec("CURRENT", g, 42); s = B.s4("CURRENT", g, 42)
        ok["CURRENT readings parse (mideval, collision, near, gstrat, decoding)"] = all(x is not None for x in (c, m, n, d, s))
        ok["CURRENT Flickr s42 = recorded mAP .7425, U/N .536, pair 1.96e-3, no-label 1.50e-4"] = bool(c) and m is not None and round(m, 4) == .7425 \
            and round(c["U_over_N"], 3) == .536 and float(f"{c['pair_collision']:.2e}") == 1.96e-3 and float(f"{c['unrelated_pair_collision']:.2e}") == 1.50e-4
        st = B.jl(os.path.join(B.TD, "stageV6/fixed_sgp_lr05/out/hs0/B0/decoding/flickr25k_base_s42.json"))
        ok["CURRENT decoding = stored hash-0 file (1e-9)"] = bool(d and st) and all(
            abs(d["raw"][lvl][key][i][j] - st[lvl][key][i][j]) <= 1e-9 for lvl in ("codon", "codeword") for key in ("D_slot_by_axis", "coverage")
            for i in range(len(st[lvl][key])) for j in range(len(st[lvl][key][i])))
        uc = B.coll("U2T", g, 42); um = B.mid("U2T", g, 42); un = B.near("U2T", g, 42); ud = B.dec("U2T", g, 42); us4 = B.s4("U2T", g, 42)
        uu = S3.usage(g, ["U2T"])["U2T"]
        ok["U2ST (rigid + sphere) readings parse: mideval, collision, near, gstrat, decoding"] = all(x is not None for x in (uc, um, un, ud, us4))
        fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
        ok["U2ST values finite, 4 axes each"] = bool(uc and un and ud) and fin(um) and fin(uc["U_over_N"]) and fin(uc["unrelated_pair_collision"]) \
            and len(un) == 4 and all(fin(un[i][k]) for i in range(4) for k in ("E1", "N1", "U1")) and len(ud["AP"]) == 4 and all(fin(x) for x in ud["AP"] + ud["cov"])
        ok["U2ST usage file: rigid + sphere on, 1000 rows, 4 local slots"] = bool(uu) and uu.get("rigid_local") is True and (uu.get("u2_meta") or {}).get("sphere_local") is True \
            and uu.get("rows") == 1000 and len(uu.get("slots", {})) == 4
        ok["U2ST usage on the smoke checkpoint = the v3 gate value " + V3_SMOKE_USAGE] = bool(uu) and " / ".join(str(v["used"]) for v in uu["slots"].values()) == V3_SMOKE_USAGE
    finally:
        point(OUT4)
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] smoke: {k}")
    good = bool(ok) and len(ok) == 7 and all(ok.values())
    if good:
        json.dump({"version": "v4", "checks": ok}, open(os.path.join(SMOKE, "smoke_ok.json"), "w"), indent=1)
    return 0 if good else 1


def floors_split(js):
    """Reported only: (e) split, and the pre-registered verdict re-evaluated with the usage part of (e) left out."""
    L = ["", "## Reported only (v4): floor (e) split, and the screen without its final-usage part", "",
         "The verdict above is the unchanged PREREGISTRATION_U2 rule, whose floor (e) includes '>= 32 of 64 codewords used on every local slot' on the "
         "final checkpoint. The lines below are reported, not a verdict.", ""]
    rep = {}
    for a in RUN_ARMS:
        per = {}
        for g in GROUPS:
            m, c = B.mid(a, g, 42), B.mid("CURRENT", g, 42); u = S3.usage(g, [a])[a]["slots"]
            per[g] = {"mAP_floor_ok": m >= c - .02, "mAP_delta": m - c, "usage_floor_ok": all(x["used"] >= 32 for x in u.values()), "used": [x["used"] for x in u.values()]}
            L.append(f"- {a} {g}: mAP@R {m:.4f} vs CURRENT {c:.4f} (delta {m - c:+.4f}; floor -.02 {'ok' if per[g]['mAP_floor_ok'] else 'FAIL'}); "
                     f"final usage {' / '.join(str(x) for x in per[g]['used'])} of 64 (floor 32 {'ok' if per[g]['usage_floor_ok'] else 'FAIL'})")
        arm = [js["groups"][g]["arms"][a] for g in GROUPS]
        n_a = sum(1 for v in arm if v["a_E1_up_axes"] >= 3)
        failed = n_a < 2 or not all(v[k] for v in arm for k in ("b_N1_ok", "c_dec_ok")) or not all(per[g]["mAP_floor_ok"] for g in GROUPS) or any(v["d_harm_state"] == "FAIL" for v in arm)
        unknown = any(v["d_harm_state"] == "untestable" for v in arm)
        state = "FAIL" if failed else "NOT ESTABLISHED" if unknown else "PASS"
        rep[a] = {"per_dataset": per, "state_without_usage_floor": state}
        L.append(f"- {a}: screen items (a)-(d) + mAP floor, without the final-usage floor: {state} (reported; not the pre-registered verdict, not a candidate rule)")
    return L, rep


def summary():
    point(OUT4)
    rc = S3.summary()
    p = os.path.join(OUT4, "SUMMARY_U2.md")
    if not os.path.isfile(p):
        return 1
    md = open(p).read()
    for old, new, must in REPL:
        if must and old not in md:
            print(f"v4 relabel: expected text not found: {old[:60]}..."); return 1
        md = md.replace(old, new)
    if "admitted" in md.lower() or "armwise admission" in md.lower():
        print("v4 relabel: a v3 admission phrase is left in the summary"); return 1
    jp = os.path.join(OUT4, "summary_u2.json")
    if rc == 0:
        js = json.load(open(jp))
        extra, rep = floors_split(js)
        md = md.rstrip("\n") + "\n" + "\n".join(extra) + "\n"
        js.update({"version": "v4", "entry_gate": "removed by user decision 2026-11-16 (post hoc; v3 smoke-end usage U2ST " + V3_SMOKE_USAGE + ")",
                   "run_arms": RUN_ARMS, "not_run": NOT_RUN, "reported_floor_split": rep})
        js.pop("admitted", None); js.pop("not_admitted", None)
        for a in NOT_RUN:
            js["verdict"][a]["state"] = "NOT RUN"
        js["candidate_reason"] = relabel(str(js.get("candidate_reason")))
        js["added_effect_U2TP_minus_U2T"]["state"] = relabel(str(js["added_effect_U2TP_minus_U2T"].get("state")))
        json.dump(js, open(jp, "w"), indent=1, default=str)
    open(p, "w").write(md)
    print("---- v4 summary written ----"); print(md)
    return rc


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(check_smoke() if a == ["--check-smoke"] else S3.check_cells() if a == ["--check-cells"] else summary() if not a else 2)
