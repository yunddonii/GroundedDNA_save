"""Stage V7 U2 v4 — fail-closed validation of the summary inputs and the checked report (amendment 1, 2026-11-16; supervision audit
audit_u2_v4_launch_20261116: a NaN U1 was read as harm 'ok', and a final-usage file with no slot or one slot passed all(...), so synthetic
malformed input could become PASS / candidate U2T). New file. summarize_u2.py / summarize_u2v3.py / summarize_u2v4.py are unchanged and
pinned (the running chain calls summarize_u2v4.py at its end); this file is run AFTER the chain and decides whether its summary may be read.
  - Every reading the verdict uses is taken through the same readers as the summary and must be present, finite, in range and correctly
    shaped: near (exactly 4 axes; E1 / N1 / U1 in [0, 1]; pair counts), decoding (4 AP and 4 coverage values in [0, 1]), collisions
    (U/N, pair and no-label collision in [0, 1]; a pair count), mAP@R in [0, 1], for CURRENT seeds 42-44 and U2T seed 42 on the three
    datasets; final usage of U2T: exactly local slots 1-4, integer used counts in 0..64, 1,000 rows, K 64, rigid + sphere on, the final
    epoch checkpoint of the right run. Applied harm ratios must be finite.
  - Any missing / malformed / non-finite required input, a reader error, or a missing or inconsistent chain summary gives INCOMPLETE:
    no reading is interpreted, no verdict, no candidate. It is not a scientific FAIL and not an invented zero.
  - Valid input changes nothing: the verdict, thresholds, the three-state harm rule (a reference count < 50 stays 'untestable' ->
    NOT ESTABLISHED) and the candidate are those of the chain summary, which is cross-checked on the two repaired items (harm state,
    floor (e) with exactly four slots) and then reported as VALIDATED.
Usage: check_u2v4.py   -> out_v4/SUMMARY_U2_CHECKED.md, out_v4/summary_u2_checked.json; exit 0 VALIDATED, 1 INCOMPLETE, 2 refused."""
import hashlib, importlib.machinery, importlib.util, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_ld = importlib.machinery.SourceFileLoader("summarize_u2v4_for_check", os.path.join(HERE, "summarize_u2v4.py"))
S4 = importlib.util.module_from_spec(importlib.util.spec_from_loader(_ld.name, _ld)); _ld.exec_module(S4)
S3, B = S4.S3, S4.B
GROUPS, SEEDS, ARM = S4.GROUPS, B.SEEDS, "U2T"
STATUS = "/data/yschoi/gdna_p3exec_authority/runs/v7u2v4_cells.status"
SLOTS = ("1", "2", "3", "4"); K = 64; ROWS = 1000
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def num(x, lo=0.0, hi=1.0):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and lo <= x <= hi


def cnt(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def v_near(r):
    if not isinstance(r, dict) or sorted(r.keys(), key=str) != [0, 1, 2, 3]:
        return ["near: not exactly 4 axes"]
    bad = []
    for i in range(4):
        a = r[i]
        if not isinstance(a, dict):
            bad.append(f"near axis {i}: not a record"); continue
        bad += [f"near axis {i} {k} not a finite value in [0, 1]" for k in ("E1", "N1", "U1") if not num(a.get(k))]
        bad += [f"near axis {i} {k} not a count" for k in ("U1_count", "share_pairs", "pairs") if not cnt(a.get(k))]
        if cnt(a.get("share_pairs")) and cnt(a.get("pairs")) and not 0 < a["share_pairs"] < a["pairs"]:
            bad.append(f"near axis {i}: share_pairs / pairs out of order")
    return bad


def v_dec(r):
    if not isinstance(r, dict):
        return ["decoding: not a record"]
    return [f"decoding {k}: not 4 finite values in [0, 1]" for k in ("AP", "cov") if not (isinstance(r.get(k), list) and len(r[k]) == 4 and all(num(x) for x in r[k]))]


def v_coll(r):
    if not isinstance(r, dict):
        return ["collision: not a record"]
    bad = [f"collision {k} not a finite value in [0, 1]" for k in ("U_over_N", "pair_collision", "unrelated_pair_collision") if not num(r.get(k))]
    return bad + ([] if cnt(r.get("unrelated_colliding_pairs")) else ["collision unrelated_colliding_pairs not a count"])


def v_usage(u, g):
    if not isinstance(u, dict):
        return ["usage: missing or not a record"]
    bad = []
    s = u.get("slots")
    if not isinstance(s, dict) or tuple(sorted(s.keys())) != SLOTS:
        bad.append(f"usage slots are not exactly local slots 1-4 (found {sorted(s.keys()) if isinstance(s, dict) else type(s).__name__})")
    else:
        bad += [f"usage slot {m}: used is not an integer in 0..{K}" for m in SLOTS if not (isinstance(s[m], dict) and cnt(s[m].get("used")) and s[m]["used"] <= K)]
    meta = u.get("u2_meta") if isinstance(u.get("u2_meta"), dict) else {}
    want = {"rows = 1000": u.get("rows") == ROWS, "K = 64": u.get("K") == K, "rigid_local on": u.get("rigid_local") is True, "not an init reading": u.get("init") is False,
            "sphere_local on": meta.get("sphere_local") is True,
            "final epoch checkpoint": u.get("ckpt") == f"epoch_ckpt/{B.EPOCH[g]}/model_state_dict.pth",
            "run of this cell": isinstance(u.get("run"), str) and B.tag(g, ARM, 42) in os.path.basename(u["run"])}
    return bad + [f"usage metadata: {k} does not hold" for k, v in want.items() if not v]


def validate():
    """List of problems; empty = every required input is present, finite, in range and correctly shaped."""
    P = []; R = {}

    def take(label, f, check):
        try:
            v = f()
        except Exception as e:                                       # a reader that cannot parse its file is a malformed input
            P.append(f"{label}: reader error {type(e).__name__}: {e}"); return None
        if v is None:
            P.append(f"{label}: missing"); return None
        bad = check(v); P.extend(f"{label}: {b}" for b in bad)
        return v if not bad else None

    for g in GROUPS:
        for arm, seeds in (("CURRENT", SEEDS), (ARM, (42,))):
            for s in seeds:
                lab = f"{arm} {g} s{s}"
                R[(g, arm, s)] = {"near": take(lab + " near", lambda: B.near(arm, g, s), v_near), "dec": take(lab + " decoding", lambda: B.dec(arm, g, s), v_dec),
                                  "coll": take(lab + " collision", lambda: B.coll(arm, g, s), v_coll),
                                  "mAP": take(lab + " mAP@R", lambda: B.mid(arm, g, s), lambda x: [] if num(x) else ["not a finite value in [0, 1]"])}
        R[(g, "usage")] = take(f"{ARM} {g} final usage", lambda: S3.usage(g, [ARM]).get(ARM), lambda u: v_usage(u, g))
    if not P:
        for g in GROUPS:
            u1, nl, _ = B.harm(R[(g, ARM, 42)], R[(g, "CURRENT", 42)])
            P += [f"{ARM} {g} harm ratio not finite" for x in u1 + [nl] if x is not None and not num(x, 0.0, float("inf"))]
    return P, R


def guarded(R, g):
    """The two repaired items, recomputed on validated input: the harm state and floor (e) with exactly four slots."""
    A, C = R[(g, ARM, 42)], R[(g, "CURRENT", 42)]
    u1, nl, _ = B.harm(A, C); items = u1 + [nl]
    hs = "FAIL" if any(x is not None and x > 1.10 for x in items) else "untestable" if any(x is None for x in items) else "ok"
    used = [R[(g, "usage")]["slots"][m]["used"] for m in SLOTS]
    return hs, bool(A["mAP"] >= C["mAP"] - .02 and len(used) == 4 and all(x >= 32 for x in used)), used


def main():
    out = S4.OUT4; S4.point(out)
    mp, jp = os.path.join(out, "SUMMARY_U2.md"), os.path.join(out, "summary_u2.json")
    cm, cj = os.path.join(out, "SUMMARY_U2_CHECKED.md"), os.path.join(out, "summary_u2_checked.json")
    if os.path.exists(cm) or os.path.exists(cj):
        print("refused: a checked report already exists; it is written once"); return 2
    P, R = validate()
    js = None
    if not P:
        if not (os.path.isfile(mp) and os.path.isfile(jp)):
            P.append("the chain summary (SUMMARY_U2.md + summary_u2.json) is missing: the chain did not complete its summary")
        else:
            try:
                js = json.load(open(jp))
                if js.get("version") != "v4" or js.get("run_arms") != [ARM] or set(js.get("groups", {})) != set(GROUPS):
                    P.append("the chain summary is not a v4 U2T summary of the three datasets")
                else:
                    for g in GROUPS:
                        v = js["groups"][g]["arms"][ARM]; hs, eok, used = guarded(R, g)
                        if v.get("d_harm_state") != hs or v.get("e_floor_ok") is not eok:
                            P.append(f"{g}: the chain summary disagrees with the guarded recomputation (harm {v.get('d_harm_state')} vs {hs}; floors {v.get('e_floor_ok')} vs {eok})")
                    st = js["verdict"][ARM]["state"]
                    if st not in ("PASS", "FAIL", "NOT ESTABLISHED") or (js.get("candidate") not in (None, ARM)) or (js.get("candidate") == ARM and st != "PASS"):
                        P.append("the chain summary has an impossible verdict / candidate combination")
            except Exception as e:
                P.append(f"the chain summary cannot be read: {type(e).__name__}: {e}")
    head = ["# Stage V7 U2 v4 — checked report (PREREGISTRATION_U2_V4.md + amendment 1: fail-closed input validation)", "", S4.GATE_NOTE, ""]
    if P:
        L = head + ["INCOMPLETE: a required input is missing, malformed or non-finite, or the chain summary is missing / inconsistent. No reading is interpreted; "
                    "there is no verdict and no candidate. This is not a scientific FAIL and not a zero gain. SUMMARY_U2.md (if present) must not be read as a result.", "",
                    f"Problems ({len(P)}):"] + [f"- {p}" for p in P[:60]] + ([f"- ... and {len(P) - 60} more"] if len(P) > 60 else [])
        json.dump({"version": "v4", "amendment": 1, "state": "INCOMPLETE", "candidate": None, "verdict": None, "problems": P}, open(cj, "w"), indent=1)
        open(cm, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 1
    st = js["verdict"][ARM]["state"]; rep = js["reported_floor_split"][ARM]
    L = head + ["VALIDATED: every required reading is present, finite, in range and correctly shaped (CURRENT seeds 42-44 and U2T seed 42 on three datasets; "
                "final usage with exactly local slots 1-4). The chain summary stands unchanged and may be read:",
                f"- SUMMARY_U2.md sha256 {sha(mp)}", f"- summary_u2.json sha256 {sha(jp)}", "",
                f"- U2T (U2ST): pre-registered screen {st}; candidate: {js.get('candidate')} ({js.get('candidate_reason')})",
                f"- reported only: screen without the final-usage floor: {rep['state_without_usage_floor']} (not the pre-registered verdict)",
                "- U2TP (U2STP): NOT RUN", "", "| dataset | harm state | floors (e) | final usage (slots 1-4) |", "|---|---|---|---|"]
    for g in GROUPS:
        hs, eok, used = guarded(R, g); L.append(f"| {g} | {hs} | {'ok' if eok else 'FAIL'} | {' / '.join(str(x) for x in used)} |")
    L += ["", "One seed, validation rows, a screen: not an adoption and not an official reading."]
    json.dump({"version": "v4", "amendment": 1, "state": "VALIDATED", "verdict": js["verdict"], "candidate": js.get("candidate"),
               "state_without_usage_floor_reported": rep["state_without_usage_floor"], "validated": {"SUMMARY_U2.md": sha(mp), "summary_u2.json": sha(jp)}}, open(cj, "w"), indent=1)
    open(cm, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    if sys.argv[1:]:
        sys.exit(2)
    if not os.path.isfile(STATUS):
        print(f"refused: {STATUS} does not exist yet (the chain is still running)"); sys.exit(2)
    sys.exit(main())
