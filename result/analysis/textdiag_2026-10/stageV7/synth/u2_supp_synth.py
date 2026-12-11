"""Synthetic validation of the U2 semantic supplement (2026-11-13; PREREGISTRATION_U2_SUPP.md). No model, data or real output is read.
  T1 r2_decoder on a hand-computed example (unknown rows leave both sides, support >= 5, confidence >= theta inclusive, first-index ties)
  T2 known_and_share equals a literal replica of a3_v2.main's df filter + share loop (noun need 1, colour need 2) on random sets
  T3 dec_supp's call index j*8 + j*2 picks (codon level, slot j, axis j, unshuffled) in codon_word_decoding's loop order
  T4 summarize_u2_supp.main on in-memory readings: PASS / FAIL / NOT ESTABLISHED (rare precision, rare harm) and the relative-harm selection
  T5 positive control: a mutated r2_decoder (support gate removed) and a mutated combine (untestable -> PASS) are caught
Exit 0 only if every check holds."""
import importlib.machinery, importlib.util, os, random, sys

import numpy as np
import torch

V7 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, V7)
import u2_supp_lib as L   # noqa: E402
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond); print(f"[{'PASS' if cond else 'FAIL'}] {name}")


# ---------------------------------------------------------------- T1
def t1(dec=L.r2_decoder):
    W = lambda *ws: [1 if w in ws else 0 for w in range(3)]
    utr = [0, 0, 0, 0] + [1] * 5 + [2] * 6
    ytr = [W(0), W(0, 1), W(1), W()] + [W(2)] * 5 + [W(1)] * 3 + [W(2)] * 3          # codon 2: w1 / w2 tie -> first index w1
    ute = [0, 1, 1, 2, 2, 1]
    yte = [W(0), W(2), W(0), W(1), W(), W()]
    r = dec(utr, ytr, ute, yte, 3)
    b5, b7, b3 = r["by_theta"]["0.5"], r["by_theta"]["0.7"], r["by_theta"]["0.3"]
    return (r["n_known_heldout"] == 4 and r["n_known_train"] == 14
            and b5["covered"] == 3 and abs(b5["coverage"] - .75) < 1e-12 and abs(b5["precision"] - 2 / 3) < 1e-12
            and b7["covered"] == 2 and abs(b7["coverage"] - .5) < 1e-12 and abs(b7["precision"] - .5) < 1e-12
            and b3["covered"] == 3)


check("T1 r2_decoder hand example (coverage .75 / precision 2/3 at .5; .5 / .5 at .7; codon 0 under support 5)", t1())


# ---------------------------------------------------------------- T2
def a3_replica(sets, max_df, need):
    N = len(sets); cnt = {}
    for s in sets:
        for w in s:
            cnt[w] = cnt.get(w, 0) + 1
    okw = set(w for w, c in cnt.items() if c / N <= max_df)
    El = [s & okw for s in sets]
    S = torch.zeros(N, N, dtype=torch.bool)
    for i in range(N):
        if len(El[i]) < need:
            continue
        for j in range(i + 1, N):
            if len(El[i] & El[j]) >= need:
                S[i, j] = True
    return S, torch.tensor([len(e) >= need for e in El])


rng = random.Random(7); good = True
for trial in range(20):
    N = rng.randint(5, 60); V = rng.randint(3, 30); need = 1 if trial % 2 == 0 else 2
    sets = [set(rng.sample(range(V), rng.randint(0, min(4, V)))) for _ in range(N)]
    S, kn = a3_replica(sets, .2, need); _, kn2, S2 = L.known_and_share(sets, .2, need)
    good &= torch.equal(S, S2) and torch.equal(kn, kn2) and not (S2 & ~(kn2[:, None] & kn2[None, :])).any()
check("T2 known_and_share == a3_v2 replica on 20 random cases (need 1 and 2), share only inside known pairs", good)

# ---------------------------------------------------------------- T3
order = [(lvl, j, m, sh) for lvl in ("codon", "codeword") for j in range(4) for m in range(4) for sh in (0, 1)]
check("T3 dec_supp index j*8+j*2 = (codon, axis j, slot j, unshuffled)", len(order) == 64 and all(order[j * 8 + j * 2] == ("codon", j, j, 0) for j in range(4)))

# ---------------------------------------------------------------- T4
os.environ["U2_VERSION"] = "v2"
sp = importlib.util.spec_from_loader("S", importlib.machinery.SourceFileLoader("S", os.path.join(V7, "summarize_u2_supp.py")))
S = importlib.util.module_from_spec(sp); sp.loader.exec_module(S)


def install(cur_u1_count=10 ** 4, cur_cov=200, tp_u1=None, tp_e1=.30, cur_nl_count=10 ** 3):
    def near(arm, g, s):
        e1 = .20 if arm == "CURRENT" else (tp_e1 if arm == "U2TP" else .30)
        return {i: {"E1": e1 + .001 * (s - 42), "N1": .6, "U1": .02, "U1_count": 10 ** 4} for i in range(4)}

    def s1(arm, g, s):
        u = .02 if arm != "U2TP" or tp_u1 is None else tp_u1
        return {i: {"U1k": u, "U1k_count": cur_u1_count if arm == "CURRENT" else 10 ** 4, "known_nonshare_pairs": 10 ** 5, "all_pairs": {}} for i in range(4)}

    def s2(arm, g, s):
        n = cur_cov if arm == "CURRENT" else 200
        return [{"covered": n, "coverage": .5, "precision": .6, "hits": int(.6 * n), "n_known": 400} for _ in range(4)]

    S.U.near = near; S.s1 = s1; S.s2 = s2
    S.U.coll = lambda arm, g, s: {"unrelated_pair_collision": 1e-4, "unrelated_colliding_pairs": cur_nl_count if arm == "CURRENT" else 10 ** 3}
    S.U.mid = lambda arm, g, s: .7
    S.U.usage = lambda g: {a: {"slots": {str(m): {"used": 40} for m in range(1, 5)}} for a in S.ARMS}
    S.controls = lambda R: {"synthetic (in memory)": True}


LAST = {}


def run(**kw):
    install(**kw)
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc, out = S.main(write=False)
    LAST["out"], LAST["md"] = out, buf.getvalue()
    return rc, {a: out["verdict"][a]["state"] for a in S.ARMS}, out["candidate"]


r = run(); check(f"T4a large counts, both pass -> PASS / PASS, U2TP {r}", r == (0, {"U2T": "PASS", "U2TP": "PASS"}, "U2TP"))
check("T4i label: r2-aligned supplement with deviations, original_r2_verified False, md says not a verified original-r2 PASS",
      LAST["out"]["original_r2_verified"] is False and LAST["out"]["label"] == "r2-aligned semantic supplement with declared deviations" and len(LAST["out"]["deviations"]) == 4
      and "original_r2_verified = false" in LAST["md"] and "not a verified original-r2 contribution" in LAST["md"] and "verified original-r2 contribution PASS" in LAST["md"])
r = run(cur_cov=30); check(f"T4b CURRENT covers 30 < 50 -> precision untestable -> NOT ESTABLISHED both, no candidate {r}", r == (0, {"U2T": "NOT ESTABLISHED", "U2TP": "NOT ESTABLISHED"}, None))
r = run(cur_u1_count=10); check(f"T4c CURRENT known U1 count 10 -> NOT ESTABLISHED both {r}", r == (0, {"U2T": "NOT ESTABLISHED", "U2TP": "NOT ESTABLISHED"}, None))
r = run(cur_nl_count=10); check(f"T4d CURRENT no-label count 10 -> NOT ESTABLISHED both {r}", r == (0, {"U2T": "NOT ESTABLISHED", "U2TP": "NOT ESTABLISHED"}, None))
r = run(tp_u1=.03); check(f"T4e U2TP known U1 1.5x CURRENT -> U2TP FAIL, U2T PASS -> U2T {r}", r == (0, {"U2T": "PASS", "U2TP": "FAIL"}, "U2T"))
r = run(tp_u1=.0215); check(f"T4f U2TP within 1.10 of CURRENT but 1.075x U2T -> both PASS -> U2TP {r}", r == (0, {"U2T": "PASS", "U2TP": "PASS"}, "U2TP"))
r = run(tp_e1=.20); check(f"T4g U2TP no E1 gain -> FAIL (a) {r}", r == (0, {"U2T": "PASS", "U2TP": "FAIL"}, "U2T"))
r = run(cur_cov=30, tp_e1=.20); check(f"T4h a real failure wins over untestable -> U2TP FAIL, U2T NOT ESTABLISHED {r}", r == (0, {"U2T": "NOT ESTABLISHED", "U2TP": "FAIL"}, None))

# ---------------------------------------------------------------- T5 positive controls (mutants must be caught)
def dec_mut(utr, ytr, ute, yte, n_units):
    return L.r2_decoder(utr, ytr, ute, yte, n_units, min_support=0)


check("T5a mutant decoder without the support gate is caught by T1", not t1(dec_mut))
orig = S.combine
S.combine = lambda states: "FAIL" if "FAIL" in list(states) else "PASS"
r = run(cur_cov=30); S.combine = orig
check(f"T5b mutant combine (untestable -> PASS) is caught by T4b {r}", r != (0, {"U2T": "NOT ESTABLISHED", "U2TP": "NOT ESTABLISHED"}, None))
print("SUPP SYNTH", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
