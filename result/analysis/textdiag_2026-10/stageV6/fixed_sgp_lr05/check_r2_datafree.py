"""Amendment r2 minimal data-free checks (2026-11-05; decision_sgp_decoder_order_20261105 section 3): missing / altered parity fails, stale output refused, the four arms route to hash 0, guards unchanged. Fixture = copies of the STORED A0 outputs in a temp dir; no model, no scorer.
  check_r2_datafree.py <dir holding the pre-r2 summarize_lr05.py>"""
import copy, hashlib, inspect, json, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.argv, pre = ["x"], sys.argv[1]
import summarize_lr05 as T                                    # noqa: E402
fails = []


def chk(name, got, want):
    print(f"{'ok ' if got == want else 'BAD'} {name}: {got}")
    if got != want:
        fails.append(name)


tmp = tempfile.mkdtemp(prefix="r2chk_", dir=os.environ.get("R2CHK_TMP") or None); T.OUT = tmp; n = f"{T.G}_s{T.S}.json"
sd = json.load(open(os.path.join(T.RA, "postbio", "decoding_BIOG", "flickr25k", T.A0N))); sg = os.path.join(T.RA, "postbio", "BIOG", "cb2", T.A0N)


def setup(hs=0, dec=None, log=None, probe=True, gstrat=True):
    shutil.rmtree(tmp); os.makedirs(os.path.join(tmp, "diag", f"hs{hs}", "decoding"))
    p = os.path.join(tmp, "diag", f"hs{hs}", "decoding", n); json.dump(dec if dec is not None else sd, open(p, "w"))
    open(p[:-5] + ".log", "w").write(log if log is not None else f"[hash] PYTHONHASHSEED={hs}\nx\n[postbio] mode BIOG: deployment forwards 79, rows 5000\n")
    if probe:
        for h in (0, 1, 6):
            json.dump({"axes": {"a": {"membership_sha256": "m"}}}, open(os.path.join(tmp, "diag", f"vocab_probe_hs{h}.json"), "w"))
    if gstrat:
        os.makedirs(os.path.join(tmp, "A0", "near", "gstrat")); shutil.copy(sg, os.path.join(tmp, "A0", "near", "gstrat", n))
    return p


shutil.rmtree(tmp); os.makedirs(tmp)
chk("parity: output missing -> False", T.parity_diag(0), False)
setup(); chk("parity: equal fixture -> True", T.parity_diag(0), True); chk("  gate.json written", json.load(open(os.path.join(tmp, "diag", "gate.json")))["reproduced_by_hash"], 0)
d = copy.deepcopy(sd); d["codon"]["own_slot"][0] += 1e-3; setup(dec=d); chk("parity: codon altered -> False", T.parity_diag(0), False)
d = copy.deepcopy(sd); d["codeword"]["own_slot"][0] += 1e-3; setup(dec=d); chk("parity: codeword only altered -> False", T.parity_diag(0), False)
for k, v in (("caption_sha256", "x"), ("n_heldout", 499), ("min_support", 11), ("vocab_sizes", {}), ("result_dir", "/other/e009")):
    d = copy.deepcopy(sd); d[k] = v; setup(dec=d); chk(f"parity: {k} altered -> False", T.parity_diag(0), False)
setup(log="x\n[postbio] mode BIOG: deployment forwards 79\n"); chk("parity: stale log without hash line -> False", T.parity_diag(0), False)
setup(log="[hash] PYTHONHASHSEED=1\n[postbio] mode BIOG: deployment forwards 79\n"); chk("parity: wrong hash line -> False", T.parity_diag(0), False)
setup(log="[hash] PYTHONHASHSEED=0\nno biog\n"); chk("parity: BIOG never fired -> False", T.parity_diag(0), False)
setup(probe=False); chk("parity: label probe missing -> False", T.parity_diag(0), False)
setup(); json.dump({"axes": {"a": {"membership_sha256": "other"}}}, open(os.path.join(tmp, "diag", "vocab_probe_hs6.json"), "w")); chk("parity: membership differs -> False", T.parity_diag(0), False)
setup(gstrat=False); chk("parity: gstrat missing -> False", T.parity_diag(0), False)
shutil.rmtree(tmp); os.makedirs(tmp)
P = T.hs0_paths()
chk("routing: stored and unhashed A0 paths are not used", any(os.path.join("A0", "decoding") in p or "decoding_BIOG" in p for p in P.values()), False)
chk("routing: four arms", sorted(P), ["A0", "A1", "B0", "B1"])
vals = {"B0": [.1, .2, .3, .4], "A0": [.11, .21, .31, .41], "B1": [.12, .22, .32, .42], "A1": [.13, .23, .33, .43]}
tags = {"B0": T.B0T, "A0": T.A0T, "B1": T.TB, "A1": T.TA}


def arms(skip=None, badlog=None, own=None, ident=None):
    shutil.rmtree(tmp); os.makedirs(tmp)
    for k, p in T.hs0_paths().items():
        if k == skip:
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True); d = copy.deepcopy(sd); d["result_dir"] = f"/data/x_{tags[k]}+bs/epoch_ckpt/e009"; d["codon"]["own_slot"] = (own if own is not None and k == "A1" else vals[k])
        if ident == k:
            d["caption_sha256"] = "x"
        json.dump(d, open(p, "w")); open(p[:-5] + ".log", "w").write(("x\n" if badlog == k else "[hash] PYTHONHASHSEED=0\n") + "[postbio] mode BIOG: deployment forwards 79\n")
    return {k: {"dec": [9.0, 9.0, 9.0, 9.0]} for k in vals}


W = arms(); pr, prov = T.apply_hs0(W); chk("routing: no problems on a complete fixture", pr, [])
chk("routing: every arm's AP replaced by its own hash-0 value, B0 stored included", {k: W[k]["dec"] for k in vals}, vals); chk("routing: earlier value kept as provenance", prov["B0"]["unhashed_or_stored"], [9.0] * 4)
for name, kw in (("missing B0", {"skip": "B0"}), ("A1 log without hash 0", {"badlog": "A1"}), ("A1 non-finite", {"own": [float("nan"), .2, .3, .4]}), ("A1 three values", {"own": [.1, .2, .3]}), ("B1 identity differs", {"ident": "B1"})):
    pr, _ = T.apply_hs0(arms(**kw)); chk(f"routing: {name} -> problem", bool(pr), True)
g = lambda **kw: T.guard({"mAP": kw.get("m", 0.0), "UB": kw.get("u", 0.0), "S4": kw.get("s", 0.0), "own": kw.get("o", [0.0] * 4), "dec": kw.get("a", [0.0] * 4), "near": kw.get("n", [0.0] * 4)}, {"valid": 1.0, "L": 15})
chk("guard: at the lines -> pass", all(g(m=-.008, u=-.05, o=[-.05] * 4, a=[-.005] * 4, n=[-.05] * 4).values()), True)
for name, kw in (("mAP", {"m": -.0081}), ("U/N", {"u": -.0501}), ("S4", {"s": -1e-9}), ("own", {"o": [0, 0, -.0501, 0]}), ("AP", {"a": [0, 0, 0, -.0051]}), ("near", {"n": [0, -.0501, 0, 0]})):
    chk(f"guard: {name} past the line -> fail", all(g(**kw).values()), False)
sys.path.insert(0, pre); src_old = open(os.path.join(pre, "summarize_lr05.py")).read(); src_new = open(os.path.join(HERE, "summarize_lr05.py")).read()
ext = lambda s, a, b: s[s.index(a):s.index(b, s.index(a))]
chk("guard source unchanged vs pre-r2", ext(src_new, "def guard(d, a1):", "def main():"), ext(src_old, "def guard(d, a1):", "def main():"))
key = '    adv = {"A1 - B0 U/N >= +.010"'; chk("advance conditions unchanged vs pre-r2", ext(src_new, key, "\n"), ext(src_old, key, "\n"))
run = open(os.path.join(HERE, "run_lr05.sh")).read(); fn = run[run.index("dec_hs() {"):run.index("score() {")]
tb = os.path.join(tmp, "sh"); shutil.rmtree(tmp); os.makedirs(tb); o = os.path.join(tb, "o"); os.makedirs(o); open(os.path.join(o, "flickr25k_base_s42.json"), "w").write("{}\n"); open(os.path.join(o, "flickr25k_base_s42.log"), "w").write("no hash line\n")
sh = f'K={tb}; ENVR=; PY=/bin/false; REF=/none; CAPF=none\n{fn}\ndec_hs 0 /none {o}; echo rc=$?\n'
chk("dec_hs: stale output without hash line is refused", "rc=1" in subprocess.run(["bash", "-c", sh], capture_output=True, text=True).stdout, True)
open(os.path.join(o, "flickr25k_base_s42.log"), "w").write("[hash] PYTHONHASHSEED=0\n")
chk("dec_hs: same-hash output is reused", "rc=0" in subprocess.run(["bash", "-c", sh], capture_output=True, text=True).stdout, True)
chk("no PYTHONHASHSEED export in the runner", "export PYTHONHASHSEED" in run, False)
shutil.rmtree(tmp); print(f"checks failed: {len(fails)}", fails); sys.exit(1 if fails else 0)
