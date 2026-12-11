"""FIXED-SGP x proj_lr .0005 summary (Flickr seed 42; decision_fixed_fne_th025_completed_sgp_next_20261104 sections 4-5; PREREGISTRATION.md).
  summarize_lr05.py --parity-a0    fresh A0 scorers vs the stored A0 decoding / gstrat outputs, within 1e-6
  summarize_lr05.py --check-cells  completion and args checks of B1 / A1
  summarize_lr05.py                B0, A0, B1, A1; deltas; both guard sets; advance conditions. Single seed, no significance claim."""
import csv, glob, json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); V = os.path.dirname(HERE); TD = os.path.dirname(V); RA = os.path.join(TD, "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O; G, S = "flickr25k_base", 42; AXN = ("primary", "condition", "action", "scene"); AX = ("C_primary_object", "C_condition", "C_action", "C_scene_type")
OUT = os.path.join(HERE, "out"); SRC = {"B0": "stored", "A0": os.path.join(OUT, "A0"), "B1": os.path.join(OUT, "B1"), "A1": os.path.join(OUT, "A1")}
TA, TB = "td1_flickr_V6fK64apG0PSAe15LA02KNLR05_N9_s42", "td1_flickr_V6fK64apG0PSLR05_N9_s42"; RR = "/data/yschoi/gdna_fixedh_route/result"
A0N = "flickr25k_setting1_td1_flickr_V6fK64apG0PSAe15LA02KN_N9_s42__e009.json"; A0T = "td1_flickr_V6fK64apG0PSAe15LA02KN_N9_s42"
B0T = "td1_flickr_V6fK64apG0PS_N9_s42"
TAG = {"A0": A0T, "B1": TB, "A1": TA, "B0": B0T}
B0N = "flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s42__e009.json"
IDENT = ("caption_file", "caption_sha256", "n_train", "n_heldout", "axes", "vocab_sizes", "vocab_head", "alpha", "min_support", "dataset")


def read(where):
    SR.O = RCD_O if where == "stored" else where
    try:
        return SR.read(G, S, "CURRENT" if where == "stored" else "X")
    finally:
        SR.O = RCD_O


def cpairs(where):
    p = os.path.join(RA, "collision", f"{G}_s{S}.json") if where == "stored" else os.path.join(where, "collision", f"{G}_s{S}.json")
    co = json.load(open(p)); N = int(co["N"]); return co.get("result_dir"), round(float(co["BIOG"]["pair_collision"]) * N * (N - 1) / 2)


def parity_a0():
    bad, worst = [], 0.0
    fd = json.load(open(os.path.join(OUT, "A0", "decoding", f"{G}_s{S}.json"))); sd = json.load(open(os.path.join(RA, "postbio", "decoding_BIOG", "flickr25k", A0N)))
    fg = json.load(open(os.path.join(OUT, "A0", "near", "gstrat", f"{G}_s{S}.json"))); sg = json.load(open(os.path.join(RA, "postbio", "BIOG", "cb2", A0N)))
    if not (A0T in str(fd.get("result_dir")) and A0T in str(fg.get("result_dir"))):
        bad.append("result_dir")
    for k in ("caption_sha256", "n_train", "n_heldout"):
        if fd.get(k) != sd.get(k):
            bad.append(f"decoding {k}")
    for k in ("caption_sha256", "rows", "rows_validation"):
        if fg.get(k) != sg.get(k):
            bad.append(f"gstrat {k}: {fg.get(k)} vs {sg.get(k)}")
    pairs = [("decoding AP", fd["codon"]["own_slot"], sd["codon"]["own_slot"])]
    lf, ls = fg["codon"]["lexical"], sg["codon"]["lexical"]
    pairs += [("S4", [lf["S"]["value"]], [ls["S"]["value"]]), ("own lift", [lf["per_axis"][a]["lift_own"] for a in AX], [ls["per_axis"][a]["lift_own"] for a in AX])]
    for name, x, y in pairs:
        d = max(abs(float(a) - float(b)) for a, b in zip(x, y)); worst = max(worst, d)
        if not d <= 1e-6:
            bad.append(f"{name}: |diff| {d:.3e}")
    print(f"A0 parity (fresh vs stored decoding / gstrat): max |diff| {worst:.3e}; failures {bad}")
    return not bad


def log_ok(json_path, hs):
    """The decoder's own log starts with its hash line and shows that the BIOG path fired."""
    lp = json_path[:-5] + ".log"
    if not os.path.exists(lp):
        return False
    t = open(lp).read()
    return t.startswith(f"[hash] PYTHONHASHSEED={hs}\n") and re.search(r"mode BIOG: deployment forwards [1-9]", t) is not None


def all_finite(v):
    try:
        return all(math.isfinite(float(x)) for x in v)
    except (TypeError, ValueError):
        return False


def match_target(hs):
    """Amendment r3: this seed's label-only probe equals the fixed restoration target on all four axes, in full order AND membership."""
    try:
        t = json.load(open(os.path.join(OUT, "diag", "restore_target.json"))); pr = json.load(open(os.path.join(OUT, "diag", f"vocab_probe_hs{hs}.json")))["axes"]
    except (OSError, KeyError, ValueError):
        return False
    return set(pr) == set(t) and len(t) == 4 and all(pr[ax]["order_sha256"] == t[ax]["order_sha256"] and pr[ax]["membership_sha256"] == t[ax]["membership_sha256"] for ax in t)


def parity_diag(hs):
    """Amendment r2 / r3 gate: this hash's A0 decoder output reproduces the stored one (codon AND codeword own_slot, 4 axes, finite, 1e-6), same identity fields, equal label-only vocabulary membership including this seed, gstrat parity (finite). A seed outside 0, 1, 6 must also match the restoration target. Writes diag/gate.json on a pass."""
    p = os.path.join(OUT, "diag", f"hs{hs}", "decoding", f"{G}_s{S}.json"); bad = []
    if not os.path.exists(p):
        print(f"A0 diagnostic hash {hs}: output missing"); return False
    f = json.load(open(p)); s = json.load(open(os.path.join(RA, "postbio", "decoding_BIOG", "flickr25k", A0N)))
    if not log_ok(p, hs):
        bad.append("log: hash line / BIOG line")
    if A0T not in str(f.get("result_dir")) or not str(f.get("result_dir")).endswith("e009") or f.get("result_dir") != s.get("result_dir"):
        bad.append("result_dir")
    bad += [f"identity {k}" for k in IDENT if f.get(k) != s.get(k)]
    val = {}
    for lv in ("codon", "codeword"):
        x, y = f[lv]["own_slot"], s[lv]["own_slot"]
        if len(x) != 4 or len(y) != 4:
            bad.append(f"{lv} own_slot length"); continue
        if not (all_finite(x) and all_finite(y)):
            bad.append(f"{lv} own_slot not finite"); continue
        d = max(abs(float(a) - float(b)) for a, b in zip(x, y)); val[lv] = {"fresh": x, "stored": y, "max_diff": d}
        if not d <= 1e-6:
            bad.append(f"{lv} own_slot |diff| {d:.3e}")
    try:
        probes = {h: json.load(open(os.path.join(OUT, "diag", f"vocab_probe_hs{h}.json"))) for h in sorted({0, 1, 6, hs})}
        if hs not in (0, 1, 6) and not match_target(hs):
            bad.append(f"seed {hs}: probe does not match the restoration target")
        ms = {h: {ax: d["membership_sha256"] for ax, d in pr["axes"].items()} for h, pr in probes.items()}
        if len({json.dumps(m, sort_keys=True) for m in ms.values()}) != 1:
            bad.append("vocabulary membership differs across hashes")
    except (OSError, KeyError, ValueError) as e:
        bad.append(f"label probe: {e}")
    try:
        fg = json.load(open(os.path.join(OUT, "A0", "near", "gstrat", f"{G}_s{S}.json"))); sg = json.load(open(os.path.join(RA, "postbio", "BIOG", "cb2", A0N)))
        lf, ls = fg["codon"]["lexical"], sg["codon"]["lexical"]
        gv = [lf["S"]["value"], ls["S"]["value"]] + [lf["per_axis"][a]["lift_own"] for a in AX] + [ls["per_axis"][a]["lift_own"] for a in AX]
        gd = max([abs(float(lf["S"]["value"]) - float(ls["S"]["value"]))] + [abs(float(lf["per_axis"][a]["lift_own"]) - float(ls["per_axis"][a]["lift_own"])) for a in AX])
        val["gstrat_max_diff"] = gd
        if not all_finite(gv):
            bad.append("gstrat values not finite")
        elif not gd <= 1e-6:
            bad.append(f"gstrat |diff| {gd:.3e}")
    except (OSError, KeyError, ValueError) as e:
        bad.append(f"gstrat: {e}")
    print(f"A0 diagnostic hash {hs}: {val}; failures {bad}")
    if bad:
        return False
    json.dump({"reproduced_by_hash": hs, **val}, open(os.path.join(OUT, "diag", "gate.json"), "w"), indent=1)
    return True


def hs0_paths():
    n = f"{G}_s{S}.json"
    return {"B0": os.path.join(OUT, "hs0", "B0", "decoding", n), "A0": os.path.join(OUT, "diag", "hs0", "decoding", n), "B1": os.path.join(OUT, "B1", "decoding", n), "A1": os.path.join(OUT, "A1", "decoding", n)}


def apply_hs0(W):
    """Replace every arm's decoding AP by its PYTHONHASHSEED = 0 output, explicitly including the stored B0. Returns (problems, provenance)."""
    problems, prov, ref = [], {}, None
    for k, p in hs0_paths().items():
        if not os.path.exists(p):
            problems.append(f"{k}: missing {p}"); continue
        d = json.load(open(p))
        if not log_ok(p, 0):
            problems.append(f"{k}: log lacks the hash-0 / BIOG line")
        if TAG[k] not in str(d.get("result_dir")) or not str(d.get("result_dir")).endswith("e009"):
            problems.append(f"{k}: result_dir {d.get('result_dir')}")
        ids = json.dumps([d.get(x) for x in IDENT], sort_keys=True); ref = ref or ids
        if ids != ref:
            problems.append(f"{k}: caption / row / axis / vocabulary identity differs")
        own = (d.get("codon") or {}).get("own_slot")
        if not (SR.finite(own) and len(own) == 4):
            problems.append(f"{k}: own_slot not 4 finite values"); continue
        prov[k] = {"unhashed_or_stored": W[k]["dec"], "hash0": own}; W[k]["dec"] = own
    return problems, prov


def check_cells():
    ok = True; b0 = glob.glob(f"/home/yschoi/GroundedDNA/result/*_{B0T}+bs+64+e+60+proj_lr+0.001")
    ref = json.load(open(b0[0] + "/run_identity.json")) if len(b0) == 1 else {}
    cells = {}
    for l in open(os.path.join(OUT, "cells.txt")):
        r, t = l.strip().split("|", 1); cells[t] = r
    for t, sgp in ((TB, False), (TA, True)):
        m = glob.glob(f"{RR}/*_{t}+bs+64+e+60+proj_lr+0.0005"); good = len(m) == 1; d = m[0] if good else ""; a = {}
        if good:
            for line in open(d + "/args.txt"):
                mm = re.match(r"^([A-Za-z0-9_]+)-+(.*)$", line.strip())
                if mm:
                    a[mm.group(1)] = mm.group(2)
        want = {"proj_lr": "0.0005", "text_adapter_lr": "None", "random_seed": "42", "stop_after_epoch": "9", "lr_schedule_horizon": "60", "sinkhorn_schedule_horizon": "10", "hash_target_mode": "siglip_cos",
                "use_gumbel_softmax": "False", "num_semantic_parts": "5", "routing_space": "clip_dense" if sgp else "adapted", "sinkhorn_epsilon_init": "0.15" if sgp else "1.0",
                "sinkhorn_epsilon_final": "0.015" if sgp else "0.1", "sinkhorn_lambda_a": "0.02" if sgp else "1.0", "text_code_kl_path": "notext" if sgp else "text"}
        bad = {k: (a.get(k), v) for k, v in want.items() if a.get(k) != v}
        rows = list(csv.DictReader(open(d + "/log.csv"))) if good else []
        fin = all(math.isfinite(float(v)) for r in rows for k, v in r.items() if k.startswith("train_") and v not in ("", None))
        ck = good and os.path.getsize(d + "/epoch_ckpt/e009/model_state_dict.pth") > 0
        idn = json.load(open(d + "/run_identity.json")) if good else {}
        same = {k: idn.get(k) == ref.get(k) for k in ("eval_cache", "dataset", "seed", "val_split_ratio")} if ref else {"no B0 identity": False}
        g = good and not bad and fin and ck and cells.get(t) == "0" and len(rows) == 10 and all(same.values())
        print(f"{t}: dir {good}; args mismatches {bad}; finite {fin}; e009 {ck}; cell rc {cells.get(t)}; log rows {len(rows)}; identity {same} -> {g}"); ok = ok and g
    return ok


def delta(x, y):
    return {"mAP": y["mAP"] - x["mAP"], "UK": y["UK"] - x["UK"], "UR": y["UR"] - x["UR"], "UB": y["UB"] - x["UB"], "pair": y["pair"] - x["pair"], "S4": y["S4"] - x["S4"],
            "own": (np.array(y["own"]) / np.array(x["own"]) - 1).tolist(), "dec": (np.array(y["dec"]) - np.array(x["dec"])).tolist(), "near": (np.array(y["p1"]) / np.array(x["p1"]) - 1).tolist()}


def guard(d, a1):
    return {"mAP >= -.008": d["mAP"] >= -0.008, "U/N >= -.05": d["UB"] >= -0.05, "S4 >= 0": d["S4"] >= 0, "own rel >= -5% each axis": all(v >= -0.05 for v in d["own"]),
            "codon AP >= -.005 each axis": all(v >= -0.005 for v in d["dec"]), "near rel >= -5% each axis": all(v >= -0.05 for v in d["near"]), "A1 valid 1.0 / 15": a1.get("valid") == 1.0 and a1.get("L") == 15}


def main():
    if "--parity-a0" in sys.argv:
        sys.exit(0 if parity_a0() else 1)
    if "--check-cells" in sys.argv:
        sys.exit(0 if check_cells() else 1)
    if "--match-target" in sys.argv:
        sys.exit(0 if match_target(int(sys.argv[sys.argv.index("--match-target") + 1])) else 1)
    if "--parity-diag" in sys.argv:
        sys.exit(0 if parity_diag(int(sys.argv[sys.argv.index("--parity-diag") + 1])) else 1)
    W = {k: read(w) for k, w in SRC.items()}
    miss = [k for k, x in W.items() if x is None or not all(SR.finite(x.get(f)) for f in ("mAP", "UB", "UK", "UR", "pair", "S4", "own", "dec", "p1"))]
    if miss:
        print("INCOMPLETE:", miss); sys.exit(1)
    for k in ("A0", "B1", "A1"):
        rd, _ = cpairs(SRC[k])
        if TAG[k] not in str(rd) or not str(rd).endswith("e009"):
            print(f"INCOMPLETE: {k} collision result_dir {rd}"); sys.exit(1)
    for k in ("B0", "B1"):
        if not (all(v > 0 for v in W[k]["own"]) and all(v > 0 for v in W[k]["p1"])):
            print(f"INCOMPLETE: non-positive own / near denominators in {k}"); sys.exit(1)
    if not os.path.exists(os.path.join(OUT, "diag", "gate.json")):
        print("INCOMPLETE: no diagnostic gate pass"); sys.exit(1)
    gate = json.load(open(os.path.join(OUT, "diag", "gate.json")))
    pr0, prov = apply_hs0(W)
    if pr0:
        print("INCOMPLETE:", pr0); sys.exit(1)
    ids = {k: json.load(open(os.path.join(SRC[k], "decoding", f"{G}_s{S}.json"))) for k in ("A0", "B1", "A1")}
    if len({(v.get("caption_sha256"), v.get("n_train"), v.get("n_heldout")) for v in ids.values()}) != 1:
        print("INCOMPLETE: decoding row / caption identity differs"); sys.exit(1)
    cp = {k: cpairs(w)[1] for k, w in SRC.items()}
    comps = {"A1 - B1 (SGP effect at .0005)": ("B1", "A1"), "B1 - B0 (the h effect on BASE)": ("B0", "B1"), "A1 - B0 (vs original CURRENT)": ("B0", "A1"), "A0 - B0 (SGP effect at .001)": ("B0", "A0")}
    D = {n: delta(W[x], W[y]) for n, (x, y) in comps.items()}
    pc = lambda v: " / ".join(f"{x:+.1%}" for x in v); sg = lambda v: " / ".join(f"{x:+.4f}" for x in v)
    L = ["# FIXED-SGP x proj_lr .0005 (Flickr25K seed 42 pilot)", "", "SGP held fixed (routing_space clip_dense, epsilon .15 -> .015, lambda_a .02, text_code_kl_path notext); the only varied existing hyperparameter is proj_lr .001 -> .0005.",
         "Final global-first BIOG, validation queries -> full opt_train DB. Single seed, selection-informed, no significance claim. PREREGISTRATION.md. A0 fresh scorers = stored outputs (parity gate).",
         "Interaction limit: A0 was trained under amend19 and A1 under amend21; the source diff is default-off by code review, and no SGP training parity run exists.",
         "Decoding AP of ALL four arms below: PYTHONHASHSEED = 0 on the decoder only (amendment r2; fixed in advance). Other endpoints: B0 stored, A0 fresh without a hash, B1 / A1 fresh.",
         f"Diagnostic: hash {gate['reproduced_by_hash']} reproduced the stored A0 decoder output (codon max |diff| {gate['codon']['max_diff']:.1e}, codeword {gate['codeword']['max_diff']:.1e}). A fixed hash makes this comparison reproducible; AP itself stays tie-order dependent.", "",
         "## Absolute readings", "", "| arm | mAP | tuple / RAW / BIOG U/N | pair (colliding pairs) | S4 | own lift (" + " / ".join(AXN) + ") | codon AP | near P(share given d=1) | valid / length |", "|---|---|---|---|---|---|---|---|---|"]
    names = {"B0": "B0 CURRENT (.001)", "A0": "A0 SGP (.001)", "B1": "B1 BASE (.0005)", "A1": "A1 SGP (.0005)"}
    for k in ("B0", "A0", "B1", "A1"):
        x = W[k]
        L.append(f"| {names[k]} | {x['mAP']:.4f} | {x['UK']:.4f} / {x['UR']:.4f} / {x['UB']:.4f} | {x['pair']:.3e} ({cp[k]}) | {x['S4']:.4f} | " + " / ".join(f"{v:.3f}" for v in x["own"]) + " | "
                 + " / ".join(f"{v:.3f}" for v in x["dec"]) + " | " + " / ".join(f"{v:.3f}" for v in x["p1"]) + f" | {x.get('valid')} / {x.get('L')} |")
    L += ["", "## Decoder provenance (codon AP, 4 axes)", "", "| arm | earlier value (B0 stored; A0 fresh, no hash) | hash 0 (used) |", "|---|---|---|"]
    for k in ("B0", "A0"):
        L.append(f"| {k} | " + " / ".join(f"{v:.5f}" for v in prov[k]["unhashed_or_stored"]) + " | " + " / ".join(f"{v:.5f}" for v in prov[k]["hash0"]) + " |")
    L += ["", "## Deltas (mAP / U/N / pair / S4 / codon AP are raw differences; own and near are relative changes)", "", "| comparison | mAP | tuple / RAW / BIOG U/N | pair | S4 | own rel | codon AP | near rel |", "|---|---|---|---|---|---|---|---|"]
    for n, d in D.items():
        L.append(f"| {n} | {d['mAP']:+.4f} | {d['UK']:+.4f} / {d['UR']:+.4f} / {d['UB']:+.4f} | {d['pair']:+.2e} | {d['S4']:+.4f} | {pc(d['own'])} | {sg(d['dec'])} | {pc(d['near'])} |")
    a, b = D["A1 - B1 (SGP effect at .0005)"], D["A0 - B0 (SGP effect at .001)"]
    L += ["", "Interaction (A1 - B1) - (A0 - B0): " + f"mAP {a['mAP'] - b['mAP']:+.4f}; BIOG U/N {a['UB'] - b['UB']:+.4f}; pair {a['pair'] - b['pair']:+.2e}; S4 {a['S4'] - b['S4']:+.4f}; own rel (pp) "
          + " / ".join(f"{100 * (x - y):+.1f}" for x, y in zip(a["own"], b["own"])) + "; codon AP " + sg(np.array(a["dec"]) - np.array(b["dec"])) + "; near rel (pp) " + " / ".join(f"{100 * (x - y):+.1f}" for x, y in zip(a["near"], b["near"])), ""]
    g1, g0 = guard(a, W["A1"]), guard(D["A1 - B0 (vs original CURRENT)"], W["A1"])
    adv = {"A1 - B0 U/N >= +.010": D["A1 - B0 (vs original CURRENT)"]["UB"] >= 0.010, "pair(A1) < pair(B0)": W["A1"]["pair"] < W["B0"]["pair"], "U/N(A1) > U/N(B1)": W["A1"]["UB"] > W["B1"]["UB"], "pair(A1) < pair(B1)": W["A1"]["pair"] < W["B1"]["pair"]}
    passed = all(g1.values()) and all(g0.values()) and all(adv.values())
    L += ["## Verdict (pre-registered)", "", "- Guards A1 - B1: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in g1.items()) + f" -> {'PASS' if all(g1.values()) else 'FAIL'}",
          "- Guards A1 - B0 (original CURRENT): " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in g0.items()) + f" -> {'PASS' if all(g0.values()) else 'FAIL'}",
          "- Advance conditions: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in adv.items()),
          f"- Pilot: {'ADVANCE-ELIGIBLE (a single-seed signal for another bounded decision; not adoption)' if passed else 'FAIL -> the .0005 configuration is retired; no LR grid, extra seed or dataset, THH fallback or mixed arms'}.",
          "- Flickr seed 42 only; this does not address the COCO / NUS semantic losses of SGP."]
    open(os.path.join(HERE, "SUMMARY_FIXED_SGP_LR05.md"), "w").write("\n".join(L) + "\n")
    json.dump({"W": W, "D": D, "pairs": cp, "guard_A1_B1": g1, "guard_A1_B0": g0, "advance": adv, "pass": passed, "decoder_provenance": prov, "gate": gate}, open(os.path.join(HERE, "summary_lr05.json"), "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
