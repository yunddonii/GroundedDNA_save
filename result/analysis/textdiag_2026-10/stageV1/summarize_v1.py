"""T2-V1 summary (2026-11-05; decision_d1_completed_v1_conditional_20261105; copy of stageFNE/summarize_fne.py without the FNE statistics, plus the hash-0 decoder of summarize_lr05.py).
  summarize_v1.py --check-smoke   two smokes: path / args / finite / compact checks and the actual first-batch input check -> out/smoke_ok.json
  summarize_v1.py --check-cells   exact recipe / epoch / finite / cell-exit checks of the 3 full cells
  summarize_v1.py                 CURRENT vs V1 on final BIOG, per dataset. Exit 0 = complete, 1 = incomplete.
CURRENT = the existing seed-42 parent outputs (summarize_rcd.read), with decoding AP replaced by the PYTHONHASHSEED = 0 output. V1 decoding AP is hash 0 too.
Screen: mAP delta >= -.008; U/N delta >= -.05; S4 delta >= 0; own-lift rel >= -.05 every axis; decoding AP delta >= -.005 every axis; near P(share | d = 1) rel >= -.05 every axis; validity 1.0 / 15.
Advance additionally: U/N delta >= +.010 and pair down. One seed is a screen, not adoption. Any missing / non-finite input or identity failure -> INCOMPLETE, never a performance FAIL."""
import csv, glob, json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TDIR = os.path.dirname(HERE); RA = os.path.join(TDIR, "stageRA"); OUT = os.path.join(HERE, "out")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O; ARM = "V1C"; RR = "/data/yschoi/gdna_fixedh_route/v1/result"; RES = "/home/yschoi/GroundedDNA/result"; SUF = "+bs+64+e+60+proj_lr+0.001"
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base"); AXN = ("primary", "slot 2", "action", "scene")
TAG = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15V1C_N44_s42", "nus_base": "td1_nus_V6fK64apG0PSV1C_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PSV1C_N9_s42"}
PARENT = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15_N44_s42", "nus_base": "td1_nus_V6fK64apG0PS_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PS_N9_s42"}
EPOCHS = {"coco_T10W15": 44, "nus_base": 9, "flickr25k_base": 9}
TS, TC = "td1_flickr_V6fK64apG0PSV1CSMK1_s42", "td1_flickr_V6fK64apG0PSV1IDSMK1_s42"; SMOKE_BATCHES = 2 * 70
CUR_HS0 = {"coco_T10W15": os.path.join(OUT, "hs0", "CURRENT", "decoding", "coco_T10W15_s42.json"), "nus_base": os.path.join(OUT, "hs0", "CURRENT", "decoding", "nus_base_s42.json"),
           "flickr25k_base": os.path.join(TDIR, "stageV6", "fixed_sgp_lr05", "out", "hs0", "B0", "decoding", "flickr25k_base_s42.json")}
IDENT = ("caption_file", "caption_sha256", "n_train", "n_heldout", "axes", "vocab_sizes", "vocab_head", "alpha", "min_support", "dataset")
PATHS = {"date", "save_result_path", "save_log_path", "save_model_state_path", "tag"}
NEW_NF = {"anchor_ss_source": "image", "routing_space": "adapted", "lambda_ground_distill": "0.0", "routing_plan_detach_pool": "False", "routing_sparse_ot_gamma_per_eps": "None", "ema_writer": "caption",
          "cibhash_slot_negatives": "none", "plan_distill_select": "all", "plan_distill_keep": "1.0"}
ONLY_NEW = {"coco_T10W15": {"ema_writer": "caption"}, "nus_base": NEW_NF, "flickr25k_base": NEW_NF}   # flags added to the parser after the parent ran, at their defaults (replayed from the FNE and SGP args)


def read(g, which):
    SR.O = RCD_O if which == "CURRENT" else os.path.join(OUT, which)
    try:
        return SR.read(g, 42, which)
    finally:
        SR.O = RCD_O


def jl(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def coll(g, which):
    p = os.path.join(RA, "collision", f"{g}_s42.json") if which == "CURRENT" else os.path.join(OUT, which, "collision", f"{g}_s42.json")
    return jl(p)


def fin(v):
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def coll_ok(co):
    """finite, nonnegative counts with valid denominators (N > 1, unrelated_pairs > 0, integer unrelated colliding <= colliding)."""
    try:
        b = co["BIOG"]; N = int(co["N"]); tot = N * (N - 1) / 2
        if N <= 1 or not all(fin(b[k]) and float(b[k]) >= 0 for k in ("pair_collision", "unrelated_colliding_pairs", "unrelated_pairs")):
            return False
        cp = round(float(b["pair_collision"]) * tot); uc = float(b["unrelated_colliding_pairs"])
        return float(b["unrelated_pairs"]) > 0 and uc.is_integer() and uc <= float(b["unrelated_pairs"]) and uc <= cp
    except (KeyError, TypeError, ValueError):
        return False


def probs(co):
    b = co["BIOG"]; N = int(co["N"]); tot = N * (N - 1) / 2; cp = round(float(b["pair_collision"]) * tot); uc = float(b["unrelated_colliding_pairs"])
    return {"P(coll | no shared label)": uc / float(b["unrelated_pairs"]), "P(no shared label | coll)": (uc / cp) if cp > 0 else None,
            "P(coll AND no shared label)": uc / tot, "colliding_pairs": cp}


def pfmt(p):
    return " / ".join("undefined (0 colliding pairs)" if p[k] is None else f"{p[k]:.3e}"
                      for k in ("P(coll | no shared label)", "P(no shared label | coll)", "P(coll AND no shared label)")) + f" [{p['colliding_pairs']} colliding pairs]"


def cell_rc0(tag):
    p = os.path.join(OUT, "cells.txt")
    if not os.path.exists(p):
        return False
    rcs = [ln.strip().split("|", 1)[0] for ln in open(p) if ln.strip().split("|", 1)[1:] == [tag]]
    return len(rcs) == 1 and rcs[0] == "0"


def run_dir(tag):
    m = glob.glob(os.path.join(RR, f"*_{tag}{SUF}"))
    return m[0] if len(m) == 1 else None


def parent_dir(g):
    m = glob.glob(os.path.join(RES, f"*_{PARENT[g]}{SUF}"))
    return m[0] if len(m) == 1 else None


def args_of(d):
    a = {}
    for line in open(os.path.join(d, "args.txt")):
        mm = re.match(r"^([A-Za-z0-9_]+)-+(.*)$", line.strip())
        if mm:
            a[mm.group(1)] = mm.group(2)
    return a


def args_bad(a, p, allowed, only_new):
    """Every parent key equal except the allowed ones; keys the parent lacks are exactly the known parser additions at their defaults."""
    bad = {k: (p[k], a.get(k)) for k in p if k not in allowed and a.get(k) != p[k]}
    extra = {k: a[k] for k in a if k not in p}
    if extra != only_new:
        bad["parser additions"] = (only_new, extra)
    for k, v in {"hash_target_mode": "siglip_cos", "use_gumbel_softmax": "False", "num_semantic_parts": "5", "random_seed": "42", "proj_lr": "0.001"}.items():
        if a.get(k) != v:
            bad[k] = (v, a.get(k))
    return bad


def log_rows(d):
    return list(csv.DictReader(open(os.path.join(d, "log.csv"))))


def train_finite(rows):
    return bool(rows) and all(math.isfinite(float(v)) for r in rows for k, v in r.items() if k.startswith("train_") and v not in ("", None))


def identity_same(d, g):
    ref, idn = jl(os.path.join(parent_dir(g), "run_identity.json")), jl(os.path.join(d, "run_identity.json"))
    if not ref or not idn:
        return {"run_identity.json present": False}
    return {k: idn.get(k) == ref.get(k) for k in ("eval_cache", "feature_cache", "dataset", "seed", "val_split_ratio")}


def probe_judge(v, c, batches):
    """V1 and control first-batch inputs. Each run is the other's positive control. Log rows are deliberately not used. Returns {check: bool}."""
    chk = {}
    for name, p, first, other in (("V1", v, "clean", "aug0"), ("control", c, "aug0", "clean")):
        f = p.get("first_batch", {}).get("forwards", [])
        chk[f"{name}: exactly 2 forwards on the first train batch"] = len(f) == 2
        if len(f) != 2:
            continue
        both = lambda x, view: x["eq"][view]["tokens"] and x["eq"][view]["global"]
        none = lambda x, view: not x["eq"][view]["tokens"] and not x["eq"][view]["global"]
        chk[f"{name}: forward 1 tokens and global == {first}"] = both(f[0], first)
        chk[f"{name}: forward 1 != {other}"] = none(f[0], other)
        chk[f"{name}: forward 1 != aug1"] = none(f[0], "aug1")
        chk[f"{name}: forward 2 tokens and global == aug1"] = both(f[1], "aug1")
        chk[f"{name}: forward 2 != clean and != aug0"] = none(f[1], "clean") and none(f[1], "aug0")
        rows = p["first_batch"].get("rows_clean_ne_aug0", {})
        chk[f"{name}: clean differs from aug0 in >= 1 row, tokens and global"] = rows.get("tokens", 0) >= 1 and rows.get("global", 0) >= 1
        chk[f"{name}: every train batch has exactly 2 forwards"] = p.get("forwards_per_batch_set") == [2]
        chk[f"{name}: train batches {batches}, train forwards {2 * batches}"] = p.get("train_batches") == batches and p.get("train_forwards") == 2 * batches
        chk[f"{name}: probe left the RNG states unchanged"] = p.get("rng_unchanged_by_probe") is True
        rv = p.get("revive_step_before_f1_f2_and_next_batch", [])
        chk[f"{name}: EMA forward counter +1 per forward on the first batch"] = len(rv) == 3 and None not in rv and rv[1] - rv[0] == 1 and rv[2] - rv[1] == 1
    fv, fc = v.get("first_batch", {}).get("fingerprints"), c.get("first_batch", {}).get("fingerprints")
    chk["same first-batch input fingerprints in V1 and control (no row IDs: fingerprint consistency only)"] = bool(fv) and fv == fc
    chk["same eval forward count"] = v.get("eval_forwards") == c.get("eval_forwards")
    return chk


def check_smoke():
    """Existing path / args / finite / compact checks on both runs, then the input check."""
    g = "flickr25k_base"; p = args_of(parent_dir(g)); ok = True; res = {}
    probes = {}
    for t, name in ((TS, "V1"), (TC, "control")):
        d = run_dir(t); other = glob.glob(f"/home/yschoi/gdna_textdiag/result/*_{t}+*") + glob.glob(f"{RES}/*_{t}+*")
        chk = {"one run dir on the /data route": bool(d) and d.startswith(RR + "/"), "no run dir on /home": not other, "cell rc 0": cell_rc0(t)}
        if d:
            a = args_of(d); bad = args_bad(a, p, PATHS | {"stop_after_epoch", "eval_every"}, ONLY_NEW[g]); rows = log_rows(d); last = rows[-1] if rows else {}
            sz = os.path.getsize(os.path.join(d, "model_state_dict.pth")) / 1048576
            chk.update({"args equal the parent except tag, paths, stop_after_epoch 1, eval_every 1": not bad and a.get("stop_after_epoch") == "1" and a.get("eval_every") == "1", "2 log rows (epochs 0, 1)": len(rows) == 2,
                        "train finite": train_finite(rows), "eval_mAP and eval_mAP_at_R finite on both rows": bool(rows) and all(fin(r.get("eval_mAP")) and fin(r.get("eval_mAP_at_R")) for r in rows), "compact final (< 100 MiB)": sz < 100})
            if bad:
                print(f"{name} args mismatches: {bad}")
        pp = os.path.join(OUT, "smoke_probe", t + ".json"); probes[name] = jl(pp) or {}
        chk["probe output present, expectation matches"] = probes[name].get("expect") == ("clean" if name == "V1" else "aug0")
        print(f"{name} ({t}): " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in chk.items())); ok = ok and all(chk.values()); res[name] = chk
    pj = probe_judge(probes["V1"], probes["control"], SMOKE_BATCHES)
    print("input check: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in pj.items())); ok = ok and all(pj.values())
    same_all = probes["V1"].get("train_batch_fp") == probes["control"].get("train_batch_fp")
    print(f"information, not a gate: all {len(probes['V1'].get('train_batch_fp', []))} train-batch fingerprints identical in V1 and control: {same_all}; rows clean != aug0 {probes['V1'].get('first_batch', {}).get('rows_clean_ne_aug0')}")
    info = {"all_train_batch_fingerprints_identical": same_all}
    rd = run_dir(TC); pd = parent_dir(g)
    if rd and pd:     # row 0 only: eval_every 1 adds eval loaders after epoch 0, so later shuffles differ from the parent by design
        a, b = log_rows(rd)[0], log_rows(pd)[0]; ks = [k for k in a if k.startswith("train_") and k in b]; same = [k for k in ks if a[k] == b[k]]
        info["control_vs_CURRENT_epoch0_train_columns_identical"] = f"{len(same)} of {len(ks)}"
        print(f"information, not a gate: control vs CURRENT epoch-0 train columns identical: {len(same)} of {len(ks)}")
    json.dump({"pass": ok, "runs": res, "input_check": pj, "information": info}, open(os.path.join(OUT, "smoke_check.json"), "w"), indent=1)
    if ok:
        json.dump({"pass": True, "input_check": pj}, open(os.path.join(OUT, "smoke_ok.json"), "w"), indent=1)
    return ok


def check_cells():
    ok = True
    for g in GROUPS:
        t = TAG[g]; d = run_dir(t); E = EPOCHS[g]; chk = {"one run dir on the /data route": bool(d), "cell rc 0": cell_rc0(t)}
        if d:
            bad = args_bad(args_of(d), args_of(parent_dir(g)), PATHS, ONLY_NEW[g]); rows = log_rows(d); last = rows[-1] if rows else {}; ck = os.path.join(d, "epoch_ckpt", f"e{E:03d}", "model_state_dict.pth")
            chk.update({"args equal the parent except tag and paths": not bad, f"{E + 1} log rows": len(rows) == E + 1, "train finite": train_finite(rows), "final eval finite": fin(last.get("eval_mAP")) and fin(last.get("eval_mAP_at_R")),
                        f"e{E:03d} checkpoint": os.path.exists(ck) and os.path.getsize(ck) > 0, "identity": all(identity_same(d, g).values())})
            if bad:
                print(f"{t} args mismatches: {bad}")
        print(f"{t}: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in chk.items())); ok = ok and all(chk.values())
    return ok


def log_ok(json_path):
    """The decoder's own log starts with the hash-0 line and shows that the BIOG path fired."""
    lp = json_path[:-5] + ".log"
    if not os.path.exists(lp):
        return False
    t = open(lp).read()
    return t.startswith("[hash] PYTHONHASHSEED=0\n") and re.search(r"mode BIOG: deployment forwards [1-9]", t) is not None


def apply_hs0(g, c, d):
    """CURRENT's decoding AP becomes its hash-0 output; both decoder outputs must be hash 0, BIOG, finite, on the same identity fields, from the right run. Returns (problems, provenance)."""
    miss = []; pc, pv = CUR_HS0[g], os.path.join(OUT, ARM, "decoding", f"{g}_s42.json"); jc, jv = jl(pc), jl(pv)
    E = f"e{EPOCHS[g]:03d}"
    for name, p, j, t in (("CURRENT", pc, jc, PARENT[g]), (ARM, pv, jv, TAG[g])):
        if j is None:
            miss.append(f"{name} hash-0 decoder output missing"); continue
        if not log_ok(p):
            miss.append(f"{name} decoder log lacks the hash-0 / BIOG line")
        if t not in str(j.get("result_dir")) or not str(j.get("result_dir")).endswith(E):
            miss.append(f"{name} decoder result_dir {j.get('result_dir')}")
        own = (j.get("codon") or {}).get("own_slot")
        if not (SR.finite(own) and len(own) == 4):
            miss.append(f"{name} decoder own_slot not 4 finite values")
    if jc is not None and jv is not None and json.dumps([jc.get(x) for x in IDENT], sort_keys=True) != json.dumps([jv.get(x) for x in IDENT], sort_keys=True):
        miss.append("decoder caption / row / axis / vocabulary identity differs")
    if miss:
        return miss, None
    prov = {"CURRENT stored": c["dec"], "CURRENT hash0": jc["codon"]["own_slot"]}; c["dec"] = jc["codon"]["own_slot"]; d["dec"] = jv["codon"]["own_slot"]
    return [], prov


def cell(g):
    c, d = read(g, "CURRENT"), read(g, ARM); cc, dc = coll(g, "CURRENT"), coll(g, ARM)
    out = {"c": c, "d": d, "run_dir": run_dir(TAG[g]), "missing": []}
    for w, x in (("CURRENT", c), (ARM, d)):
        if x is None:
            out["missing"].append(f"{w} scorer outputs"); continue
        req = ("mAP", "UB", "UK", "UR", "pair", "S4") + (("valid", "L") if w == ARM else ())   # CURRENT validity is not in its collision file
        out["missing"] += [f"{w} {k}" for k in req if not SR.finite(x.get(k))]
        out["missing"] += [f"{w} {k} (4 finite)" for k in ("own", "dec", "p1") if not (SR.finite(x.get(k)) and len(x[k]) == 4)]
    if c is not None and SR.finite(c.get("own")) and not all(v > 0 for v in c["own"]):
        out["missing"].append("CURRENT own <= 0")
    if c is not None and SR.finite(c.get("p1")) and not all(v > 0 for v in c["p1"]):
        out["missing"].append("CURRENT P(share|d=1) <= 0")
    if cc is None or dc is None or not coll_ok(cc) or not coll_ok(dc):
        out["missing"].append("collision decomposition: finite nonnegative counts / valid denominators")
    E = f"e{EPOCHS[g]:03d}"
    for k, p in (("mideval", ["mideval"]), ("collision", ["collision"]), ("gstrat", ["near", "gstrat"])):
        j = jl(os.path.join(OUT, ARM, *p, f"{g}_s42.json"))
        if j is None or TAG[g] not in str(j.get("result_dir")) or not str(j.get("result_dir")).endswith(E):
            out["missing"].append(f"{ARM} {k} result_dir is not {TAG[g]} / {E}")
    if not cell_rc0(TAG[g]):
        out["missing"].append("cell exit rc 0 in out/cells.txt")
    if out["missing"]:
        return out
    pr, prov = apply_hs0(g, c, d)
    if pr:
        out["missing"] += pr; return out
    own_rel = (np.array(d["own"]) / np.array(c["own"]) - 1).tolist(); dec_d = (np.array(d["dec"]) - np.array(c["dec"])).tolist()
    p1_rel = (np.array(d["p1"]) / np.array(c["p1"]) - 1).tolist()
    crit = {"mAP delta >= -.008": d["mAP"] - c["mAP"] >= -0.008, "U/N delta >= -.05": d["UB"] - c["UB"] >= -0.05, "S4 delta >= 0": d["S4"] - c["S4"] >= 0,
            "own-lift rel >= -.05 every axis": all(x >= -0.05 for x in own_rel), "decoding AP delta >= -.005 every axis": all(x >= -0.005 for x in dec_d),
            "near rel >= -.05 every axis": all(x >= -0.05 for x in p1_rel), "validity 1.0 / 15": d["valid"] == 1.0 and d["L"] == 15}
    adv = {"U/N delta >= +.010": d["UB"] - c["UB"] >= 0.010, "pair down": d["pair"] < c["pair"]}
    out.update(own_rel=own_rel, dec_d=dec_d, p1_rel=p1_rel, criteria=crit, gate=all(crit.values()), advance=adv, advance_eligible=all(crit.values()) and all(adv.values()), hash0=prov,
               prob_c=probs(cc), prob_d=probs(dc), coll_c=cc["BIOG"], coll_d=dc["BIOG"])
    return out


def main():
    if "--check-smoke" in sys.argv:
        sys.exit(0 if check_smoke() else 1)
    if "--check-cells" in sys.argv:
        sys.exit(0 if check_cells() else 1)
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); f4 = lambda v: " / ".join(f"{x:+.4f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v)
    L = ["# T2-V1 — first forward clean instead of aug0, vs CURRENT (seed 42 screen)", "",
         "CURRENT + one input change: (aug0, aug1) -> (clean, aug1). The first forward's packed tokens and global come from the clean cache. Reader, codebook, loss forms and weights, sampler,",
         "batch, EMA forward count, horizon and eval path unchanged. Changed with it: the first-forward router and plan, the text losses that read it, half of the EMA writes, and the agreement with deployment input.",
         "So no single cause can be named from this result. Aug1's caption routing and the positive pair remain. Readings: validation queries -> full opt_train DB, final BIOG, existing scorers,",
         "paired with the existing CURRENT seed-42 outputs. Decoding AP of both arms: PYTHONHASHSEED = 0 on the decoder only. A fixed hash gives reproducibility; AP stays tie-order dependent.", ""]
    out, verd, complete = {}, [], True
    for g in GROUPS:
        L += [f"## {g}", ""]; r = cell(g); out[g] = r
        if r["missing"]:
            L += [f"INCOMPLETE (not a performance result) — {'; '.join(r['missing'])}", ""]; complete = False; verd.append(None); continue
        c, d, cc, dc = r["c"], r["d"], r["coll_c"], r["coll_d"]
        L += ["| reading | CURRENT -> V1 |", "|---|---|",
              f"| val mAP@R (full DB, BIOG) | {c['mAP']:.4f} -> {d['mAP']:.4f} (Δ {d['mAP'] - c['mAP']:+.4f}) |",
              f"| U/N tuple / RAW / BIOG | {c['UK']:.4f} / {c['UR']:.4f} / {c['UB']:.4f} -> {d['UK']:.4f} / {d['UR']:.4f} / {d['UB']:.4f} (BIOG Δ {d['UB'] - c['UB']:+.4f}) |",
              f"| pair collision (BIOG) | {c['pair']:.3e} -> {d['pair']:.3e} (Δ {d['pair'] - c['pair']:+.2e}) |",
              f"| singleton fraction / largest bucket | {cc['singleton_fraction']:.3f} / {cc['largest_bucket']} -> {dc['singleton_fraction']:.3f} / {dc['largest_bucket']} |",
              "| unrelated: P(coll given no shared label) / P(no shared label given coll) / P(coll and no shared label) | " + pfmt(r["prob_c"]) + " -> " + pfmt(r["prob_d"]) + " |",
              f"| S4 | {c['S4']:.4f} -> {d['S4']:.4f} (Δ {d['S4'] - c['S4']:+.4f}) |",
              f"| own lift per axis ({' / '.join(AXN)}) | {f3(c['own'])} -> {f3(d['own'])} (rel {pc(r['own_rel'])}) |",
              f"| codon-only decoding AP per axis, hash 0 | {f3(c['dec'])} -> {f3(d['dec'])} (Δ {f4(r['dec_d'])}) |",
              f"| CURRENT decoding AP, stored vs hash 0 (provenance) | {f3(r['hash0']['CURRENT stored'])} vs {f3(r['hash0']['CURRENT hash0'])} |",
              f"| near P(share given d = 1) per axis | {f3(c['p1'])} -> {f3(d['p1'])} (rel {pc(r['p1_rel'])}) |",
              f"| validity / length | {d['valid']} / {d['L']} |", "",
              "screen: " + "; ".join(f"{k} {'✓' if v_ else '✗'}" for k, v_ in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}",
              "advance conditions: " + "; ".join(f"{k} {'✓' if v_ else '✗'}" for k, v_ in r["advance"].items()) + f" -> {'advance-eligible (a single-seed signal for another bounded decision; not adoption)' if r['advance_eligible'] else 'not advance-eligible'}", ""]
        verd.append(r["gate"])
    L.append("Seed-42 screen: " + ("INCOMPLETE" if not complete or any(v is None for v in verd) else (f"{sum(map(bool, verd))} / 3 datasets pass the screen; advance-eligible on {sum(bool(out[g].get('advance_eligible')) for g in GROUPS)} / 3"))
             + ". One seed, no significance claim; any pass stays provisional.")
    L += ["", "Reading limits: a miss means this input setting missed the guards. It does not reject the augmentation hypothesis; aug1 positives and the EMA path may still matter. A pass does not isolate a cause.",
          "Nothing starts automatically from this result: no extra seed, V2 / V3, FNE, combination or grid."]
    open(os.path.join(HERE, "SUMMARY_V1.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_v1.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
