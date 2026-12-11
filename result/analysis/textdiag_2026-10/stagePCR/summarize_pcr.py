"""PCR summary (2026-11-05; decision_pct_completed_repeat_20261105). Fixed before any new result.
  summarize_pcr.py --check-cells   exact recipe / seed / epoch / finite / cell-exit checks of the 6 new cells, text path statistics, gamma records
  summarize_pcr.py                 all 9 candidate / parent rows, per-seed screen and advance, paired 3-seed means with sample SD (ddof 1), seeds 43 and 44 shown separately. Exit 0 = complete, 1 = incomplete.
Every candidate is paired with the CURRENT of its own (dataset, training seed); refs.json names each parent file. Seed 42 evidence is the pinned stagePCT output, not rerun; its verdict stays FAIL whatever the mean is.
mAP, U/N, S4, AP: mean of paired seed deltas. Own lift and near at d = 1: mean of per-seed (PCT / CURRENT - 1) per axis, never a ratio of means or pooled counts. DNA strings and dictionaries are never pooled across seeds. Undefined ratios, missing or mismatched seeds are INCOMPLETE, never substituted, zero-filled or omitted.
Thresholds unchanged on those means: mAP >= -.008; U/N >= -.05; S4 >= 0; every axis own and near rel >= -.05; every axis codon AP >= -.005; every candidate artifact validity 1 and length 15. Advance additionally: mean U/N delta >= +.010 and mean paired total-pair delta < 0.
A 3-seed mean pass is not all-seed success, not adoption, and not independent official-test evidence. Three selected seeds support descriptive stability only. This is a selection-informed replication after a failed screen."""
import glob, hashlib, importlib.util, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PT = os.path.join(TD, "stagePCT"); PM = os.path.join(TD, "stagePCM")
s_ = importlib.util.spec_from_file_location("summarize_pcm", os.path.join(PM, "summarize_pcm.py")); P = importlib.util.module_from_spec(s_); s_.loader.exec_module(P)
S = P.S; SR = S.SR; OUT = os.path.join(HERE, "out"); RR = "/data/yschoi/gdna_fixedh_route/pcr/result"; GROUPS = S.GROUPS; AXN = S.AXN; SEEDS = (42, 43, 44); F = "P(coll | no shared label)"
TPL = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15PCT0_N44_s{}", "nus_base": "td1_nus_V6fK64apG0PSPCT0_N9_s{}", "flickr25k_base": "td1_flickr_V6fK64apG0PSPCT0_N9_s{}"}
REFS = None
IDF = {"near": (("near",), ("rows", "projection")), "gstrat": (("near", "gstrat"), ("dataset", "axis_center", "text_supervision_disabled", "use_gumbel_softmax", "rows", "rows_validation", "rows_extra", "caption_file", "caption_sha256", "reference_text_cache", "pair_rule")), "mideval": (("mideval",), ("dataset", "split", "n_val", "n_db", "eval_mAP_R_cutoff", "epoch", "routing_mode_seen"))}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def refs():
    global REFS
    if REFS is None:
        REFS = json.load(open(os.path.join(HERE, "refs.json")))
    return REFS


def cand_dir(s):
    """Where the candidate scorer outputs of this training seed live; seed 42 is the pinned PCT evidence."""
    return os.path.join(PT, "out", "PCT0") if s == 42 else os.path.join(OUT, "PCR")


def read_cand(g, s):
    SR.O = cand_dir(s)
    try:
        return SR.read(g, s, "PCR")
    finally:
        SR.O = S.RCD_O


def cell_rc0(tag, s):
    p = os.path.join(PT if s == 42 else HERE, "out", "cells.txt")
    if not os.path.exists(p):
        return False
    rc = [ln.strip().split("|", 1)[0] for ln in open(p) if ln.strip().split("|", 1)[1:] == [tag]]
    return len(rc) == 1 and rc[0] == "0"


def pair(g, s):
    """One (dataset, seed) pair. Returns the record with 'missing' listing every identity or completeness problem."""
    E = f"e{S.EPOCHS[g]:03d}"; tag = TPL[g].format(s); ref = refs().get(f"{g}|{s}"); out = {"g": g, "seed": s, "tag": tag, "missing": []}
    if ref is None:
        out["missing"].append("no reference row"); return out
    c = SR.read(g, s, "CURRENT"); d = read_cand(g, s); out.update(c=c, d=d); dirc = cand_dir(s)
    if c is None:
        out["missing"].append("CURRENT scorer outputs"); return out
    if d is None:
        out["missing"].append("candidate scorer outputs"); return out
    for w, x, req in (("CURRENT", c, ("mAP", "UB", "UK", "UR", "pair", "S4", "cov")), ("candidate", d, ("mAP", "UB", "UK", "UR", "pair", "S4", "cov", "valid", "L"))):
        out["missing"] += [f"{w} {k}" for k in req if not SR.finite(x.get(k))]
        out["missing"] += [f"{w} {k} (4 finite)" for k in ("own", "p0", "p1") if not (SR.finite(x.get(k)) and len(x[k]) == 4)]
    for k in ("own", "p1"):
        if SR.finite(c.get(k)) and not all(v > 0 for v in c[k]):
            out["missing"].append(f"CURRENT {k} <= 0: relative change undefined")
    # every file belongs to this seed's run
    for k, sub in (("mideval", ["mideval"]), ("collision", ["collision"]), ("gstrat", ["near", "gstrat"])):
        j = S.jl(os.path.join(dirc, *sub, f"{g}_s{s}.json"))
        if j is None or tag not in str(j.get("result_dir")) or not str(j.get("result_dir")).endswith(E):
            out["missing"].append(f"candidate {k} result_dir is not {tag} / {E}")
    for k, v in ref["endpoints"].items():
        j = S.jl(v["path"])
        if j is None:
            out["missing"].append(f"CURRENT {k} file missing"); continue
        if sha(v["path"]) != v["sha256"]:
            out["missing"].append(f"CURRENT {k} changed since the reference manifest")
        if v["result_dir"] is not None and (ref["parent_tag"] not in str(j.get("result_dir")) or not str(j.get("result_dir")).endswith(E)):
            out["missing"].append(f"CURRENT {k} result_dir is not {ref['parent_tag']}")
    # hash-0 decoders on both sides, same seed, same identity fields
    pc, pv = ref["hash0_decoder"], os.path.join(dirc, "decoding", f"{g}_s{s}.json"); jc, jv = S.jl(pc), S.jl(pv)
    if ref.get("hash0_sha256") and (jc is None or sha(pc) != ref["hash0_sha256"]):
        out["missing"].append("pinned CURRENT hash-0 decoder changed since the reference manifest")
    for name, p_, j, t in (("CURRENT", pc, jc, ref["parent_tag"]), ("candidate", pv, jv, tag)):
        if j is None:
            out["missing"].append(f"{name} hash-0 decoder output missing"); continue
        if not S.log_ok(p_):
            out["missing"].append(f"{name} decoder log lacks the hash-0 / BIOG line")
        if t not in str(j.get("result_dir")) or not str(j.get("result_dir")).endswith(E):
            out["missing"].append(f"{name} decoder result_dir {j.get('result_dir')}")
        if not (SR.finite((j.get("codon") or {}).get("own_slot")) and len(j["codon"]["own_slot"]) == 4):
            out["missing"].append(f"{name} decoder own_slot not 4 finite values")
    if jc is not None and jv is not None and json.dumps([jc.get(x) for x in S.IDENT], sort_keys=True) != json.dumps([jv.get(x) for x in S.IDENT], sort_keys=True):
        out["missing"].append("decoder caption / row / axis / vocabulary identity differs")
    # same rows, captions, split and policy on both sides of the pair
    for k, (sub, fs) in IDF.items():
        a_, b_ = S.jl(ref["endpoints"][k]["path"]), S.jl(os.path.join(dirc, *sub, f"{g}_s{s}.json"))
        if a_ is None or b_ is None or [a_.get(x) for x in fs] != [b_.get(x) for x in fs]:
            out["missing"].append(f"{k} row / caption / split identity differs from CURRENT")
    cc, dc = S.jl(ref["endpoints"]["collision"]["path"]), S.jl(os.path.join(dirc, "collision", f"{g}_s{s}.json"))
    if cc is not None and dc is not None and cc.get("N") != dc.get("N"):
        out["missing"].append("collision N differs from CURRENT")
    if cc is None or dc is None or not S.coll_ok(cc) or not S.coll_ok(dc):
        out["missing"].append("collision decomposition: finite nonnegative counts / valid denominators")
    if not cell_rc0(tag, s):
        out["missing"].append("cell exit rc 0 not recorded once")
    if out["missing"]:
        return out
    c = dict(c, dec=jc["codon"]["own_slot"]); d = dict(d, dec=jv["codon"]["own_slot"]); pc_, pd_ = S.probs(cc), S.probs(dc)
    out.update(c=c, d=d, dmAP=d["mAP"] - c["mAP"], dUB=d["UB"] - c["UB"], dUK=d["UK"] - c["UK"], dS4=d["S4"] - c["S4"], dpair=d["pair"] - c["pair"], own_rel=(np.array(d["own"]) / np.array(c["own"]) - 1).tolist(), p1_rel=(np.array(d["p1"]) / np.array(c["p1"]) - 1).tolist(), dec_d=(np.array(d["dec"]) - np.array(c["dec"])).tolist(),
               nl_c=pc_[F], nl_d=pd_[F], lb_c=cc["BIOG"]["largest_bucket"], lb_d=dc["BIOG"]["largest_bucket"], sg_c=cc["BIOG"]["singleton_fraction"], sg_d=dc["BIOG"]["singleton_fraction"], cov_d=d.get("cov"), kc=jc["codeword"]["own_slot"], kd=jv["codeword"]["own_slot"], valid=d["valid"], L=d["L"])
    out["criteria"] = screen(out["dmAP"], out["dUB"], out["dS4"], out["own_rel"], out["dec_d"], out["p1_rel"], out["valid"] == 1.0 and out["L"] == 15)
    out["gate"] = all(out["criteria"].values()); out["advance"] = {"U/N delta >= +.010": out["dUB"] >= .010, "pair down": out["dpair"] < 0}; out["advance_eligible"] = out["gate"] and all(out["advance"].values())
    return out


def screen(dm, du, ds, own, dec, near, valid):
    return {"mAP delta >= -.008": dm >= -.008, "U/N delta >= -.05": du >= -.05, "S4 delta >= 0": ds >= 0, "own-lift rel >= -.05 every axis": all(x >= -.05 for x in own), "decoding AP delta >= -.005 every axis": all(x >= -.005 for x in dec), "near rel >= -.05 every axis": all(x >= -.05 for x in near), "validity 1.0 / 15": valid}


def aggregate(recs):
    """Paired means and sample SD over the given seeds. Any incomplete pair makes the whole aggregate INCOMPLETE."""
    miss = [f"s{r['seed']}: {m}" for r in recs for m in r["missing"]]
    if len(recs) != 3 or sorted(r["seed"] for r in recs) != list(SEEDS):
        miss.append(f"seeds {sorted(r['seed'] for r in recs)} are not exactly {list(SEEDS)}")
    if miss:
        return {"complete": False, "missing": miss}
    sc = lambda k: (float(np.mean([r[k] for r in recs])), float(np.std([r[k] for r in recs], ddof=1)))
    ax = lambda k: (np.mean([r[k] for r in recs], axis=0).tolist(), np.std([r[k] for r in recs], axis=0, ddof=1).tolist())
    a = {"complete": True, "missing": [], "mAP": sc("dmAP"), "UB": sc("dUB"), "UK": sc("dUK"), "S4": sc("dS4"), "pair": sc("dpair"), "own": ax("own_rel"), "near": ax("p1_rel"), "dec": ax("dec_d"), "nl_abs": (float(np.mean([r["nl_d"] - r["nl_c"] for r in recs])), float(np.std([r["nl_d"] - r["nl_c"] for r in recs], ddof=1))), "nl_rel_mean": float(np.mean([r["nl_d"] / r["nl_c"] - 1 for r in recs])), "valid_all": all(r["valid"] == 1.0 and r["L"] == 15 for r in recs)}
    a["criteria"] = screen(a["mAP"][0], a["UB"][0], a["S4"][0], a["own"][0], a["dec"][0], a["near"][0], a["valid_all"]); a["gate"] = all(a["criteria"].values()); a["advance"] = {"mean U/N delta >= +.010": a["UB"][0] >= .010, "mean paired pair delta < 0": a["pair"][0] < 0}; a["advance_eligible"] = a["gate"] and all(a["advance"].values())
    return a


def args_bad(a, p, g, seed):
    bad = S.args_bad(a, p, S.PATHS, S.ONLY_NEW[g])
    if a.get("random_seed") == str(seed) == p.get("random_seed"):
        bad.pop("random_seed", None)          # S.args_bad pins seed 42; here the seed must equal the pair's own
    else:
        bad["random_seed"] = (p.get("random_seed"), a.get("random_seed"), seed)
    if a.get("val_split_seed") != p.get("val_split_seed") or a.get("val_split_ratio") != p.get("val_split_ratio"):
        bad["val split"] = (p.get("val_split_seed"), a.get("val_split_seed"))
    return bad


def check_cells(seeds=(43, 44), root=None, gamma_root=None):
    """root / gamma_root exist only for the data-free replay on the finished seed-42 cells."""
    ok = True; from_pct = importlib.util.spec_from_file_location("summarize_pct", os.path.join(PT, "summarize_pct.py")); M = importlib.util.module_from_spec(from_pct); from_pct.loader.exec_module(M)
    for g in GROUPS:
        for s in seeds:
            t = TPL[g].format(s); ref = refs()[f"{g}|{s}"]; m = glob.glob(os.path.join(root or RR, f"*_{t}+bs+64+e+60+proj_lr+0.001")); E = S.EPOCHS[g]; other = glob.glob(f"/home/yschoi/gdna_textdiag/result/*_{t}+*") + glob.glob(f"{S.RES}/*_{t}+*"); chk = {"one run dir on the /data route": len(m) == 1, "no run dir on /home": not other, "cell rc 0": cell_rc0(t, s)}
            if len(m) == 1:
                d = m[0]; bad = args_bad(S.args_of(d), S.args_of(ref["run_dir"]), g, s); rows = S.log_rows(d); last = rows[-1] if rows else {}; ck = os.path.join(d, "epoch_ckpt", f"e{E:03d}", "model_state_dict.pth"); ri, rp = S.jl(os.path.join(d, "run_identity.json")) or {}, S.jl(os.path.join(ref["run_dir"], "run_identity.json")) or {}
                chk.update({"args equal the seed's parent except tag and paths": not bad, f"{E + 1} log rows": len(rows) == E + 1, "train finite": S.train_finite(rows), "final eval finite": S.fin(last.get("eval_mAP")) and S.fin(last.get("eval_mAP_at_R")), "final checkpoint": os.path.exists(ck) and os.path.getsize(ck) > 0, "identity equals the parent": bool(ri) and all(ri.get(k) == rp.get(k) for k in ("eval_cache", "feature_cache", "dataset", "seed", "val_split_ratio", "val_split_seed"))})
                if bad:
                    print(f"{t} args mismatches: {bad}")
                sc, _ = M.stats_text(d, P.STEPS[g], E, t); chk.update(sc)
                en = S.jl(os.path.join(d, "pcm_entry.json")) or {}; chk["entry record: text_only, relation bound"] = en.get("mode") == "text_only" and en.get("bound") is True
            chk.update(M.calib_check(S.jl(os.path.join(gamma_root or OUT, "gamma", t + ".json")), t))
            print(f"{t}: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in chk.items())); ok = ok and all(chk.values())
    return ok


def main():
    if "--check-cells" in sys.argv:
        sys.exit(0 if check_cells() else 1)
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); f4 = lambda v: " / ".join(f"{x:+.4f}" for x in v); pc = lambda v: " / ".join(f"{x * 100:+.1f}" for x in v) + " %"; ms = lambda t, n=4: f"{t[0]:+.{n}f} ± {t[1]:.{n}f}"
    L = ["# PCR — PCT replication on seeds 43 and 44, paired with each seed's own CURRENT", "",
         "Selection-informed replication after a failed seed-42 screen: motivated by the three-dataset S4 pattern and preserved mean codeword AP, not a retroactive pass or a guarantee that failures are seed noise. Same PCT objective files; only training seed, tags and output routes change; validation rows and relation are fixed; gamma measured per run on its own first batch. The seed-42 verdict stays FAIL whatever the mean shows.",
         "A path-level change: relation, CE vs BCE and normalization change together. Not a reproduction of PCME++. Augmentation and local false negatives are unchanged, so neither user problem is solved. S4, own and AP use caption-defined concepts on held-out rows, not held-out concepts or independent visual truth. Retrieval uses dataset labels but is still development validation. P(collision given no shared label) is a conditional proxy, kept separate from total pair. CURRENT validity is unknown (not recorded); it is never inferred from PCT.", ""]
    out, complete = {}, True; npass, nadv = 0, 0
    for g in GROUPS:
        recs = [pair(g, s) for s in SEEDS]; ag = aggregate(recs); out[g] = {"per_seed": {str(r["seed"]): r for r in recs}, "aggregate": ag}; L += [f"## {g}", ""]
        L += ["| seed | arm | mAP@R | U/N tuple / RAW / BIOG | total pair | P(collision given no shared label) | singleton / largest bucket | S4 | own lift | codon AP, hash 0 | exact P(share given d = 0) | near P(share given d = 1) | decoding coverage (min) | validity / length |", "|" + "---|" * 14]
        for r in recs:
            if r["missing"]:
                L.append(f"| {r['seed']} | INCOMPLETE | {'; '.join(r['missing'])} |" + " |" * 11); continue
            c, d = r["c"], r["d"]
            L.append(f"| {r['seed']} | CURRENT | {c['mAP']:.4f} | {c['UK']:.3f} / {c['UR']:.3f} / {c['UB']:.4f} | {c['pair']:.3e} | {r['nl_c']:.3e} | {r['sg_c']:.3f} / {r['lb_c']} | {c['S4']:.4f} | {f3(c['own'])} | {f3(c['dec'])} | {f3(c['p0'])} | {f3(c['p1'])} | {c['cov']} | unknown |")
            L.append(f"| {r['seed']} | PCT | {d['mAP']:.4f} | {d['UK']:.3f} / {d['UR']:.3f} / {d['UB']:.4f} | {d['pair']:.3e} | {r['nl_d']:.3e} | {r['sg_d']:.3f} / {r['lb_d']} | {d['S4']:.4f} | {f3(d['own'])} | {f3(d['dec'])} | {f3(d['p0'])} | {f3(d['p1'])} | {d['cov']} | {r['valid']} / {r['L']} |")
        L.append("")
        for r in recs:
            if not r["missing"]:
                L.append(f"**Seed {r['seed']}.** mAP {r['dmAP']:+.4f}; U/N {r['dUB']:+.4f}; total pair {r['dpair']:+.2e}; no-label {r['nl_d'] / r['nl_c'] - 1:+.1%}; S4 {r['dS4']:+.4f}; own rel {pc(r['own_rel'])}; AP {f4(r['dec_d'])}; near rel {pc(r['p1_rel'])}. Screen: {'PASS' if r['gate'] else 'FAIL'} (" + ", ".join(k.split(' ')[0] for k, v in r["criteria"].items() if not v) + f"); advance {'yes' if r['advance_eligible'] else 'no'} (U/N {'✓' if r['advance']['U/N delta >= +.010'] else '✗'}, pair {'✓' if r['advance']['pair down'] else '✗'}).")
        L.append("")
        if ag["complete"]:
            npass += bool(ag["gate"]); nadv += bool(ag["advance_eligible"])
            L += [f"**Paired 3-seed mean ± SD (ddof 1).** mAP {ms(ag['mAP'])}; U/N {ms(ag['UB'])}; tuple U/N {ms(ag['UK'])}; total pair {ag['pair'][0]:+.2e} ± {ag['pair'][1]:.2e}; S4 {ms(ag['S4'])}.", f"own rel, seedwise mean {pc(ag['own'][0])} (SD {' / '.join(f'{x * 100:.1f}' for x in ag['own'][1])}); near rel, seedwise mean {pc(ag['near'][0])} (SD {' / '.join(f'{x * 100:.1f}' for x in ag['near'][1])}); AP mean {f4(ag['dec'][0])} (SD {' / '.join(f'{x:.4f}' for x in ag['dec'][1])}).",
                  f"P(collision given no shared label): mean absolute change {ag['nl_abs'][0]:+.3e} ± {ag['nl_abs'][1]:.3e}; seedwise relative mean {ag['nl_rel_mean']:+.1%}. U/N or total-pair gains do not establish fewer unrelated collisions when this rate rises.",
                  "3-seed-mean screen: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in ag["criteria"].items()) + f" -> {'PASS on the means (not all-seed success, not adoption)' if ag['gate'] else 'FAIL'}. Advance: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in ag["advance"].items()) + f" -> {'eligible for review, not adoption' if ag['advance_eligible'] else 'not eligible'}.", ""]
            nw = [r for r in recs if r["seed"] != 42]; L += ["**New seeds only, exploratory replication check, not independent official evidence.** " + "; ".join(f"s{r['seed']}: S4 {r['dS4']:+.3f}, mAP {r['dmAP']:+.4f}, U/N {r['dUB']:+.4f}" for r in nw) + f". Same direction as seed 42: S4 {sum((r['dS4'] > 0) == (recs[0]['dS4'] > 0) for r in nw)} / 2, mAP {sum((r['dmAP'] > 0) == (recs[0]['dmAP'] > 0) for r in nw)} / 2, U/N {sum((r['dUB'] > 0) == (recs[0]['dUB'] > 0) for r in nw)} / 2.", ""]
            L += ["Codeword AP, mean of 4 axes, hash 0, CURRENT -> PCT by seed (post-hoc reading, not a screen item): " + "; ".join(f"s{r['seed']} {sum(r['kc']) / 4:.3f} -> {sum(r['kd']) / 4:.3f}" for r in recs) + ".", ""]
        else:
            complete = False; L += [f"3-seed aggregate INCOMPLETE (not a performance result): {'; '.join(ag['missing'])}", ""]
        gm = [S.jl(os.path.join(PT if s == 42 else HERE, "out", "gamma", TPL[g].format(s) + ".json")) for s in SEEDS]
        L += ["Gamma by seed (first batch of each run; post-scale ratio): " + "; ".join(f"s{s} {x['gamma']:.5f} ({x['post_scale_ratio']:.4f})" if x else f"s{s} missing" for s, x in zip(SEEDS, gm)) + ".", ""]
    L.append(f"3-seed means: {npass} / 3 datasets pass the screen, {nadv} / 3 eligible for advance" + ("." if complete else "; INCOMPLETE on at least one dataset.") + " The seed-42 verdict stays FAIL on all three.")
    L += ["", "Reading limits: three selected seeds give descriptive stability and limits, not significance or universality, and not independent official-test evidence. A mean pass is not adoption and hides per-seed misses shown above. No threshold, axis omission or per-dataset loss mixture is applied after results. Nothing starts automatically; next is a selection and contribution review."]
    open(os.path.join(HERE, "SUMMARY_PCR.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_pcr.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
