"""PCS summary (2026-11-05; decision_pcm_completed_scale_followup_20261105). Reuses stageV1/summarize_v1.py and stagePCM/summarize_pcm.py by import, so the screen, identity and completeness code stays one copy.
  summarize_pcs.py --check-smoke   one smoke: path / args / finite / compact, first-batch inputs, same initial inputs as the original PCM1 smoke, first-batch ratios within .95-1.05 -> out/smoke_ok.json
  summarize_pcs.py --check-cells   exact recipe / epoch / finite / cell-exit checks of the 3 cells, plus pcm_stats completeness and the recorded multipliers
  summarize_pcs.py                 scaled PCM1 vs CURRENT (screen, advance) and vs original PCM1 (descriptive), per dataset, every axis. Exit 0 = complete, 1 = incomplete.
Selection-informed: chosen after seeing the original failures; the coefficients come only from recorded first-batch training gradients. It tests a scale change inside PCM1, not uncertainty, and it does not prove that scale caused the failures."""
import glob, importlib.util, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PM = os.path.join(TD, "stagePCM")
s = importlib.util.spec_from_file_location("summarize_pcm", os.path.join(PM, "summarize_pcm.py")); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)
S = P.S; SR = S.SR; OUT = os.path.join(HERE, "out"); RR = "/data/yschoi/gdna_fixedh_route/pcs/result"; GROUPS = S.GROUPS; AXN = S.AXN
ARM = "PCS1"; TAG = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15PCS1_N44_s42", "nus_base": "td1_nus_V6fK64apG0PSPCS1_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PSPCS1_N9_s42"}
TS = "td1_flickr_V6fK64apG0PSPCS1SMK_s42"; ORIG_SMOKE = os.path.join(PM, "out", "smoke_probe", "td1_flickr_V6fK64apG0PSPCM1SMK_s42.json"); ORIG_STATS = "/data/yschoi/gdna_fixedh_route/pcm/result/*_td1_flickr_V6fK64apG0PSPCM1SMK_s42+bs+64+e+60+proj_lr+0.001/pcm_stats.json"
GAMMA = json.load(open(os.path.join(HERE, "gamma.json")))["table"]; DS = {"coco_T10W15": "MSCOCO", "nus_base": "NUSWIDE", "flickr25k_base": "Flickr25k"}
S.OUT, S.RR, S.ARM, S.TAG = OUT, RR, ARM, TAG; S.CUR_HS0 = P.CUR_HS0


def ratio_check(st, orig):
    """Implementation check of the prescribed multiplication, not a performance gate: same initial 'old' gradient as the original run, new / old within .95-1.05 on both paths."""
    gr = st.get("grad_ratio", {}); og = orig.get("grad_ratio", {}); chk = {}
    for p in ("local", "text"):
        chk[f"{p} first-batch ratio within .95-1.05"] = p in gr and .95 <= gr[p]["ratio"] <= 1.05
        chk[f"{p} old gradient equals the original run's (same initial inputs)"] = p in gr and p in og and abs(gr[p]["old"] / og[p]["old"] - 1) < 1e-3
    return chk


def check_smoke():
    g = "flickr25k_base"; p = S.args_of(S.parent_dir(g)); d = S.run_dir(TS); other = glob.glob(f"/home/yschoi/gdna_textdiag/result/*_{TS}+*") + glob.glob(f"{S.RES}/*_{TS}+*")
    chk = {"one run dir on the /data route": bool(d) and d.startswith(RR + "/"), "no run dir on /home": not other, "cell rc 0": S.cell_rc0(TS)}
    if d:
        a = S.args_of(d); bad = S.args_bad(a, p, S.PATHS | {"stop_after_epoch", "eval_every"}, S.ONLY_NEW[g]); rows = S.log_rows(d); sz = os.path.getsize(os.path.join(d, "model_state_dict.pth")) / 1048576
        chk.update({"args equal the parent except tag, paths, stop_after_epoch 1, eval_every 1": not bad and a.get("stop_after_epoch") == "1" and a.get("eval_every") == "1", "2 log rows": len(rows) == 2, "train finite": S.train_finite(rows),
                    "eval finite on both rows": bool(rows) and all(S.fin(r.get("eval_mAP")) and S.fin(r.get("eval_mAP_at_R")) for r in rows), "compact final (< 100 MiB)": sz < 100})
        sc, st = P.stats_check(d, 70, 1, "PCS1"); chk.update(sc)
        en = S.jl(os.path.join(d, "pcm_entry.json")) or {}; want = {"local": GAMMA["Flickr25k"]["gamma_local"], "text": GAMMA["Flickr25k"]["gamma_text"]}
        chk["entry record: p1, bound, exact multipliers"] = en.get("mode") == "p1" and en.get("bound") is True and en.get("gamma") == want
        hp = os.path.join(d, "pcm_heads.pth"); chk["p1 heads saved"] = os.path.exists(hp)
        if os.path.exists(hp):
            import torch
            sd = torch.load(hp, map_location="cpu"); moved = [float(v.abs().max()) for k, v in sd.items() if k.endswith(".weight")]; chk["p1 head weights moved from their zero init"] = len(moved) == 12 and all(x > 0 for x in moved)
        if st:
            og = glob.glob(ORIG_STATS); orig = S.jl(og[0]) if len(og) == 1 else {}; print(f"gradient ratios: {st.get('grad_ratio')}; original: {orig.get('grad_ratio')}"); chk.update(ratio_check(st, orig))
            last = st["per_epoch"]["1"]; print("last-epoch relation: " + "; ".join(f"{pth} {m} known {v['known_share']:.3f} p+ {v['p_pos']:.3f} p- {v['p_neg']:.4f} b {v['b']:.2f} s {v['s']:.3f} sStd {v['s_std']:.4f} clamp {v['clamp']:.4f} noPosRows {v['no_pos_row_share']:.2f} skipped {v['skipped']}" for pth in ("local", "text") for m, v in sorted(last[pth].items())))
    pr = S.jl(os.path.join(OUT, "smoke_probe", TS + ".json")) or {}; chk.update(P.probe_check(pr, "PCS1")); o = S.jl(ORIG_SMOKE) or {}
    chk["same first-batch input fingerprints as the original PCM1 smoke"] = bool(pr.get("first_batch", {}).get("fingerprints")) and pr["first_batch"]["fingerprints"] == o.get("first_batch", {}).get("fingerprints")
    print("PCS1: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in chk.items())); ok = all(chk.values())
    print(f"information, not a gate: all train-batch fingerprints equal the original PCM1 smoke: {pr.get('train_batch_fp') == o.get('train_batch_fp')}")
    json.dump({"pass": ok, "checks": chk}, open(os.path.join(OUT, "smoke_check.json"), "w"), indent=1)
    if ok:
        json.dump({"pass": True}, open(os.path.join(OUT, "smoke_ok.json"), "w"), indent=1)
    return ok


def check_cells():
    ok = S.check_cells()
    for g in GROUPS:
        d = S.run_dir(TAG[g])
        if d:
            sc, st = P.stats_check(d, P.STEPS[g], S.EPOCHS[g], g); G = GAMMA[DS[g]]; sc[f"{g}: recorded multipliers exact"] = bool(st) and st.get("gamma") == {"local": G["gamma_local"], "text": G["gamma_text"]}
            print("; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in sc.items())); ok = ok and all(sc.values())
    return ok


def _orig(g):
    return P._read_other(g, os.path.join(PM, "out"), "PCM1")


def _collv(path):
    return S.jl(path)


def main():
    if "--check-smoke" in sys.argv:
        sys.exit(0 if check_smoke() else 1)
    if "--check-cells" in sys.argv:
        sys.exit(0 if check_cells() else 1)
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); f4 = lambda v: " / ".join(f"{x:+.4f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v)
    L = ["# PCS — PCM1 with two fixed train-derived multipliers on the new BCE terms, vs CURRENT and vs original PCM1 (seed 42 screen)", "",
         "Selection-informed: this control was chosen after seeing the original failures. The multipliers come only from recorded first-batch training gradients: gamma_path = 1 / original PCM1 ratio. Local: global / 5 + sum_m[gamma_local BCE_m + VIB_m] / 5. Text: mean_m[gamma_text BCE_m + VIB_m].",
         "Everything else is PCM1. PCM0 was not rerun, so this says nothing about uncertainty at the new scale. Equal first-batch force does not mean equal force later: magnitudes change in training and nothing is reweighted. A result here does not prove that scale caused the original failures.",
         "Relation: a noisy pseudo-label from training captions, sharing the semantic endpoints' vocabulary, so a gain there is caption-defined, not independent visual truth. Not a reproduction of PCME++. Final BIOG, validation queries -> full opt_train DB, existing scorers, AP at hash 0. CURRENT and original PCM1 outputs reused.", ""]
    out, complete, npass, nadv = {}, True, 0, 0
    for g in GROUPS:
        L += [f"## {g}", ""]; r = S.cell(g); out[g] = r; o = _orig(g)
        if r["missing"]:
            L += [f"INCOMPLETE (not a performance result) — {'; '.join(r['missing'])}", ""]; complete = False; continue
        npass += bool(r["gate"]); nadv += bool(r["advance_eligible"]); c, d = r["c"], r["d"]; cc, dc = r["coll_c"], r["coll_d"]; oc = S.jl(os.path.join(PM, "out", "PCM1", "collision", f"{g}_s42.json")); F = "P(coll | no shared label)"; op = S.probs(oc)
        cs = S.jl(os.path.join(S.RA, "collision", f"{g}_s42.json")); ds = S.jl(os.path.join(OUT, ARM, "collision", f"{g}_s42.json"))
        L += ["| reading | CURRENT | original PCM1 | scaled PCM1 |", "|---|---|---|---|", f"| mAP@R | {c['mAP']:.4f} | {o['mAP']:.4f} | {d['mAP']:.4f} |",
              f"| U/N tuple / RAW / BIOG | {cs['K']['U_over_N']:.3f} / {cs['RAW']['U_over_N']:.3f} / {cs['BIOG']['U_over_N']:.3f} | {oc['K']['U_over_N']:.3f} / {oc['RAW']['U_over_N']:.3f} / {oc['BIOG']['U_over_N']:.3f} | {ds['K']['U_over_N']:.3f} / {ds['RAW']['U_over_N']:.3f} / {ds['BIOG']['U_over_N']:.3f} |",
              f"| pair tuple / RAW / BIOG | {cs['K']['pair_collision']:.2e} / {cs['RAW']['pair_collision']:.2e} / {cs['BIOG']['pair_collision']:.2e} | {oc['K']['pair_collision']:.2e} / {oc['RAW']['pair_collision']:.2e} / {oc['BIOG']['pair_collision']:.2e} | {ds['K']['pair_collision']:.2e} / {ds['RAW']['pair_collision']:.2e} / {ds['BIOG']['pair_collision']:.2e} |",
              f"| P(collision given no shared label) | {r['prob_c'][F]:.3e} | {op[F]:.3e} | {r['prob_d'][F]:.3e} |", f"| largest bucket | {cc['largest_bucket']} | {oc['BIOG']['largest_bucket']} | {dc['largest_bucket']} |", f"| S4 | {c['S4']:.4f} | {o['S4']:.4f} | {d['S4']:.4f} |"]
        for key, name in (("own", "own lift"), ("dec", "codon AP"), ("p1", "near P(share given d = 1)")):
            ov = o["dec"] if key != "dec" else S.jl(os.path.join(PM, "out", "PCM1", "decoding", f"{g}_s42.json"))["codon"]["own_slot"]
            L.append(f"| {name} ({' / '.join(AXN)}) | {f3(c[key])} | {f3(o[key] if key != 'dec' else ov)} | {f3(d[key])} |")
        ov = S.jl(os.path.join(PM, "out", "PCM1", "decoding", f"{g}_s42.json"))["codon"]["own_slot"]
        L += ["", f"**Scaled PCM1 vs CURRENT.** mAP {d['mAP'] - c['mAP']:+.4f}; U/N {d['UB'] - c['UB']:+.4f}; total pair {d['pair'] / c['pair'] - 1:+.1%}; P(collision given no shared label) {r['prob_d'][F] / r['prob_c'][F] - 1:+.1%}; S4 {d['S4'] - c['S4']:+.4f}; own rel {pc(r['own_rel'])}; AP {f4(r['dec_d'])}; near rel {pc(r['p1_rel'])}; validity {d['valid']} / {d['L']}.",
              "screen: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}. advance: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["advance"].items()) + f" -> {'advance-eligible (a single-seed signal; not adoption)' if r['advance_eligible'] else 'not advance-eligible'}.", "",
              f"**Scaled PCM1 vs original PCM1 (the scale change only).** mAP {d['mAP'] - o['mAP']:+.4f}; U/N {d['UB'] - o['UB']:+.4f}; total pair {d['pair'] / o['pair'] - 1:+.1%}; P(collision given no shared label) {r['prob_d'][F] / op[F] - 1:+.1%}; S4 {d['S4'] - o['S4']:+.4f}; own rel {pc((np.array(d['own']) / np.array(o['own']) - 1).tolist())}; AP {f4((np.array(d['dec']) - np.array(ov)).tolist())}; near rel {pc((np.array(d['p1']) / np.array(o['p1']) - 1).tolist())}.", ""]
        rd = S.run_dir(TAG[g]); st = S.jl(os.path.join(rd, "pcm_stats.json")) if rd else None
        if st:
            last = st["per_epoch"][str(S.EPOCHS[g])]; skipped = sum(v["skipped"] for e in st["per_epoch"].values() for p_ in e.values() for v in p_.values())
            L += [f"Multipliers {st.get('gamma')}. First-batch gradient new / old {st.get('grad_ratio')}. Last-epoch p+ / p-, known, rows without a positive, s std, clamp: " + "; ".join(f"{pth} {AXN[int(m) - 1]} {v['p_pos']:.2f} / {v['p_neg']:.3f}, {v['known_share']:.2f}, {v['no_pos_row_share']:.2f}, {v['s_std']:.3f}, {v['clamp']:.4f}" for pth in ("local", "text") for m, v in sorted(last[pth].items())) + f". Skipped terms: {skipped}.", ""]
    L.append(f"Seed-42 screen: {npass} / 3 pass, advance-eligible {nadv} / 3" + ("." if complete else "; INCOMPLETE on at least one cell.") + " One seed, no significance claim; any pass stays provisional.")
    L += ["", "Reading limits: a miss means this setting missed the guards; it does not reject the two hypotheses or other relation designs. A difference from original PCM1 is the effect of these two constants under one seed; it does not show that scale caused the original failures. Nothing starts automatically from this result."]
    open(os.path.join(HERE, "SUMMARY_PCS.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_pcs.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
