"""PCT summary (2026-11-05; decision_pcs_completed_textonly_20261105). Reuses stageV1/summarize_v1.py and stagePCM/summarize_pcm.py by import, so the screen, identity and completeness code stays one copy.
  summarize_pct.py --check-smoke   one smoke: path / args / finite / compact, first input aug0, second aug1, 2 forwards, EMA counter, calibration record, text path only -> out/smoke_ok.json
  summarize_pct.py --check-cells   exact recipe / epoch / finite / cell-exit checks of the 3 cells, plus the calibration record of each
  summarize_pct.py                 PCT vs CURRENT on final BIOG (the adoption screen), per dataset, every axis. PCM-family arms are not factorial controls and are not used here. Exit 0 = complete, 1 = incomplete.
A path-level change: relation, CE vs BCE and normalization change together. Not a pure false-negative ablation, not a reproduction of PCME++. Augmentation and local false negatives remain, so this does not test whether the two problems are solved."""
import glob, importlib.util, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PM = os.path.join(TD, "stagePCM"); V1D = os.path.join(TD, "stageV1")
s = importlib.util.spec_from_file_location("summarize_pcm", os.path.join(PM, "summarize_pcm.py")); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)
S = P.S; OUT = os.path.join(HERE, "out"); RR = "/data/yschoi/gdna_fixedh_route/pct/result"; GROUPS = S.GROUPS; AXN = S.AXN
ARM = "PCT0"; TAG = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15PCT0_N44_s42", "nus_base": "td1_nus_V6fK64apG0PSPCT0_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PSPCT0_N9_s42"}
TS = "td1_flickr_V6fK64apG0PSPCT0SMK_s42"; ORIG_SMOKE = os.path.join(V1D, "out", "smoke_probe", "td1_flickr_V6fK64apG0PSV1IDSMK1_s42.json")
S.OUT, S.RR, S.ARM, S.TAG = OUT, RR, ARM, TAG; S.CUR_HS0 = P.CUR_HS0


def probe_check(p, name="PCT0"):
    f = p.get("first_batch", {}).get("forwards", []); chk = {f"{name}: exactly 2 forwards on the first train batch": len(f) == 2}
    if len(f) == 2:
        both = lambda x, v: x["eq"][v]["tokens"] and x["eq"][v]["global"]; none = lambda x, v: not x["eq"][v]["tokens"] and not x["eq"][v]["global"]; rv = p.get("revive_step_before_f1_f2_and_next_batch", [])
        chk.update({f"{name}: forward 1 == aug0, != clean, != aug1": both(f[0], "aug0") and none(f[0], "clean") and none(f[0], "aug1"), f"{name}: forward 2 == aug1, != clean, != aug0": both(f[1], "aug1") and none(f[1], "clean") and none(f[1], "aug0"),
                    f"{name}: every train batch has exactly 2 forwards": p.get("forwards_per_batch_set") == [2], f"{name}: train batches 140, forwards 280": p.get("train_batches") == 140 and p.get("train_forwards") == 280,
                    f"{name}: probe left RNG unchanged": p.get("rng_unchanged_by_probe") is True, f"{name}: EMA counter +1 per forward": len(rv) == 3 and None not in rv and rv[1] - rv[0] == 1 and rv[2] - rv[1] == 1})
    return chk


def calib_check(rec, name):
    if not rec:
        return {f"{name}: calibration record present": False}
    return {f"{name}: calibration record present": True, f"{name}: norms finite and positive": S.fin(rec["old_norm"]) and S.fin(rec["new_norm_unscaled"]) and rec["old_norm"] > 0 and rec["new_norm_unscaled"] > 0,
            f"{name}: unscaled ratio within [.1, 10]": .1 <= rec["unscaled_ratio"] <= 10, f"{name}: post-scale ratio within .95-1.05": .95 <= rec["post_scale_ratio"] <= 1.05, f"{name}: calibration left the RNG unchanged": rec["rng_unchanged"] is True, f"{name}: first epoch": rec["epoch"] == 0, f"{name}: tensor [B, 4, 12]": rec["i_n_shape"][1:] == [4, 12] and rec["t_n_shape"] == rec["i_n_shape"]}


def stats_text(d, steps, epochs, name):
    """The text path ran on every step of every epoch on all 4 axes; no local statistics exist, because the local path is the pinned one."""
    st = S.jl(os.path.join(d, "pcm_stats.json")); chk = {f"{name}: pcm_stats present": st is not None}
    if not st:
        return chk, None
    pe = st["per_epoch"]; bad = []
    for e, paths in pe.items():
        ax = paths.get("text", {})
        if "local" in paths or sorted(ax) != ["1", "2", "3", "4"]:
            bad.append(f"e{e} {sorted(paths)} {sorted(ax)}"); continue
        bad += [f"e{e} text {m}" for m, v in ax.items() if v["calls"] + v["skipped"] != steps or not all(S.fin(v[k]) for k in ("p_pos", "p_neg", "b", "loss", "known_share"))]
    chk[f"{name}: text path complete, no local statistics"] = sorted(pe, key=int) == [str(e) for e in range(epochs + 1)] and not bad
    if bad:
        print(f"{name} pcm_stats problems: {bad[:6]}")
    return chk, st


def check_smoke():
    g = "flickr25k_base"; p = S.args_of(S.parent_dir(g)); d = S.run_dir(TS); other = glob.glob(f"/home/yschoi/gdna_textdiag/result/*_{TS}+*") + glob.glob(f"{S.RES}/*_{TS}+*")
    chk = {"one run dir on the /data route": bool(d) and d.startswith(RR + "/"), "no run dir on /home": not other, "cell rc 0": S.cell_rc0(TS)}
    if d:
        a = S.args_of(d); bad = S.args_bad(a, p, S.PATHS | {"stop_after_epoch", "eval_every"}, S.ONLY_NEW[g]); rows = S.log_rows(d); sz = os.path.getsize(os.path.join(d, "model_state_dict.pth")) / 1048576
        chk.update({"args equal the parent except tag, paths, stop_after_epoch 1, eval_every 1": not bad and a.get("stop_after_epoch") == "1" and a.get("eval_every") == "1", "2 log rows": len(rows) == 2, "train finite": S.train_finite(rows),
                    "eval finite on both rows": bool(rows) and all(S.fin(r.get("eval_mAP")) and S.fin(r.get("eval_mAP_at_R")) for r in rows), "compact final (< 100 MiB)": sz < 100, "no heads saved": not os.path.exists(os.path.join(d, "pcm_heads.pth"))})
        sc, st = stats_text(d, 70, 1, "PCT0"); chk.update(sc)
        en = S.jl(os.path.join(d, "pcm_entry.json")) or {}; chk["entry record: text_only, bound"] = en.get("mode") == "text_only" and en.get("bound") is True
        rec = S.jl(os.path.join(OUT, "gamma", TS + ".json")); chk.update(calib_check(rec, "PCT0")); print(f"calibration: {rec}")
        if st:
            last = st["per_epoch"]["1"]["text"]; print("last-epoch text relation: " + "; ".join(f"{m} known {v['known_share']:.3f} p+ {v['p_pos']:.3f} p- {v['p_neg']:.4f} b {v['b']:.2f} skipped {v['skipped']}" for m, v in sorted(last.items())))
    pr = S.jl(os.path.join(OUT, "smoke_probe", TS + ".json")) or {}; chk.update(probe_check(pr)); o = S.jl(ORIG_SMOKE) or {}
    chk["same first-batch input fingerprints as the V1 control smoke (CURRENT inputs)"] = bool(pr.get("first_batch", {}).get("fingerprints")) and pr["first_batch"]["fingerprints"] == o.get("first_batch", {}).get("fingerprints")
    print("PCT0: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in chk.items())); ok = all(chk.values())
    print(f"information, not a gate: all train-batch fingerprints equal the V1 control smoke: {pr.get('train_batch_fp') == o.get('train_batch_fp')}")
    json.dump({"pass": ok, "checks": chk}, open(os.path.join(OUT, "smoke_check.json"), "w"), indent=1)
    if ok:
        json.dump({"pass": True}, open(os.path.join(OUT, "smoke_ok.json"), "w"), indent=1)
    return ok


def check_cells():
    ok = S.check_cells()
    for g in GROUPS:
        d = S.run_dir(TAG[g])
        if d:
            sc, st = stats_text(d, P.STEPS[g], S.EPOCHS[g], g); sc.update(calib_check(S.jl(os.path.join(OUT, "gamma", TAG[g] + ".json")), g))
            print("; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in sc.items())); ok = ok and all(sc.values())
    return ok


def main():
    if "--check-smoke" in sys.argv:
        sys.exit(0 if check_smoke() else 1)
    if "--check-cells" in sys.argv:
        sys.exit(0 if check_cells() else 1)
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); f4 = lambda v: " / ".join(f"{x:+.4f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v); F = "P(coll | no shared label)"
    L = ["# PCT — CURRENT with only the text-DNA CE replaced by the mean-only pair BCE, vs CURRENT (seed 42 screen)", "",
         "Selection-informed. Inputs aug0 / aug1, both forwards and EMA writes, all global and local CIB terms, lambdas, text-code KL and everything else stay on the CURRENT path. A path-level change: relation, CE vs BCE and normalization change together, so it is not a pure false-negative ablation. Not a reproduction of PCME++; no variance head or VIB.",
         "Scale: one constant per run, gamma = old CE gradient norm / new BCE gradient norm at the same i_n on the first training batch, fixed afterward. That matches only the first-batch representation gradient, not total updates or later gradients. Augmentation and local false negatives remain, so this does not test whether the two problems are solved.",
         "The relation is a noisy pseudo-label from training captions, sharing the semantic endpoints' vocabulary: a gain there is caption-defined, not independent visual truth. P(collision given no shared label) is a conditional proxy, kept separate from total pair. Final BIOG, validation queries -> full opt_train DB, existing scorers, AP at hash 0. Adoption is judged only against CURRENT.", ""]
    out, complete, npass, nadv = {}, True, 0, 0
    for g in GROUPS:
        L += [f"## {g}", ""]; r = S.cell(g); out[g] = r
        if r["missing"]:
            L += [f"INCOMPLETE (not a performance result) — {'; '.join(r['missing'])}", ""]; complete = False; continue
        npass += bool(r["gate"]); nadv += bool(r["advance_eligible"]); c, d = r["c"], r["d"]; cc, dc = r["coll_c"], r["coll_d"]
        cs = S.jl(os.path.join(S.RA, "collision", f"{g}_s42.json")); ds = S.jl(os.path.join(OUT, ARM, "collision", f"{g}_s42.json")); kc = S.jl(P.CUR_HS0[g])["codeword"]["own_slot"]; kd = S.jl(os.path.join(OUT, ARM, "decoding", f"{g}_s42.json"))["codeword"]["own_slot"]
        L += ["| reading | CURRENT | PCT |", "|---|---|---|", f"| mAP@R | {c['mAP']:.4f} | {d['mAP']:.4f} |", f"| U/N tuple / RAW / BIOG | {cs['K']['U_over_N']:.3f} / {cs['RAW']['U_over_N']:.3f} / {cs['BIOG']['U_over_N']:.3f} | {ds['K']['U_over_N']:.3f} / {ds['RAW']['U_over_N']:.3f} / {ds['BIOG']['U_over_N']:.3f} |",
              f"| pair tuple / RAW / BIOG | {cs['K']['pair_collision']:.2e} / {cs['RAW']['pair_collision']:.2e} / {cs['BIOG']['pair_collision']:.2e} | {ds['K']['pair_collision']:.2e} / {ds['RAW']['pair_collision']:.2e} / {ds['BIOG']['pair_collision']:.2e} |",
              f"| P(collision given no shared label) | {r['prob_c'][F]:.3e} | {r['prob_d'][F]:.3e} |", f"| singleton fraction / largest bucket | {cc['singleton_fraction']:.3f} / {cc['largest_bucket']} | {dc['singleton_fraction']:.3f} / {dc['largest_bucket']} |", f"| S4 | {c['S4']:.4f} | {d['S4']:.4f} |"]
        for key, name in (("own", "own lift"), ("dec", "codon AP, hash 0"), ("p1", "near P(share given d = 1)")):
            L.append(f"| {name} ({' / '.join(AXN)}) | {f3(c[key])} | {f3(d[key])} |")
        L.append(f"| codeword AP, hash 0 (post-hoc reading, not a screen item) | {f3(kc)} | {f3(kd)} |")
        L += ["", f"**PCT vs CURRENT.** mAP {d['mAP'] - c['mAP']:+.4f}; U/N {d['UB'] - c['UB']:+.4f}; total pair {d['pair'] / c['pair'] - 1:+.1%}; P(collision given no shared label) {r['prob_d'][F] / r['prob_c'][F] - 1:+.1%}; S4 {d['S4'] - c['S4']:+.4f}; own rel {pc(r['own_rel'])}; AP {f4(r['dec_d'])}; near rel {pc(r['p1_rel'])}; validity {d['valid']} / {d['L']}.",
              "screen: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}. advance: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["advance"].items()) + f" -> {'advance-eligible (a single-seed signal; not adoption)' if r['advance_eligible'] else 'not advance-eligible'}.", ""]
        rec = S.jl(os.path.join(OUT, "gamma", TAG[g] + ".json")); rd = S.run_dir(TAG[g]); st = S.jl(os.path.join(rd, "pcm_stats.json")) if rd else None
        if rec:
            L += [f"Calibration: gamma {rec['gamma']}, unscaled new / old {rec['unscaled_ratio']:.3f}, post-scale {rec['post_scale_ratio']:.4f}, old norm {rec['old_norm']:.5f}, shape {rec['i_n_shape']}, i_n fingerprint {rec['i_n_fp']}.", ""]
        if st:
            last = st["per_epoch"][str(S.EPOCHS[g])]["text"]; sk = sum(v["skipped"] for e in st["per_epoch"].values() for v in e["text"].values())
            L += ["Last-epoch text relation (p+ / p-, known share): " + "; ".join(f"{AXN[int(m) - 1]} {v['p_pos']:.2f} / {v['p_neg']:.3f}, {v['known_share']:.2f}" for m, v in sorted(last.items())) + f". Skipped terms: {sk}. per_epoch.loss is the BCE before gamma.", ""]
    L.append(f"Seed-42 screen: {npass} / 3 pass, advance-eligible {nadv} / 3" + ("." if complete else "; INCOMPLETE on at least one cell.") + " One seed, no significance claim; any pass stays provisional.")
    L += ["", "Reading limits: a miss means this setting missed the guards; it does not reject the two hypotheses or other relation designs. A pass does not isolate a cause and does not solve augmentation or local false negatives. Nothing starts automatically from this result."]
    open(os.path.join(HERE, "SUMMARY_PCT.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_pct.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
