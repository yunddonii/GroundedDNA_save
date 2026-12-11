"""PCM summary (2026-11-05; pcmepp_adaptation_review_20261105; reuses stageV1/summarize_v1.py by import so the screen, identity and completeness code stays one copy).
  summarize_pcm.py --check-smoke   two smokes: path / args / finite / compact, first-batch inputs, relation statistics, gradient ratios -> out/smoke_ok.json
  summarize_pcm.py --check-cells   exact recipe / epoch / finite / cell-exit checks of the 6 cells, plus pcm_stats completeness
  summarize_pcm.py                 CURRENT, V1, PCM0, PCM1 on final BIOG, per dataset. Exit 0 = complete, 1 = incomplete.
Screen and advance vs CURRENT are the existing ones (one seed: a screen, not adoption). V1 is a descriptive comparator. PCM1 - PCM0 is the head and VIB together. Decoding AP at PYTHONHASHSEED 0 on every arm."""
import glob, importlib.util, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); V1D = os.path.join(TD, "stageV1")
s = importlib.util.spec_from_file_location("summarize_v1", os.path.join(V1D, "summarize_v1.py")); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
SR = S.SR; OUT = os.path.join(HERE, "out"); RR = "/data/yschoi/gdna_fixedh_route/pcm/result"; GROUPS = S.GROUPS; AXN = S.AXN
ARMS = ("PCM0", "PCM1")
TAG = {a: {"coco_T10W15": f"td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus_base": f"td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr25k_base": f"td1_flickr_V6fK64apG0PS{a}_N9_s42"} for a in ARMS}
TS, TC = "td1_flickr_V6fK64apG0PSPCM0SMK_s42", "td1_flickr_V6fK64apG0PSPCM1SMK_s42"; SMOKE_BATCHES = 140; STEPS = {"coco_T10W15": 140, "nus_base": 147, "flickr25k_base": 70}
CUR_HS0 = {"coco_T10W15": os.path.join(V1D, "out", "hs0", "CURRENT", "decoding", "coco_T10W15_s42.json"), "nus_base": os.path.join(V1D, "out", "hs0", "CURRENT", "decoding", "nus_base_s42.json"),
           "flickr25k_base": os.path.join(TD, "stageV6", "fixed_sgp_lr05", "out", "hs0", "B0", "decoding", "flickr25k_base_s42.json")}
S.OUT, S.RR, S.CUR_HS0 = OUT, RR, CUR_HS0


def probe_check(p, name):
    f = p.get("first_batch", {}).get("forwards", []); chk = {f"{name}: exactly 2 forwards on the first train batch": len(f) == 2}
    if len(f) == 2:
        both = lambda x, v: x["eq"][v]["tokens"] and x["eq"][v]["global"]; none = lambda x, v: not x["eq"][v]["tokens"] and not x["eq"][v]["global"]
        rv = p.get("revive_step_before_f1_f2_and_next_batch", [])
        chk.update({f"{name}: forward 1 == clean, != aug0, != aug1": both(f[0], "clean") and none(f[0], "aug0") and none(f[0], "aug1"), f"{name}: forward 2 == aug1, != clean, != aug0": both(f[1], "aug1") and none(f[1], "clean") and none(f[1], "aug0"),
                    f"{name}: clean != aug0 in >= 1 row": p["first_batch"]["rows_clean_ne_aug0"]["tokens"] >= 1, f"{name}: every train batch has exactly 2 forwards": p.get("forwards_per_batch_set") == [2],
                    f"{name}: train batches {SMOKE_BATCHES}, forwards {2 * SMOKE_BATCHES}": p.get("train_batches") == SMOKE_BATCHES and p.get("train_forwards") == 2 * SMOKE_BATCHES, f"{name}: probe left RNG unchanged": p.get("rng_unchanged_by_probe") is True,
                    f"{name}: EMA counter +1 per forward": len(rv) == 3 and None not in rv and rv[1] - rv[0] == 1 and rv[2] - rv[1] == 1})
    return chk


def stats_check(d, steps, epochs, name):
    """Both paths ran on every step of every epoch, on all 4 axes; shares finite; skipped terms are counted, not hidden."""
    st = S.jl(os.path.join(d, "pcm_stats.json")); chk = {f"{name}: pcm_stats present": st is not None}
    if not st:
        return chk, None
    pe = st["per_epoch"]; good = sorted(pe, key=int) == [str(e) for e in range(epochs + 1)]; bad = []
    for e, paths in pe.items():
        for path in ("local", "text"):
            ax = paths.get(path, {})
            if sorted(ax) != ["1", "2", "3", "4"]:
                bad.append(f"e{e} {path} axes {sorted(ax)}"); continue
            for m, v in ax.items():
                if v["calls"] + v["skipped"] != steps or not all(S.fin(v[k]) for k in ("p_pos", "p_neg", "b", "loss", "known_share")):
                    bad.append(f"e{e} {path} {m}")
    chk[f"{name}: pcm_stats epochs, paths, axes, calls complete and finite"] = good and not bad
    if bad:
        print(f"{name} pcm_stats problems: {bad[:6]}")
    return chk, st


def check_smoke():
    g = "flickr25k_base"; p = S.args_of(S.parent_dir(g)); ok = True; res = {}; probes = {}
    for t, name in ((TS, "PCM0"), (TC, "PCM1")):
        d = S.run_dir(t); other = glob.glob(f"/home/yschoi/gdna_textdiag/result/*_{t}+*") + glob.glob(f"{S.RES}/*_{t}+*")
        chk = {"one run dir on the /data route": bool(d) and d.startswith(RR + "/"), "no run dir on /home": not other, "cell rc 0": S.cell_rc0(t)}
        if d:
            a = S.args_of(d); bad = S.args_bad(a, p, S.PATHS | {"stop_after_epoch", "eval_every"}, S.ONLY_NEW[g]); rows = S.log_rows(d); sz = os.path.getsize(os.path.join(d, "model_state_dict.pth")) / 1048576
            chk.update({"args equal the parent except tag, paths, stop_after_epoch 1, eval_every 1": not bad and a.get("stop_after_epoch") == "1" and a.get("eval_every") == "1", "2 log rows": len(rows) == 2, "train finite": S.train_finite(rows),
                        "eval finite on both rows": bool(rows) and all(S.fin(r.get("eval_mAP")) and S.fin(r.get("eval_mAP_at_R")) for r in rows), "compact final (< 100 MiB)": sz < 100})
            sc, st = stats_check(d, 70, 1, name); chk.update(sc)
            en = S.jl(os.path.join(d, "pcm_entry.json")) or {}; chk["entry record: mode, bound"] = en.get("mode") == ("p0" if name == "PCM0" else "p1") and en.get("bound") is True
            if name == "PCM1":
                hp = os.path.join(d, "pcm_heads.pth"); chk["p1 heads saved"] = os.path.exists(hp)
                if os.path.exists(hp):
                    import torch
                    sd = torch.load(hp, map_location="cpu"); moved = [float(v.abs().max()) for k, v in sd.items() if k.endswith(".weight")]
                    chk["p1 head weights moved from their zero init (optimizer really updates them)"] = len(moved) == 12 and all(x > 0 for x in moved)
            if st:
                gr = st.get("grad_ratio", {}); chk["gradient ratio new / old within [.1, 10] on both paths (a size check, not a tuning step)"] = all(k in gr and .1 <= gr[k]["ratio"] <= 10 for k in ("local", "text")); print(f"{name} gradient ratios: {gr}")
                last = st["per_epoch"]["1"]; print(f"{name} last-epoch relation: " + "; ".join(f"{pth} {m} known {v['known_share']:.3f} p+ {v['p_pos']:.3f} p- {v['p_neg']:.4f} b {v['b']:.2f} s {v['s']:.3f} sStd {v.get('s_std', 0):.4f} clamp {v.get('clamp', 0):.4f} noPosRows {v['no_pos_row_share']:.2f} skipped {v['skipped']}" for pth in ("local", "text") for m, v in sorted(last[pth].items())))
        pp = os.path.join(OUT, "smoke_probe", t + ".json"); probes[name] = S.jl(pp) or {}; chk.update(probe_check(probes[name], name))
        print(f"{name}: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in chk.items())); ok = ok and all(chk.values()); res[name] = chk
    fp0, fp1 = probes["PCM0"].get("first_batch", {}).get("fingerprints"), probes["PCM1"].get("first_batch", {}).get("fingerprints")
    same = bool(fp0) and fp0 == fp1; print(f"same first-batch input fingerprints in PCM0 and PCM1: {same}"); ok = ok and same
    print(f"information, not a gate: all train-batch fingerprints identical: {probes['PCM0'].get('train_batch_fp') == probes['PCM1'].get('train_batch_fp')}")
    json.dump({"pass": ok, "runs": res}, open(os.path.join(OUT, "smoke_check.json"), "w"), indent=1)
    if ok:
        json.dump({"pass": True}, open(os.path.join(OUT, "smoke_ok.json"), "w"), indent=1)
    return ok


def check_cells():
    ok = True
    for arm in ARMS:
        S.TAG = TAG[arm]
        ok = S.check_cells() and ok
        for g in GROUPS:
            d = S.run_dir(TAG[arm][g])
            if d:
                sc, _ = stats_check(d, STEPS[g], S.EPOCHS[g], f"{arm} {g}"); print("; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in sc.items())); ok = ok and all(sc.values())
    return ok


def _read_other(g, o, arm):
    SR.O = os.path.join(o, arm)
    try:
        return SR.read(g, 42, arm)
    finally:
        SR.O = S.RCD_O


def main():
    if "--check-smoke" in sys.argv:
        sys.exit(0 if check_smoke() else 1)
    if "--check-cells" in sys.argv:
        sys.exit(0 if check_cells() else 1)
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); f4 = lambda v: " / ".join(f"{x:+.4f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v)
    L = ["# PCM — pairwise relation losses on the clean first forward, deterministic (PCM0) and with uncertainty (PCM1), vs CURRENT (seed 42 screen)", "",
         "Our application hypothesis, not a reproduction of PCME++. Input = V1 (clean, aug1). Local slots: cross-image pair BCE on first-forward tokens with a caption relation and an unknown mask; no second-view local term. Text-DNA: pair BCE with the same relation, own caption positive.",
         "Slot 0 NT-Xent, aug1 EMA writes and every other term unchanged. The relation is a noisy pseudo-label from training captions and uses the same caption vocabulary as the semantic endpoints, so a gain there is caption-defined, not independent visual truth. Not a reproduction of PCME++. Final BIOG, validation queries -> full opt_train DB, existing scorers; AP at hash 0.", ""]
    out, complete = {}, True; counts = {a: [0, 0] for a in ARMS}
    for g in GROUPS:
        L += [f"## {g}", ""]; rows = {}; out[g] = {}
        for arm in ARMS:
            S.ARM = arm; S.TAG = TAG[arm]; r = S.cell(g); rows[arm] = r; out[g][arm] = r
            if r["missing"]:
                L += [f"{arm} INCOMPLETE (not a performance result) — {'; '.join(r['missing'])}", ""]; complete = False
            else:
                counts[arm][0] += bool(r["gate"]); counts[arm][1] += bool(r["advance_eligible"])
        v1 = _read_other(g, os.path.join(V1D, "out"), "V1C"); good = {a: r for a, r in rows.items() if not r["missing"]}
        if good:
            c = next(iter(good.values()))["c"]; cc = next(iter(good.values()))["coll_c"]; pcur = next(iter(good.values()))["prob_c"]["P(coll | no shared label)"]
            hdr = ["reading", "CURRENT"] + (["V1"] if v1 else []) + list(good)
            L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
            col = lambda fn: [fn(c)] + ([fn(v1)] if v1 else []) + [fn(r["d"]) for r in good.values()]
            L.append("| mAP@R | " + " | ".join(f"{fn:.4f}" for fn in col(lambda x: x["mAP"])) + " |"); L.append("| U/N BIOG | " + " | ".join(f"{fn:.4f}" for fn in col(lambda x: x["UB"])) + " |"); L.append("| U/N tuple | " + " | ".join(f"{fn:.4f}" for fn in col(lambda x: x["UK"])) + " |")
            L.append("| pair | " + " | ".join(f"{fn:.3e}" for fn in col(lambda x: x["pair"])) + " |"); L.append("| S4 | " + " | ".join(f"{fn:.4f}" for fn in col(lambda x: x["S4"])) + " |")
            for key, name in (("own", "own lift"), ("dec", "codon AP"), ("p1", "near P(share given d = 1)")):
                L.append(f"| {name} ({' / '.join(AXN)}) | " + " | ".join(f3(fn) for fn in col(lambda x: x[key])) + " |")
            L.append("")
            for arm, r in good.items():
                L += [f"**{arm} vs CURRENT.** mAP {r['d']['mAP'] - c['mAP']:+.4f}; U/N {r['d']['UB'] - c['UB']:+.4f}; pair {r['d']['pair'] / c['pair'] - 1:+.1%}; P(collision given no shared label) {pcur:.3e} -> {r['prob_d']['P(coll | no shared label)']:.3e} ({r['prob_d']['P(coll | no shared label)'] / pcur - 1:+.1%}); largest bucket {cc['largest_bucket']} -> {r['coll_d']['largest_bucket']}; S4 {r['d']['S4'] - c['S4']:+.4f}; own rel {pc(r['own_rel'])}; AP {f4(r['dec_d'])}; near rel {pc(r['p1_rel'])}; validity {r['d']['valid']} / {r['d']['L']}.",
                      "screen: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}. advance: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["advance"].items()) + f" -> {'advance-eligible (a single-seed signal; not adoption)' if r['advance_eligible'] else 'not advance-eligible'}.", ""]
            for arm in good:
                rd = S.run_dir(TAG[arm][g]); st = S.jl(os.path.join(rd, "pcm_stats.json")) if rd else None
                if st:
                    last = st["per_epoch"][str(S.EPOCHS[g])]; skipped = sum(v["skipped"] for e in st["per_epoch"].values() for p in e.values() for v in p.values())
                    L += [f"{arm} last-epoch support (path axis: known share, rows without a positive; variance std, clamp share): " + "; ".join(f"{pth} {AXN[int(m) - 1]} {v['known_share']:.2f}, {v['no_pos_row_share']:.2f}" + (f"; s std {v['s_std']:.4f}, clamp {v['clamp']:.4f}" if arm == "PCM1" else "") for pth in ("local", "text") for m, v in sorted(last[pth].items())) + f". Skipped terms over the run: {skipped}. Gradient ratio new / old on the first batch: {st.get('grad_ratio')}.", ""]
            if len(good) == 2:
                a, b = good["PCM0"]["d"], good["PCM1"]["d"]; L += [f"**PCM1 − PCM0 (head and VIB together; the shift b absorbs any common variance, so this tests per-sample CSD offsets, not calibrated absolute uncertainty).** mAP {b['mAP'] - a['mAP']:+.4f}; U/N {b['UB'] - a['UB']:+.4f}; pair {b['pair'] / a['pair'] - 1:+.1%}; S4 {b['S4'] - a['S4']:+.4f}; AP {f4(np.array(b['dec']) - np.array(a['dec']))}.", ""]
    L.append("Seed-42 screen: " + ("; ".join(f"{a} {counts[a][0]} / 3 pass, advance-eligible {counts[a][1]} / 3" for a in ARMS)) + ("." if complete else "; INCOMPLETE on at least one cell.") + " One seed, no significance claim; any pass stays provisional.")
    L += ["", "Reading limits: a miss means this setting missed the guards; it does not reject the two hypotheses, and it says nothing about other relation designs. A pass does not isolate a cause: input, relation, removal of the local second-view term and the loss form all changed together between CURRENT and PCM0. PCM1 − PCM0 is the head and VIB together. Better soft matching alone is not success: final deterministic BIOG must improve. The whole augmentation problem is not solved by this design: global clean <-> aug1 and aug1 EMA writes remain. Nothing starts automatically from this result."]
    open(os.path.join(HERE, "SUMMARY_PCM.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_pcm.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
