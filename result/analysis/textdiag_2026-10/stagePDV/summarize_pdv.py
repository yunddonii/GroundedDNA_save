"""PDV summary (2026-11-06; PREREGISTRATION.md here; reuses stagePCM/summarize_pcm.py and stageV1/summarize_v1.py by import so the screen, identity and completeness code stays one copy).
  summarize_pdv.py --check-smoke   two smokes: path / args / finite / compact, first-batch inputs (PDV clean, CDV aug0, each the other's control), PDV statistics, heads, gradient ratios -> out/smoke_ok.json
  summarize_pdv.py --check-cells   exact recipe / epoch / finite / cell-exit checks of the 6 cells, plus PDV pcm_stats completeness
  summarize_pdv.py                 CURRENT, PCM1, PFK, CDV, PDV on final BIOG, per dataset. Exit 0 = complete, 1 = incomplete.
Screen and advance vs CURRENT are the existing ones (one seed: a screen, not adoption). Decoding AP at PYTHONHASHSEED 0 on every arm; PCM1 and PFK values come from their stored summaries."""
import glob, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PCMD = os.path.join(TD, "stagePCM"); PFKD = os.path.join(TD, "stagePFK")
s = importlib.util.spec_from_file_location("summarize_pcm", os.path.join(PCMD, "summarize_pcm.py")); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)
S = P.S; OUT = os.path.join(HERE, "out"); RR = "/data/yschoi/gdna_fixedh_route/pdv/result"; GROUPS = S.GROUPS; AXN = S.AXN; ARMS = ("CDV", "PDV")
TAG = {a: {"coco_T10W15": f"td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus_base": f"td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr25k_base": f"td1_flickr_V6fK64apG0PS{a}_N9_s42"} for a in ARMS}
TS, TC = "td1_flickr_V6fK64apG0PSPDVSMK_s42", "td1_flickr_V6fK64apG0PSCDVSMK_s42"
S.OUT, S.RR = OUT, RR
_ORIG_ARGS_BAD = S.args_bad


def args_bad_dense(a, p, allowed, only_new):
    """The parent check, after the two pre-registered differences are verified at their exact values and then set back to the parent's."""
    a = dict(a); bad = {}
    for k, v in (("routing_key_source", "packed_dense"), ("patch_value_source", "dense")):
        if a.get(k) != v:
            bad[k] = (v, a.get(k))
        a[k] = p.get(k, only_new.get(k))
    bad.update(_ORIG_ARGS_BAD(a, p, allowed, only_new))
    return bad


S.args_bad = args_bad_dense


def dense_flags(a):
    return a.get("routing_key_source") == "packed_dense" and a.get("patch_value_source") == "dense" and a.get("routing_space", "adapted") == "adapted"


def check_smoke():
    g = "flickr25k_base"; p = S.args_of(S.parent_dir(g)); ok = True; res = {}; probes = {}
    for t, name, expect in ((TS, "PDV", "clean"), (TC, "CDV", "aug0")):
        d = S.run_dir(t); other = glob.glob(f"/home/yschoi/gdna_textdiag/result/*_{t}+*") + glob.glob(f"{S.RES}/*_{t}+*")
        chk = {"one run dir on the /data route": bool(d) and d.startswith(RR + "/"), "no run dir on /home": not other, "cell rc 0": S.cell_rc0(t)}
        if d:
            a = S.args_of(d); bad = S.args_bad(a, p, S.PATHS | {"stop_after_epoch", "eval_every"}, S.ONLY_NEW[g]); rows = S.log_rows(d); sz = os.path.getsize(os.path.join(d, "model_state_dict.pth")) / 1048576
            chk.update({"args equal the parent except tag, paths, stop_after_epoch 1, eval_every 1, routing key and value source": not bad and a.get("stop_after_epoch") == "1" and a.get("eval_every") == "1", "packed_dense keys, dense values, adapted routing space in args": dense_flags(a),
                        "2 log rows": len(rows) == 2, "train finite": S.train_finite(rows), "eval finite on both rows": bool(rows) and all(S.fin(r.get("eval_mAP")) and S.fin(r.get("eval_mAP_at_R")) for r in rows), "compact final (< 100 MiB)": sz < 100})
            if bad:
                print(f"{name} args mismatches: {bad}")
            if name == "PDV":
                sc, st = P.stats_check(d, 70, 1, name); chk.update(sc)
                en = S.jl(os.path.join(d, "pcm_entry.json")) or {}; chk["entry record: mode p1, bound"] = en.get("mode") == "p1" and en.get("bound") is True
                hp = os.path.join(d, "pcm_heads.pth"); chk["p1 heads saved"] = os.path.exists(hp)
                if os.path.exists(hp):
                    import torch
                    sd = torch.load(hp, map_location="cpu"); moved = [float(v.abs().max()) for k, v in sd.items() if k.endswith(".weight")]
                    chk["p1 head weights moved from their zero init"] = len(moved) == 12 and all(x > 0 for x in moved)
                if st:
                    gr = st.get("grad_ratio", {}); chk["gradient ratio new / old within [.1, 10] on both paths (a size check, not a tuning step)"] = all(k in gr and .1 <= gr[k]["ratio"] <= 10 for k in ("local", "text")); print(f"PDV gradient ratios: {gr}")
        probes[name] = S.jl(os.path.join(OUT, "smoke_probe", t + ".json")) or {}
        chk["probe output present, expectation matches"] = probes[name].get("expect") == expect
        print(f"{name}: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in chk.items())); ok = ok and all(chk.values()); res[name] = chk
    pj = S.probe_judge(probes["PDV"], probes["CDV"], P.SMOKE_BATCHES)      # "V1" = PDV (clean first), "control" = CDV (aug0 first)
    print("input check: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in pj.items())); ok = ok and all(pj.values())
    json.dump({"pass": ok, "runs": res, "input_check": pj}, open(os.path.join(OUT, "smoke_check.json"), "w"), indent=1)
    if ok:
        json.dump({"pass": True, "input_check": pj}, open(os.path.join(OUT, "smoke_ok.json"), "w"), indent=1)
    return ok


def check_cells():
    ok = True
    for arm in ARMS:
        S.TAG = TAG[arm]
        ok = S.check_cells() and ok
        for g in GROUPS:
            d = S.run_dir(TAG[arm][g])
            if d and not dense_flags(S.args_of(d)):
                print(f"{arm} {g}: keys and values are not the dense half under adapted routing"); ok = False
            if d and arm == "PDV":
                sc, _ = P.stats_check(d, P.STEPS[g], S.EPOCHS[g], f"{arm} {g}"); print("; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in sc.items())); ok = ok and all(sc.values())
    return ok


def main():
    if "--check-smoke" in sys.argv:
        sys.exit(0 if check_smoke() else 1)
    if "--check-cells" in sys.argv:
        sys.exit(0 if check_cells() else 1)
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); f4 = lambda v: " / ".join(f"{x:+.4f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v)
    pcm1 = json.load(open(os.path.join(PCMD, "summary_pcm.json"))); pfk = json.load(open(os.path.join(PFKD, "summary_pfk.json")))
    L = ["# PDV — Dense Slot Values added to CURRENT (CDV) and to Pair BCE + Uncertainty (PDV), vs CURRENT (seed 42 screen)", "",
         "CDV = CURRENT + --routing_key_source packed_dense --patch_value_source dense. PDV = PCM1 + the same flags. Keys = values = visual_adapter(dense half). Caption routing stays whitening -> text adapter -> router; epsilons and routing space as CURRENT, so the teacher plan stays trainable.",
         "Final BIOG, validation queries -> full opt_train DB, existing scorers; AP at hash 0. PCM1 and PFK are their stored summaries.", ""]
    out, complete = {}, True; counts = {a: [0, 0] for a in ARMS}
    for g in GROUPS:
        L += [f"## {g}", ""]; rows = {}; out[g] = {}
        for arm in ARMS:
            S.ARM = arm; S.TAG = TAG[arm]; r = S.cell(g); rows[arm] = r; out[g][arm] = r
            if r["missing"]:
                L += [f"{arm} INCOMPLETE (not a performance result) — {'; '.join(r['missing'])}", ""]; complete = False
            else:
                counts[arm][0] += bool(r["gate"]); counts[arm][1] += bool(r["advance_eligible"])
        good = {a: r for a, r in rows.items() if not r["missing"]}; p1 = pcm1[g]["PCM1"]["d"]; pf = pfk[g]["PFK"]["d"]
        if good:
            c = next(iter(good.values()))["c"]; cc = next(iter(good.values()))["coll_c"]; pcur = next(iter(good.values()))["prob_c"]["P(coll | no shared label)"]
            hdr = ["reading", "CURRENT", "PCM1", "PFK"] + list(good); L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
            col = lambda fn: [fn(c), fn(p1), fn(pf)] + [fn(r["d"]) for r in good.values()]
            for key, name, form in (("mAP", "mAP@R", ".4f"), ("UB", "U/N BIOG", ".4f"), ("UK", "U/N tuple", ".4f"), ("pair", "pair", ".3e"), ("S4", "S4", ".4f")):
                L.append(f"| {name} | " + " | ".join(format(x, form) for x in col(lambda v: v[key])) + " |")
            for key, name in (("own", "own lift"), ("dec", "codon AP"), ("p1", "near P(share given d = 1)")):
                L.append(f"| {name} ({' / '.join(AXN)}) | " + " | ".join(f3(x) for x in col(lambda v: v[key])) + " |")
            L.append("")
            for arm, r in good.items():
                L += [f"**{arm} vs CURRENT.** mAP {r['d']['mAP'] - c['mAP']:+.4f}; U/N {r['d']['UB'] - c['UB']:+.4f}; pair {r['d']['pair'] / c['pair'] - 1:+.1%}; P(collision given no shared label) {pcur:.3e} -> {r['prob_d']['P(coll | no shared label)']:.3e} ({r['prob_d']['P(coll | no shared label)'] / pcur - 1:+.1%}); largest bucket {cc['largest_bucket']} -> {r['coll_d']['largest_bucket']}; S4 {r['d']['S4'] - c['S4']:+.4f}; own rel {pc(r['own_rel'])}; AP {f4(r['dec_d'])}; near rel {pc(r['p1_rel'])}; validity {r['d']['valid']} / {r['d']['L']}.",
                      "screen: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}. advance: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["advance"].items()) + f" -> {'advance-eligible' if r['advance_eligible'] else 'not advance-eligible'}.", ""]
            if "PDV" in good:
                b = good["PDV"]["d"]
                for ref, name in ((p1, "PDV − PCM1 (adding Dense Slot Values to Pair BCE + Uncertainty)"), (pf, "PDV − PFK (dense keys and values through the adapter, trainable teacher, instead of the frozen routing setting)")):
                    own = [x / y - 1 for x, y in zip(b["own"], ref["own"])]; ap = [x - y for x, y in zip(b["dec"], ref["dec"])]
                    L += [f"**{name}.** mAP {b['mAP'] - ref['mAP']:+.4f}; U/N {b['UB'] - ref['UB']:+.4f}; pair {b['pair'] / ref['pair'] - 1:+.1%}; S4 {b['S4'] - ref['S4']:+.4f}; own rel {pc(own)}; AP {f4(ap)}.", ""]
            rd = S.run_dir(TAG["PDV"][g]); st = S.jl(os.path.join(rd, "pcm_stats.json")) if rd else None
            if st:
                last = st["per_epoch"][str(S.EPOCHS[g])]; skipped = sum(v["skipped"] for e in st["per_epoch"].values() for q in e.values() for v in q.values())
                L += ["PDV last-epoch support (path axis: known share, rows without a positive, variance std): " + "; ".join(f"{pth} {AXN[int(m) - 1]} {v['known_share']:.2f}, {v['no_pos_row_share']:.2f}, {v.get('s_std', 0):.4f}" for pth in ("local", "text") for m, v in sorted(last[pth].items())) + f". Skipped terms over the run: {skipped}. Gradient ratio new / old on the first batch: {st.get('grad_ratio')}.", ""]
    L.append("Seed-42 screen: " + "; ".join(f"{a} {counts[a][0]} / 3 pass, advance-eligible {counts[a][1]} / 3" for a in ARMS) + ("." if complete else "; INCOMPLETE on at least one cell.") + " One seed, no significance claim; any pass stays provisional.")
    L += ["", "Reading limits: a miss means this setting missed the guards; it does not reject the two hypotheses or other dense or relation designs. A pass does not isolate a cause: PDV changes input, relation, local second-view term, loss form, key source and value source together. PDV − PCM1, PDV − PFK and CDV − CURRENT are one seed, not an interaction test. Nothing starts automatically from this result."]
    open(os.path.join(HERE, "SUMMARY_PDV.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_pdv.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
