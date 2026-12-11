"""PDS summary (2026-11-07; PREREGISTRATION.md here; reuses stagePCM/summarize_pcm.py and stageV1/summarize_v1.py by import so the screen, identity and completeness code stays one copy).
  summarize_pds.py --check-smoke   four smokes: path / args / finite / compact, first-batch inputs (PPD clean, soft arms aug0, each the other's control), plan gradient, soft branch, PPD statistics, heads, gradient ratios -> out/smoke_ok.json
  summarize_pds.py --check-cells   exact recipe / epoch / finite / cell-exit checks of the 12 cells, plus PPD pcm_stats completeness
  summarize_pds.py                 CURRENT, PCM1, PFK, existing CURRENT + Plan Detach (NUS, Flickr only), PPD, SVPD, STPD, SBPD on final BIOG, per dataset. Exit 0 = complete, 1 = incomplete.
Screen and advance vs CURRENT are the existing ones (one seed: a screen, not adoption). Decoding AP at PYTHONHASHSEED 0 on every arm; PCM1 and PFK values come from their stored summaries."""
import glob, importlib.util, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PCMD = os.path.join(TD, "stagePCM"); PFKD = os.path.join(TD, "stagePFK")
s = importlib.util.spec_from_file_location("summarize_pcm", os.path.join(PCMD, "summarize_pcm.py")); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)
S = P.S; OUT = os.path.join(HERE, "out"); RR = "/data/yschoi/gdna_fixedh_route/pds/result"; GROUPS = S.GROUPS; AXN = S.AXN; ARMS = ("PPD", "SVPD", "STPD", "SBPD"); SOFT = ARMS[1:]
TAG = {a: {"coco_T10W15": f"td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus_base": f"td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr25k_base": f"td1_flickr_V6fK64apG0PS{a}_N9_s42"} for a in ARMS}
SMK = {a: f"td1_flickr_V6fK64apG0PS{a}SMK_s42" for a in ARMS}
PDF = {"routing_plan_detach_pool": "True"}; SVF = {"cibhash_local_target": "axis_soft", "cibhash_local_target_tau": "0.1"}; STF = {"text_hash_ntxent_target": "axis_soft", "text_hash_ntxent_target_tau": "0.1"}
FLAGS = {"PPD": PDF, "SVPD": {**PDF, **SVF}, "STPD": {**PDF, **STF}, "SBPD": {**PDF, **SVF, **STF}}
S.OUT, S.RR = OUT, RR
_ORIG_ARGS_BAD = S.args_bad; CUR = {"arm": None}


def args_bad_arm(a, p, allowed, only_new):
    """The parent check, after this arm's pre-registered differences are verified at their exact values and then set back to the parent's. A flag of another arm stays refused by the parent check."""
    a = dict(a); bad = {}
    for k, v in FLAGS[CUR["arm"]].items():
        if a.get(k) != v:
            bad[k] = (v, a.get(k))
        if k in p:
            a[k] = p[k]
        elif k in only_new:
            a[k] = only_new[k]
        else:
            a.pop(k, None)
    bad.update(_ORIG_ARGS_BAD(a, p, allowed, only_new))
    return bad


S.args_bad = args_bad_arm


def val_calls():
    """Text-path criterion calls in a Flickr smoke's validation-loss passes: one per validation batch, one pass per epoch, two epochs (SMOKE_REPAIR_20261107.md)."""
    return math.ceil(json.load(open(os.path.join(PCMD, "relation", "pcm_rel_flickr25k.json")))["val_rows"] / 64) * 2


def path_check(arm, t):
    """Plan: the pooling reads no plan gradient while the plan itself keeps one. Soft: the visual target each call received and the caption-centring calls per visual call."""
    p = S.jl(os.path.join(OUT, "smoke_probe", t + ".path.json")) or {}; pl = p.get("plan", [])
    chk = {"path probe: 2 plan records": len(pl) == 2, "path probe: model flag on": bool(pl) and all(x["flag"] for x in pl), "path probe: plan and tokens keep gradient": bool(pl) and all(x["plan_requires_grad"] and x["tokens_requires_grad"] for x in pl),
           "path probe: pooled local tokens read no plan gradient": bool(pl) and all(x["grad_norm"] in (None, 0.0) for x in pl)}
    if arm != "PPD":
        sv, st = arm in ("SVPD", "SBPD"), arm in ("STPD", "SBPD"); n = p.get("local_calls", 0)
        chk.update({f"path probe: visual NT-Xent called on every train batch ({P.SMOKE_BATCHES})": n == P.SMOKE_BATCHES, "path probe: visual target as registered": p.get("local_targets") == ["axis_soft" if sv else "instance"], "path probe: visual tau seen": p.get("local_taus") == [0.1 if sv else 0.2],
                    "path probe: text target as registered": p.get("text_target") == ("axis_soft" if st else "instance") and abs(float(p.get("text_tau") or 0) - (0.1 if st else 0.2)) < 1e-9,
                    "path probe: soft branches ran on every batch (the text path also runs in the validation-loss passes)": p.get("centred_calls") == n * (int(sv) + int(st)) + (val_calls() if st else 0) and n > 0})
        sh = p.get("first_self_share") or []
        chk["path probe: first target is soft (4 axes, every self share in (1 / B, 1), at least one < .95)"] = len(sh) == 4 and all(1 / 64 < x < 1 for x in sh) and min(sh) < .95
        print(f"{arm} first target self share per axis: {sh}; shape {p.get('first_shape')}")
    return chk


def check_smoke():
    g = "flickr25k_base"; p = S.args_of(S.parent_dir(g)); ok = True; res = {}; probes = {}
    for name in ARMS:
        t = SMK[name]; CUR["arm"] = name; expect = "clean" if name == "PPD" else "aug0"
        d = S.run_dir(t); other = glob.glob(f"/home/yschoi/gdna_textdiag/result/*_{t}+*") + glob.glob(f"{S.RES}/*_{t}+*")
        chk = {"one run dir on the /data route": bool(d) and d.startswith(RR + "/"), "no run dir on /home": not other, "cell rc 0": S.cell_rc0(t)}
        if d:
            a = S.args_of(d); bad = S.args_bad(a, p, S.PATHS | {"stop_after_epoch", "eval_every"}, S.ONLY_NEW[g]); rows = S.log_rows(d); sz = os.path.getsize(os.path.join(d, "model_state_dict.pth")) / 1048576
            chk.update({"args equal the parent except tag, paths, stop_after_epoch 1, eval_every 1 and this arm's flags": not bad and a.get("stop_after_epoch") == "1" and a.get("eval_every") == "1",
                        "2 log rows": len(rows) == 2, "train finite": S.train_finite(rows), "eval finite on both rows": bool(rows) and all(S.fin(r.get("eval_mAP")) and S.fin(r.get("eval_mAP_at_R")) for r in rows), "compact final (< 100 MiB)": sz < 100})
            if bad:
                print(f"{name} args mismatches: {bad}")
            if name == "PPD":
                sc, st = P.stats_check(d, 70, 1, name); chk.update(sc)
                en = S.jl(os.path.join(d, "pcm_entry.json")) or {}; chk["entry record: mode p1, bound"] = en.get("mode") == "p1" and en.get("bound") is True
                hp = os.path.join(d, "pcm_heads.pth"); chk["p1 heads saved"] = os.path.exists(hp)
                if os.path.exists(hp):
                    import torch
                    sd = torch.load(hp, map_location="cpu"); moved = [float(v.abs().max()) for k, v in sd.items() if k.endswith(".weight")]
                    chk["p1 head weights moved from their zero init"] = len(moved) == 12 and all(x > 0 for x in moved)
                if st:
                    gr = st.get("grad_ratio", {}); chk["gradient ratio new / old within [.1, 10] on both paths (a size check, not a tuning step)"] = all(k in gr and .1 <= gr[k]["ratio"] <= 10 for k in ("local", "text")); print(f"PPD gradient ratios: {gr}")
        probes[name] = S.jl(os.path.join(OUT, "smoke_probe", t + ".json")) or {}
        chk["probe output present, expectation matches"] = probes[name].get("expect") == expect
        chk.update(path_check(name, t))
        print(f"{name}: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in chk.items())); ok = ok and all(chk.values()); res[name] = chk
    pj = {}
    for name in SOFT:                                     # "V1" = PPD (clean first), "control" = this soft arm (aug0 first)
        j = S.probe_judge(probes["PPD"], probes[name], P.SMOKE_BATCHES); pj[name] = j
        print(f"input check against {name}: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in j.items())); ok = ok and all(j.values())
    json.dump({"pass": ok, "runs": res, "input_check": pj}, open(os.path.join(OUT, "smoke_check.json"), "w"), indent=1)
    if ok:
        json.dump({"pass": True, "input_check": pj}, open(os.path.join(OUT, "smoke_ok.json"), "w"), indent=1)
    return ok


def flags_ok(a, arm):
    return all(a.get(k) == v for k, v in FLAGS[arm].items()) and a.get("routing_space", "adapted") == "adapted" and a.get("routing_key_source") == "packed_residual"


def check_cells():
    ok = True
    for arm in ARMS:
        S.TAG = TAG[arm]; CUR["arm"] = arm
        ok = S.check_cells() and ok
        for g in GROUPS:
            d = S.run_dir(TAG[arm][g])
            if d and not flags_ok(S.args_of(d), arm):
                print(f"{arm} {g}: the registered flags are not in args"); ok = False
            if d and arm == "PPD":
                sc, _ = P.stats_check(d, P.STEPS[g], S.EPOCHS[g], f"{arm} {g}"); print("; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in sc.items())); ok = ok and all(sc.values())
    return ok


def main():
    if "--check-smoke" in sys.argv:
        sys.exit(0 if check_smoke() else 1)
    if "--check-cells" in sys.argv:
        sys.exit(0 if check_cells() else 1)
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); f4 = lambda v: " / ".join(f"{x:+.4f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v)
    pcm1 = json.load(open(os.path.join(PCMD, "summary_pcm.json"))); pfk = json.load(open(os.path.join(PFKD, "summary_pfk.json")))
    L = ["# PDS — Plan Detach added to Pair BCE + Uncertainty (PPD) and to soft NT-Xent on CURRENT (SVPD visual path, STPD text-DNA path, SBPD both), vs CURRENT (seed 42 screen)", "",
         "PPD = PCM1 + --routing_plan_detach_pool. SVPD = CURRENT + --routing_plan_detach_pool + --cibhash_local_target axis_soft --cibhash_local_target_tau 0.1. STPD = CURRENT + --routing_plan_detach_pool + --text_hash_ntxent_target axis_soft --text_hash_ntxent_target_tau 0.1. SBPD = both soft targets with Plan Detach.",
         "The soft visual target also replaces the dynamic temperature on the local slots. PD is the existing CURRENT + Plan Detach seed-42 run, scored here without training; it exists on NUS and Flickr only, so on COCO the soft target and Plan Detach cannot be separated.",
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
        good = {a: r for a, r in rows.items() if not r["missing"]}; p1 = pcm1[g]["PCM1"]["d"]; pf = pfk[g]["PFK"]["d"]; pdt = P._read_other(g, OUT, "PDT"); out[g]["PDT"] = pdt
        if good:
            c = next(iter(good.values()))["c"]; cc = next(iter(good.values()))["coll_c"]; pcur = next(iter(good.values()))["prob_c"]["P(coll | no shared label)"]
            hdr = ["reading", "CURRENT", "PCM1", "PFK"] + (["PD"] if pdt else []) + list(good); L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
            col = lambda fn: [fn(c), fn(p1), fn(pf)] + ([fn(pdt)] if pdt else []) + [fn(r["d"]) for r in good.values()]
            for key, name, form in (("mAP", "mAP@R", ".4f"), ("UB", "U/N BIOG", ".4f"), ("UK", "U/N tuple", ".4f"), ("pair", "pair", ".3e"), ("S4", "S4", ".4f")):
                L.append(f"| {name} | " + " | ".join(format(x, form) for x in col(lambda v: v[key])) + " |")
            for key, name in (("own", "own lift"), ("dec", "codon AP"), ("p1", "near P(share given d = 1)")):
                L.append(f"| {name} ({' / '.join(AXN)}) | " + " | ".join(f3(x) for x in col(lambda v: v[key])) + " |")
            L.append("")
            for arm, r in good.items():
                L += [f"**{arm} vs CURRENT.** mAP {r['d']['mAP'] - c['mAP']:+.4f}; U/N {r['d']['UB'] - c['UB']:+.4f}; pair {r['d']['pair'] / c['pair'] - 1:+.1%}; P(collision given no shared label) {pcur:.3e} -> {r['prob_d']['P(coll | no shared label)']:.3e} ({r['prob_d']['P(coll | no shared label)'] / pcur - 1:+.1%}); largest bucket {cc['largest_bucket']} -> {r['coll_d']['largest_bucket']}; S4 {r['d']['S4'] - c['S4']:+.4f}; own rel {pc(r['own_rel'])}; AP {f4(r['dec_d'])}; near rel {pc(r['p1_rel'])}; validity {r['d']['valid']} / {r['d']['L']}.",
                      "screen: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}. advance: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["advance"].items()) + f" -> {'advance-eligible' if r['advance_eligible'] else 'not advance-eligible'}.", ""]
            diffs = []
            if "PPD" in good:
                diffs += [("PPD", p1, "PPD − PCM1 (adding Plan Detach to Pair BCE + Uncertainty)"), ("PPD", pf, "PPD − PFK (two whole settings: trainable keys and caption path with Plan Detach, against the frozen routing setting)")]
            if pdt:
                diffs += [(a, pdt, f"{a} − PD (adding this soft target on top of the existing CURRENT + Plan Detach)") for a in SOFT if a in good]
            for arm, ref, name in diffs:
                b = good[arm]["d"]; own = [x / y - 1 for x, y in zip(b["own"], ref["own"])]; ap = [x - y for x, y in zip(b["dec"], ref["dec"])]
                L += [f"**{name}.** mAP {b['mAP'] - ref['mAP']:+.4f}; U/N {b['UB'] - ref['UB']:+.4f}; pair {b['pair'] / ref['pair'] - 1:+.1%}; S4 {b['S4'] - ref['S4']:+.4f}; own rel {pc(own)}; AP {f4(ap)}.", ""]
            if pdt:
                L += [f"**PD vs CURRENT (read-only comparator).** mAP {pdt['mAP'] - c['mAP']:+.4f}; U/N {pdt['UB'] - c['UB']:+.4f}; pair {pdt['pair'] / c['pair'] - 1:+.1%}; S4 {pdt['S4'] - c['S4']:+.4f}.", ""]
            rd = S.run_dir(TAG["PPD"][g]); st = S.jl(os.path.join(rd, "pcm_stats.json")) if rd else None
            if st:
                last = st["per_epoch"][str(S.EPOCHS[g])]; skipped = sum(v["skipped"] for e in st["per_epoch"].values() for q in e.values() for v in q.values())
                L += ["PPD last-epoch support (path axis: known share, rows without a positive, variance std): " + "; ".join(f"{pth} {AXN[int(m) - 1]} {v['known_share']:.2f}, {v['no_pos_row_share']:.2f}, {v.get('s_std', 0):.4f}" for pth in ("local", "text") for m, v in sorted(last[pth].items())) + f". Skipped terms over the run: {skipped}. Gradient ratio new / old on the first batch: {st.get('grad_ratio')}.", ""]
    L.append("Seed-42 screen: " + "; ".join(f"{a} {counts[a][0]} / 3 pass, advance-eligible {counts[a][1]} / 3" for a in ARMS) + ("." if complete else "; INCOMPLETE on at least one cell.") + " One seed, no significance claim; any pass stays provisional.")
    L += ["", "Reading limits: a miss means this setting missed the guards; it does not reject the two hypotheses, soft labels in general, or other soft-target temperatures. A pass does not isolate a cause: PPD changes input, relation, local second-view term, loss form and the plan's gradient together; a soft arm changes the target, the local dynamic temperature and the plan's gradient together. The differences are one seed, not interaction tests. The caption relation shares vocabulary with S4, own and AP, so mAP and P(collision given no shared label) are the readings that do not depend on it. Nothing starts automatically from this result."]
    open(os.path.join(HERE, "SUMMARY_PDS.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_pds.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
