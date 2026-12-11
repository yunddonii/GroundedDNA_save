"""SVT summary (2026-11-07; PREREGISTRATION.md here; reuses stagePCM/summarize_pcm.py and stageV1/summarize_v1.py by import so the screen, identity and completeness code stays one copy).
  summarize_svt.py --check-smoke   two smokes: path / args / finite / compact, first-batch inputs, Plan Detach off with a plan gradient, target and temperature inputs per visual call -> out/smoke_ok.json
  summarize_svt.py --check-cells   exact recipe / epoch / finite / cell-exit checks of the 6 cells
  summarize_svt.py                 CURRENT, PD (NUS, Flickr only), SVPD, SV, NDT on final BIOG, per dataset, with the pre-registered separating reading. Exit 0 = complete, 1 = incomplete.
Screen and advance vs CURRENT are the existing ones (one seed: a screen, not adoption). Decoding AP at PYTHONHASHSEED 0 on every arm; SVPD and PD values come from stagePDS."""
import glob, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PCMD = os.path.join(TD, "stagePCM"); PDSD = os.path.join(TD, "stagePDS")
s = importlib.util.spec_from_file_location("summarize_pcm", os.path.join(PCMD, "summarize_pcm.py")); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)
S = P.S; OUT = os.path.join(HERE, "out"); RR = "/data/yschoi/gdna_fixedh_route/svt/result"; PDS_RR = "/data/yschoi/gdna_fixedh_route/pds/result"; GROUPS = S.GROUPS; AXN = S.AXN; ARMS = ("SV", "NDT")
TAG = {a: {"coco_T10W15": f"td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus_base": f"td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr25k_base": f"td1_flickr_V6fK64apG0PS{a}_N9_s42"} for a in ARMS}
SMK = {a: f"td1_flickr_V6fK64apG0PS{a}SMK_s42" for a in ARMS}
TAG_SVPD = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15SVPD_N44_s42", "nus_base": "td1_nus_V6fK64apG0PSSVPD_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PSSVPD_N9_s42"}
FLAGS = {"SV": {"cibhash_local_target": "axis_soft", "cibhash_local_target_tau": "0.1"}, "NDT": {"cibhash_dynamic_tau": "False"}}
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


def path_check(arm, t):
    """Plan: Plan Detach off, the pooled tokens read a plan gradient. Loss: what each visual call received, split by grad mode, so a validation-pass call cannot hide in a sum."""
    p = S.jl(os.path.join(OUT, "smoke_probe", t + ".path.json")) or {}; pl = p.get("plan", []); n = P.SMOKE_BATCHES; sv = arm == "SV"
    chk = {"path probe: 2 plan records": len(pl) == 2, "path probe: Plan Detach off": bool(pl) and not any(x["flag"] for x in pl), "path probe: plan and tokens keep gradient": bool(pl) and all(x["plan_requires_grad"] and x["tokens_requires_grad"] for x in pl),
           "path probe: pooled local tokens read a plan gradient": bool(pl) and all((x["grad_norm"] or 0.0) > 0.0 for x in pl),
           f"path probe: visual NT-Xent on every train batch ({n}), none without grad": p.get("local_calls") == {"grad": n, "nograd": 0},
           "path probe: visual target as registered": p.get("local_targets") == ["axis_soft" if sv else "instance"], "path probe: target temperature seen": p.get("local_taus") == [0.1 if sv else 0.2],
           "path probe: slot 0 static (skip_global on every call)": p.get("skip_global") == [True], "path probe: dynamic inputs (SV passed and unused, NDT absent)": p.get("use_dyn") == [sv], "path probe: alpha seen": p.get("alpha") == [0.3 if sv else 0.0],
           "path probe: text-DNA target stays instance": p.get("text_target") == "instance" and abs(float(p.get("text_tau") or 0) - 0.2) < 1e-9,
           "path probe: caption-centring calls (SV one per train batch, none without grad; NDT none)": p.get("centred_calls") == {"grad": n if sv else 0, "nograd": 0}}
    if sv:
        sh = p.get("first_self_share") or []
        chk["path probe: first target is soft (4 axes, every self share in (1 / B, 1), at least one < .95)"] = len(sh) == 4 and all(1 / 64 < x < 1 for x in sh) and min(sh) < .95
        print(f"{arm} first target self share per axis: {sh}; shape {p.get('first_shape')}")
    print(f"{arm} plan records: {pl}")
    return chk


def input_judge(p, n):
    """First forward aug0, second aug1, as CURRENT. A view equality that cannot fail is excluded: each view is also checked unequal to the others."""
    chk = {}; f = p.get("first_batch", {}).get("forwards", [])
    chk["exactly 2 forwards on the first train batch"] = len(f) == 2
    if len(f) == 2:
        both = lambda x, view: x["eq"][view]["tokens"] and x["eq"][view]["global"]
        none = lambda x, view: not x["eq"][view]["tokens"] and not x["eq"][view]["global"]
        chk.update({"forward 1 == aug0": both(f[0], "aug0"), "forward 1 != clean, != aug1": none(f[0], "clean") and none(f[0], "aug1"), "forward 2 == aug1": both(f[1], "aug1"), "forward 2 != clean, != aug0": none(f[1], "clean") and none(f[1], "aug0")})
    rows = p.get("first_batch", {}).get("rows_clean_ne_aug0", {}); rv = p.get("revive_step_before_f1_f2_and_next_batch", [])
    chk.update({"clean differs from aug0 in >= 1 row": rows.get("tokens", 0) >= 1 and rows.get("global", 0) >= 1, "every train batch has exactly 2 forwards": p.get("forwards_per_batch_set") == [2], f"train batches {n}, forwards {2 * n}": p.get("train_batches") == n and p.get("train_forwards") == 2 * n,
                "probe left the RNG states unchanged": p.get("rng_unchanged_by_probe") is True, "EMA forward counter +1 per forward on the first batch": len(rv) == 3 and None not in rv and rv[1] - rv[0] == 1 and rv[2] - rv[1] == 1})
    return chk


def check_smoke():
    g = "flickr25k_base"; p = S.args_of(S.parent_dir(g)); ok = True; res = {}; probes = {}
    for name in ARMS:
        t = SMK[name]; CUR["arm"] = name
        d = S.run_dir(t); other = glob.glob(f"/home/yschoi/gdna_textdiag/result/*_{t}+*") + glob.glob(f"{S.RES}/*_{t}+*")
        chk = {"one run dir on the /data route": bool(d) and d.startswith(RR + "/"), "no run dir on /home": not other, "cell rc 0": S.cell_rc0(t)}
        if d:
            a = S.args_of(d); bad = S.args_bad(a, p, S.PATHS | {"stop_after_epoch", "eval_every"}, S.ONLY_NEW[g]); rows = S.log_rows(d); sz = os.path.getsize(os.path.join(d, "model_state_dict.pth")) / 1048576
            chk.update({"args equal the parent except tag, paths, stop_after_epoch 1, eval_every 1 and this arm's change": not bad and a.get("stop_after_epoch") == "1" and a.get("eval_every") == "1",
                        "2 log rows": len(rows) == 2, "train finite": S.train_finite(rows), "eval finite on both rows": bool(rows) and all(S.fin(r.get("eval_mAP")) and S.fin(r.get("eval_mAP_at_R")) for r in rows), "compact final (< 100 MiB)": sz < 100})
            if bad:
                print(f"{name} args mismatches: {bad}")
        probes[name] = S.jl(os.path.join(OUT, "smoke_probe", t + ".json")) or {}
        chk["probe output present, expectation aug0"] = probes[name].get("expect") == "aug0"
        chk.update(path_check(name, t)); chk.update({f"input: {k}": v for k, v in input_judge(probes[name], P.SMOKE_BATCHES).items()})
        print(f"{name}: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in chk.items())); ok = ok and all(chk.values()); res[name] = chk
    fv, fn = probes["SV"].get("first_batch", {}).get("fingerprints"), probes["NDT"].get("first_batch", {}).get("fingerprints")
    pj = {"same first-batch input fingerprints in SV and NDT": bool(fv) and fv == fn, "same eval forward count": probes["SV"].get("eval_forwards") == probes["NDT"].get("eval_forwards")}
    print("between arms: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in pj.items())); ok = ok and all(pj.values())
    json.dump({"pass": ok, "runs": res, "between_arms": pj}, open(os.path.join(OUT, "smoke_check.json"), "w"), indent=1)
    if ok:
        json.dump({"pass": True, "between_arms": pj}, open(os.path.join(OUT, "smoke_ok.json"), "w"), indent=1)
    return ok


def flags_ok(a, arm):
    return all(a.get(k) == v for k, v in FLAGS[arm].items()) and a.get("routing_plan_detach_pool") == "False" and a.get("routing_space", "adapted") == "adapted" and a.get("routing_key_source") == "packed_residual"


def check_cells():
    ok = True
    for arm in ARMS:
        S.TAG = TAG[arm]; CUR["arm"] = arm
        ok = S.check_cells() and ok
        for g in GROUPS:
            d = S.run_dir(TAG[arm][g])
            if d and not flags_ok(S.args_of(d), arm):
                print(f"{arm} {g}: the registered flags are not in args"); ok = False
    return ok


def share(c, nd, sv):
    """Fraction of SV's drop that NDT alone gives; same rows and scorers on all three values. None when SV did not drop."""
    return None if sv >= c else (c - nd) / (c - sv)


def share_text(x):
    if x is None:
        return "SV did not drop, nothing to separate"
    if x >= .5:
        return f"{x:.2f} (static temperature alone gives at least half)"
    return f"{x:.2f} (target step gives the larger part)" if x > 0 else f"{x:.2f} (static temperature alone does not lower it)"


def final_map(d):
    try:
        return float(S.log_rows(d)[-1]["eval_mAP_at_R"])
    except (FileNotFoundError, KeyError, IndexError, TypeError, ValueError):
        return None


def main():
    if "--check-smoke" in sys.argv:
        sys.exit(0 if check_smoke() else 1)
    if "--check-cells" in sys.argv:
        sys.exit(0 if check_cells() else 1)
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); f4 = lambda v: " / ".join(f"{x:+.4f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v); PK = "P(coll | no shared label)"
    pds = json.load(open(os.path.join(PDSD, "summary_pds.json")))
    L = ["# SVT — soft visual target without Plan Detach (SV) and CURRENT with the local dynamic temperature off (NDT), vs CURRENT (seed 42 screen)", "",
         "SV = CURRENT + --cibhash_local_target axis_soft --cibhash_local_target_tau 0.1. NDT = CURRENT without --cibhash_dynamic_tau. Slot 0 is static in every arm (skip_global), so SV and NDT have the same temperature on every slot and differ only in the local target.",
         "SVPD = SV + Plan Detach, PD = CURRENT + Plan Detach: stored in stagePDS, not rescored; PD exists on NUS and Flickr only. Final BIOG, validation queries -> full opt_train DB, existing scorers; AP at hash 0.", ""]
    out, complete = {}, True; counts = {a: [0, 0] for a in ARMS}
    for g in GROUPS:
        L += [f"## {g}", ""]; rows = {}; out[g] = {}
        for arm in ARMS:
            S.ARM = arm; S.TAG = TAG[arm]; r = S.cell(g); rows[arm] = r; out[g][arm] = r
            if r["missing"]:
                L += [f"{arm} INCOMPLETE (not a performance result) — {'; '.join(r['missing'])}", ""]; complete = False
            else:
                counts[arm][0] += bool(r["gate"]); counts[arm][1] += bool(r["advance_eligible"])
        good = {a: r for a, r in rows.items() if not r["missing"]}; spd = pds[g]["SVPD"]; pdt = pds[g].get("PDT")
        if good:
            c = next(iter(good.values()))["c"]; cc = next(iter(good.values()))["coll_c"]; pcur = next(iter(good.values()))["prob_c"][PK]; ppd = None
            if pdt:
                ppd = S.probs(S.jl(os.path.join(PDSD, "out", "PDT", "collision", f"{g}_s42.json")))[PK]
            hdr = ["reading", "CURRENT"] + (["PD"] if pdt else []) + ["SVPD"] + list(good); L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
            col = lambda fn: [fn(c)] + ([fn(pdt)] if pdt else []) + [fn(spd["d"])] + [fn(r["d"]) for r in good.values()]
            for key, name, form in (("mAP", "mAP@R", ".4f"), ("UB", "U/N BIOG", ".4f"), ("UK", "U/N tuple", ".4f"), ("pair", "pair", ".3e"), ("S4", "S4", ".4f")):
                L.append(f"| {name} | " + " | ".join(format(x, form) for x in col(lambda v: v[key])) + " |")
            L.append("| P(collision given no shared label) | " + " | ".join(f"{x:.3e}" for x in [pcur] + ([ppd] if pdt else []) + [spd["prob_d"][PK]] + [r["prob_d"][PK] for r in good.values()]) + " |")
            for key, name in (("own", "own lift"), ("dec", "codon AP"), ("p1", "near P(share given d = 1)")):
                L.append(f"| {name} ({' / '.join(AXN)}) | " + " | ".join(f3(x) for x in col(lambda v: v[key])) + " |")
            L.append("")
            for arm, r in good.items():
                L += [f"**{arm} vs CURRENT.** mAP {r['d']['mAP'] - c['mAP']:+.4f}; U/N {r['d']['UB'] - c['UB']:+.4f}; pair {r['d']['pair'] / c['pair'] - 1:+.1%}; P(collision given no shared label) {pcur:.3e} -> {r['prob_d'][PK]:.3e} ({r['prob_d'][PK] / pcur - 1:+.1%}); largest bucket {cc['largest_bucket']} -> {r['coll_d']['largest_bucket']}; S4 {r['d']['S4'] - c['S4']:+.4f}; own rel {pc(r['own_rel'])}; AP {f4(r['dec_d'])}; near rel {pc(r['p1_rel'])}; validity {r['d']['valid']} / {r['d']['L']}.",
                      "screen: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}. advance: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["advance"].items()) + f" -> {'advance-eligible' if r['advance_eligible'] else 'not advance-eligible'}.", ""]

            def line(name, b, pb, a, pa):
                own = [x / y - 1 for x, y in zip(b["own"], a["own"])]; ap = [x - y for x, y in zip(b["dec"], a["dec"])]; near = [x / y - 1 for x, y in zip(b["p1"], a["p1"])]
                return [f"**{name}.** mAP {b['mAP'] - a['mAP']:+.4f}; U/N {b['UB'] - a['UB']:+.4f}; pair {b['pair'] / a['pair'] - 1:+.1%}; P(collision given no shared label) {pb / pa - 1:+.1%}; S4 {b['S4'] - a['S4']:+.4f}; own rel {pc(own)}; AP {f4(ap)}; near rel {pc(near)}.", ""]
            if "SV" in good and "NDT" in good:
                sv, nd = good["SV"], good["NDT"]
                L += line("SV − NDT (the target step: same temperature, instance -> soft target)", sv["d"], sv["prob_d"][PK], nd["d"], nd["prob_d"][PK])
                sp, sq = share(c["pair"], nd["d"]["pair"], sv["d"]["pair"]), share(pcur, nd["prob_d"][PK], sv["prob_d"][PK]); out[g]["share"] = {"pair": sp, "P_no_label": sq}
                L += [f"**Separating reading (pre-registered, descriptive).** Share of SV's drop that NDT alone gives: pair {share_text(sp)}; P(collision given no shared label) {share_text(sq)}.", ""]
            if "SV" in good:
                sv = good["SV"]
                L += line("SVPD − SV (adding Plan Detach to the soft visual target)", spd["d"], spd["prob_d"][PK], sv["d"], sv["prob_d"][PK])
            if pdt:
                L += [f"**PD vs CURRENT (stored).** mAP {pdt['mAP'] - c['mAP']:+.4f}; U/N {pdt['UB'] - c['UB']:+.4f}; pair {pdt['pair'] / c['pair'] - 1:+.1%}; P(collision given no shared label) {ppd / pcur - 1:+.1%}; S4 {pdt['S4'] - c['S4']:+.4f}.", ""]
            fm = {"CURRENT": final_map(S.parent_dir(g)), "SVPD": final_map(next(iter(glob.glob(os.path.join(PDS_RR, f"*_{TAG_SVPD[g]}{S.SUF}"))), None)), **{a: final_map(S.run_dir(TAG[a][g])) for a in good}}
            L += ["Trainer final mAP@R before bio projection: " + "; ".join(f"{k} {'n/a' if v is None else format(v, '.4f')}" for k, v in fm.items()) + ".", ""]; out[g]["trainer_map"] = fm
    L.append("Seed-42 screen: " + "; ".join(f"{a} {counts[a][0]} / 3 pass, advance-eligible {counts[a][1]} / 3" for a in ARMS) + ("." if complete else "; INCOMPLETE on at least one cell.") + " One seed, no significance claim; any pass stays provisional.")
    L += ["", "Reading limits: a miss means this setting missed the guards; it does not reject the hypotheses, soft labels in general, or other soft-target temperatures. The differences are one seed, not interaction tests, and run-to-run noise is not measured. The soft target shares vocabulary with S4, own and AP, so mAP and P(collision given no shared label) are the readings that do not depend on it. Train-Deploy Agreement, Slot Similarity and Slot CLIPScore are not scored here. Nothing starts automatically from this result."]
    open(os.path.join(HERE, "SUMMARY_SVT.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_svt.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
