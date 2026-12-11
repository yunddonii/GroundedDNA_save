"""SPT summary (2026-11-08; PREREGISTRATION.md here; reuses stagePCM/summarize_pcm.py and stageV1/summarize_v1.py by import so the screen, identity and completeness code stays one copy).
  summarize_spt.py --check-smoke   the smoke: path / args (against CURRENT and the SVPD smoke) / finite / compact, first-batch inputs, Plan Detach on with no plan gradient, inputs per visual call, overlay, counters, hand forms -> out/smoke_ok.json
  summarize_spt.py --check-cells   exact recipe / epoch / finite / cell-exit checks of the 3 cells, plus args equal to the SVPD cell and the entry record
  summarize_spt.py                 CURRENT, PD (NUS, Flickr only), SVPD, SV, NDT as stored, SPT on final BIOG, per dataset, with the pre-registered readings. Exit 0 = complete, 1 = incomplete.
Screen and advance vs CURRENT are the existing ones (one seed: a screen, not adoption). Decoding AP at PYTHONHASHSEED 0 on every arm."""
import glob, importlib.util, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PCMD = os.path.join(TD, "stagePCM"); PDSD = os.path.join(TD, "stagePDS"); SVTD = os.path.join(TD, "stageSVT")
s = importlib.util.spec_from_file_location("summarize_pcm", os.path.join(PCMD, "summarize_pcm.py")); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)
S = P.S; OUT = os.path.join(HERE, "out"); RR = "/data/yschoi/gdna_fixedh_route/spt/result"; PDS_RR = "/data/yschoi/gdna_fixedh_route/pds/result"; GROUPS = S.GROUPS; AXN = S.AXN; ARMS = ("SPT",)
TAG = {"SPT": {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15SPT_N44_s42", "nus_base": "td1_nus_V6fK64apG0PSSPT_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PSSPT_N9_s42"}}
SMK = "td1_flickr_V6fK64apG0PSSPTSMK_s42"; SMK_SVPD = "td1_flickr_V6fK64apG0PSSVPDSMK_s42"
TAG_SVPD = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15SVPD_N44_s42", "nus_base": "td1_nus_V6fK64apG0PSSVPD_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PSSVPD_N9_s42"}
FLAGS = {"routing_plan_detach_pool": "True", "cibhash_local_target": "axis_soft", "cibhash_local_target_tau": "0.1"}
OVL = os.path.join(HERE, "overlay", "loss_siglip2.py"); OVL_SHA = "0ea98af779977fad4879f2c1a5bbc6b45efaad7266d94b9ffcbbc79c1239ceb1"; SLOTS = 4
S.OUT, S.RR = OUT, RR
_ORIG_ARGS_BAD = S.args_bad


def args_bad_arm(a, p, allowed, only_new):
    """The parent check, after this arm's pre-registered differences are verified at their exact values and then set back to the parent's."""
    a = dict(a); bad = {}
    for k, v in FLAGS.items():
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


def args_diff(a, b, allowed):
    return {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if k not in allowed and a.get(k) != b.get(k)}


def svpd_dir(tag):
    m = glob.glob(os.path.join(PDS_RR, f"*_{tag}{S.SUF}"))
    return m[0] if len(m) == 1 else None


def entry_check(d, want_dyn):
    """The entry record of one run: the digest-pinned overlay ran, every local term used the dynamic form, the exact number of terms."""
    r = S.jl(os.path.join(d, "spt_entry.json")) if d else None
    return {"entry record present": r is not None, "entry record: overlay digest": bool(r) and r.get("overlay_sha256") == OVL_SHA, "entry record: loss module is the overlay": bool(r) and r.get("loss_file") == os.path.realpath(OVL),
            f"entry record: {want_dyn} dynamic local terms, 0 static": bool(r) and r.get("counts") == {"dyn": want_dyn, "static": 0}}


def hand_ok(h):
    """The returned value equals the dynamic hand form and is apart from the static one; tau varies inside the formula's range."""
    return abs(h["returned"] - h["dyn"]) < 1e-4 and abs(h["returned"] - h["static"]) > 1e-3 and .21 - 1e-6 <= h["tau_min"] < h["tau_max"] <= .39 + 1e-6


def path_check(t):
    """Plan: Plan Detach on, the pooled tokens read no plan gradient. Loss: what each visual call received, split by grad mode; the form that produced the returned value."""
    p = S.jl(os.path.join(OUT, "smoke_probe", t + ".path.json")) or {}; pl = p.get("plan", []); n = P.SMOKE_BATCHES; hd = p.get("hand", []); sh = p.get("first_self_share") or []
    chk = {"path probe: the loss module is the overlay": p.get("loss_file") == os.path.realpath(OVL), "path probe: 2 plan records": len(pl) == 2, "path probe: Plan Detach on": bool(pl) and all(x["flag"] for x in pl), "path probe: plan and tokens keep gradient": bool(pl) and all(x["plan_requires_grad"] and x["tokens_requires_grad"] for x in pl),
           "path probe: pooled local tokens read no plan gradient": bool(pl) and all((x["grad_norm"] or 0.0) == 0.0 for x in pl),
           f"path probe: visual NT-Xent on every train batch ({n}), none without grad": p.get("local_calls") == {"grad": n, "nograd": 0},
           "path probe: visual target axis_soft": p.get("local_targets") == ["axis_soft"], "path probe: target temperature .1": p.get("local_taus") == [0.1],
           "path probe: slot 0 static (skip_global on every call)": p.get("skip_global") == [True], "path probe: dynamic inputs on every call": p.get("use_dyn") == [True], "path probe: alpha .3": p.get("alpha") == [0.3],
           "path probe: dynamic input has the 5 slots of the visual tokens": (p.get("dyn_shape") or [0, 0])[1] == 5,
           "path probe: text-DNA target stays instance": p.get("text_target") == "instance" and abs(float(p.get("text_tau") or 0) - 0.2) < 1e-9,
           "path probe: caption-centring calls one per train batch, none without grad": p.get("centred_calls") == {"grad": n, "nograd": 0},
           "path probe: first target is soft (4 axes, every self share in (1 / B, 1), at least one < .95)": len(sh) == 4 and all(1 / 64 < x < 1 for x in sh) and min(sh) < .95,
           f"path probe: counters {SLOTS * n} dynamic, 0 static": p.get("counts") == {"dyn": SLOTS * n, "static": 0},
           "path probe: 3 hand records, returned loss equals the dynamic form and not the static one": len(hd) == 3 and all(hand_ok(h) for h in hd)}
    print(f"SPT first target self share per axis: {sh}; shape {p.get('first_shape')}; dynamic input shape {p.get('dyn_shape')}")
    print(f"SPT plan records: {pl}"); print(f"SPT hand records: {hd}")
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
    g = "flickr25k_base"; p = S.args_of(S.parent_dir(g)); t = SMK; d = S.run_dir(t); other = glob.glob(f"/home/yschoi/gdna_textdiag/result/*_{t}+*") + glob.glob(f"{S.RES}/*_{t}+*"); sd = svpd_dir(SMK_SVPD)
    chk = {"one run dir on the /data route": bool(d) and d.startswith(RR + "/"), "no run dir on /home": not other, "cell rc 0": S.cell_rc0(t), "the SVPD smoke exists": bool(sd)}
    if d and sd:
        a = S.args_of(d); bad = S.args_bad(a, p, S.PATHS | {"stop_after_epoch", "eval_every"}, S.ONLY_NEW[g]); rows = S.log_rows(d); sz = os.path.getsize(os.path.join(d, "model_state_dict.pth")) / 1048576; ad = args_diff(a, S.args_of(sd), S.PATHS)
        rs = S.log_rows(sd)
        chk.update({"args equal the parent except tag, paths, stop_after_epoch 1, eval_every 1 and the registered flags": not bad and a.get("stop_after_epoch") == "1" and a.get("eval_every") == "1", "args equal the SVPD smoke except tag and paths": not ad,
                    "2 log rows": len(rows) == 2, "train finite": S.train_finite(rows), "eval finite on both rows": bool(rows) and all(S.fin(r.get("eval_mAP")) and S.fin(r.get("eval_mAP_at_R")) for r in rows), "compact final (< 100 MiB)": sz < 100,
                    "positive control: first-row train loss differs from the SVPD smoke": bool(rows) and bool(rs) and float(rows[0]["train_loss"]) != float(rs[0]["train_loss"])})
        print(f"first-row train loss: SPT {rows[0]['train_loss'] if rows else None}, SVPD {rs[0]['train_loss'] if rs else None}")
        if bad or ad:
            print(f"args mismatches: parent {bad}; SVPD smoke {ad}")
    chk.update(entry_check(d, SLOTS * P.SMOKE_BATCHES))
    pr = S.jl(os.path.join(OUT, "smoke_probe", t + ".json")) or {}; ps = S.jl(os.path.join(PDSD, "out", "smoke_probe", SMK_SVPD + ".json")) or {}
    chk["probe output present, expectation aug0"] = pr.get("expect") == "aug0"
    chk.update(path_check(t)); chk.update({f"input: {k}": v for k, v in input_judge(pr, P.SMOKE_BATCHES).items()})
    chk["same first-batch input fingerprints as the SVPD smoke"] = bool(pr.get("first_batch", {}).get("fingerprints")) and pr["first_batch"]["fingerprints"] == ps.get("first_batch", {}).get("fingerprints")
    chk["same eval forward count as the SVPD smoke"] = pr.get("eval_forwards") is not None and pr.get("eval_forwards") == ps.get("eval_forwards")
    print("SPT: " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in chk.items())); ok = all(chk.values())
    json.dump({"pass": ok, "checks": chk}, open(os.path.join(OUT, "smoke_check.json"), "w"), indent=1)
    if ok:
        json.dump({"pass": True}, open(os.path.join(OUT, "smoke_ok.json"), "w"), indent=1)
    return ok


def check_cells():
    S.TAG = TAG["SPT"]; ok = S.check_cells()
    for g in GROUPS:
        d = S.run_dir(TAG["SPT"][g]); sd = svpd_dir(TAG_SVPD[g])
        if not d or not sd:
            print(f"{g}: a run dir is missing ({d}, {sd})"); ok = False; continue
        ad = args_diff(S.args_of(d), S.args_of(sd), S.PATHS); ec = entry_check(d, SLOTS * P.STEPS[g] * (S.EPOCHS[g] + 1))
        print(f"{g}: args vs SVPD {'ok' if not ad else ad}; " + "; ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in ec.items()))
        ok = ok and not ad and all(ec.values())
    return ok


def recovered(c, x, b):
    """Share of SVPD's shortfall that SPT gets back. None when SVPD is not below CURRENT."""
    return None if b >= c else (x - b) / (c - b)


def kept(c, x, b):
    """Share of SVPD's drop that SPT keeps. None when SVPD is not below CURRENT."""
    return None if b >= c else (c - x) / (c - b)


def sh(x):
    return "undefined (SVPD not below CURRENT)" if x is None else f"{x:.2f}"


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
    pds = json.load(open(os.path.join(PDSD, "summary_pds.json"))); svt = json.load(open(os.path.join(SVTD, "summary_svt.json")))
    L = ["# SPT — soft visual target + Plan Detach with the dynamic temperature kept on the local slots, vs CURRENT (seed 42 screen)", "",
         "SPT = the SVPD command and args, with one loss branch changed by a pinned overlay: the local visual logits divide by the instance branch's tau_ij instead of static .3. Slot 0 stays static.",
         "PD = CURRENT + Plan Detach, SVPD = soft target + Plan Detach at static temperature (stagePDS); SV = soft target, NDT = CURRENT at static temperature (stageSVT): stored, not rescored; PD exists on NUS and Flickr only. Final BIOG, validation queries -> full opt_train DB, existing scorers; AP at hash 0.", ""]
    out, complete = {}, True; cnt = [0, 0]
    for g in GROUPS:
        L += [f"## {g}", ""]; S.ARM = "SPT"; S.TAG = TAG["SPT"]; r = S.cell(g); out[g] = {"SPT": r}
        if r["missing"]:
            L += [f"SPT INCOMPLETE (not a performance result) — {'; '.join(r['missing'])}", ""]; complete = False; continue
        cnt[0] += bool(r["gate"]); cnt[1] += bool(r["advance_eligible"])
        c, cc, pcur = r["c"], r["coll_c"], r["prob_c"][PK]; spd, pdt, sv, nd = pds[g]["SVPD"], pds[g].get("PDT"), svt[g]["SV"], svt[g]["NDT"]; ppd = S.probs(S.jl(os.path.join(PDSD, "out", "PDT", "collision", f"{g}_s42.json")))[PK] if pdt else None
        hdr = ["reading", "CURRENT"] + (["PD"] if pdt else []) + ["SVPD", "SV", "NDT", "SPT"]; L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        col = lambda fn: [fn(c)] + ([fn(pdt)] if pdt else []) + [fn(spd["d"]), fn(sv["d"]), fn(nd["d"]), fn(r["d"])]
        for key, name, form in (("mAP", "mAP@R", ".4f"), ("UB", "U/N BIOG", ".4f"), ("UK", "U/N tuple", ".4f"), ("pair", "pair", ".3e"), ("S4", "S4", ".4f")):
            L.append(f"| {name} | " + " | ".join(format(x, form) for x in col(lambda v: v[key])) + " |")
        L.append("| P(collision given no shared label) | " + " | ".join(f"{x:.3e}" for x in [pcur] + ([ppd] if pdt else []) + [spd["prob_d"][PK], sv["prob_d"][PK], nd["prob_d"][PK], r["prob_d"][PK]]) + " |")
        for key, name in (("own", "own lift"), ("dec", "codon AP"), ("p1", "near P(share given d = 1)")):
            L.append(f"| {name} ({' / '.join(AXN)}) | " + " | ".join(f3(x) for x in col(lambda v: v[key])) + " |")
        L.append("")
        L += [f"**SPT vs CURRENT.** mAP {r['d']['mAP'] - c['mAP']:+.4f}; U/N {r['d']['UB'] - c['UB']:+.4f}; pair {r['d']['pair'] / c['pair'] - 1:+.1%}; P(collision given no shared label) {pcur:.3e} -> {r['prob_d'][PK]:.3e} ({r['prob_d'][PK] / pcur - 1:+.1%}); largest bucket {cc['largest_bucket']} -> {r['coll_d']['largest_bucket']}; S4 {r['d']['S4'] - c['S4']:+.4f}; own rel {pc(r['own_rel'])}; AP {f4(r['dec_d'])}; near rel {pc(r['p1_rel'])}; validity {r['d']['valid']} / {r['d']['L']}.",
              "screen: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}. advance: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["advance"].items()) + f" -> {'advance-eligible' if r['advance_eligible'] else 'not advance-eligible'}.", ""]

        def line(name, b, pb, a, pa):
            own = [x / y - 1 for x, y in zip(b["own"], a["own"])]; ap = [x - y for x, y in zip(b["dec"], a["dec"])]; near = [x / y - 1 for x, y in zip(b["p1"], a["p1"])]
            return [f"**{name}.** mAP {b['mAP'] - a['mAP']:+.4f}; U/N {b['UB'] - a['UB']:+.4f}; pair {b['pair'] / a['pair'] - 1:+.1%}; P(collision given no shared label) {pb / pa - 1:+.1%}; S4 {b['S4'] - a['S4']:+.4f}; own rel {pc(own)}; AP {f4(ap)}; near rel {pc(near)}.", ""]
        L += line("SPT − SVPD (the temperature step: same target, same Plan Detach)", r["d"], r["prob_d"][PK], spd["d"], spd["prob_d"][PK])
        rec = {"mAP": recovered(c["mAP"], r["d"]["mAP"], spd["d"]["mAP"]), "S4": recovered(c["S4"], r["d"]["S4"], spd["d"]["S4"]), "pair": kept(c["pair"], r["d"]["pair"], spd["d"]["pair"]), "P_no_label": kept(pcur, r["prob_d"][PK], spd["prob_d"][PK])}; out[g]["readings"] = rec
        L += [f"**Readings (pre-registered, descriptive).** Recovered from SVPD's shortfall: mAP {sh(rec['mAP'])}; S4 {sh(rec['S4'])}. Kept from SVPD's collision drop: pair {sh(rec['pair'])}; P(collision given no shared label) {sh(rec['P_no_label'])}.", ""]
        if pdt:
            L += line("SPT − PD (the target step at the same dynamic temperature, both with Plan Detach)", r["d"], r["prob_d"][PK], pdt, ppd)
        fm = {"CURRENT": final_map(S.parent_dir(g)), "SVPD": final_map(svpd_dir(TAG_SVPD[g])), "SPT": final_map(S.run_dir(TAG["SPT"][g]))}
        L += ["Trainer final mAP@R before bio projection: " + "; ".join(f"{k} {'n/a' if v is None else format(v, '.4f')}" for k, v in fm.items()) + ".", ""]; out[g]["trainer_map"] = fm
    L.append(f"Seed-42 screen: SPT {cnt[0]} / 3 pass, advance-eligible {cnt[1]} / 3" + ("." if complete else "; INCOMPLETE on at least one cell.") + " One seed, no significance claim; any pass stays provisional.")
    L += ["", "Reading limits: a miss means this setting missed the guards; it does not reject the hypotheses, soft labels in general, or other temperatures. The differences are one seed, not interaction tests, and run-to-run noise is not measured. The soft target shares vocabulary with S4, own and AP, so mAP and P(collision given no shared label) are the readings that do not depend on it. Train-Deploy Agreement, Slot Similarity and Slot CLIPScore are not scored here. Nothing starts automatically from this result."]
    open(os.path.join(HERE, "SUMMARY_SPT.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_spt.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
