"""VG summary (2026-11-05; decision_validation_gaps_20261105). Fixed before any new result. No new gate: values are reported as they are, and the recipe does not change.
  summarize_vg.py --check-inputs   the 18 checkpoints and args still match inputs.json
  summarize_vg.py                  V1, V2, V3, exit statuses, what each closes. Exit 0 = complete, 1 = incomplete.
V1: validity and length on the opt_train DB only, with parity against stored U/N and pair; a difference is reported, not resolved. V2: validation queries -> opt_train DB, final BIOG, ON - OFF. V3: dictionary from opt_train captions, AP on held-out rows, hash 0 on both arms. OFF is a system control, not a single-factor text effect. Missing or mismatched identity -> INCOMPLETE, never substituted."""
import hashlib, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); OUT = os.path.join(HERE, "out")
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base"); SEEDS = (42, 43, 44); AXN = ("primary", "slot 2", "action", "scene")
IDENT = ("caption_file", "caption_sha256", "n_train", "n_heldout", "axes", "vocab_sizes", "vocab_head", "alpha", "min_support", "dataset"); MID = ("split", "n_val", "n_db", "eval_mAP_R_cutoff", "epoch", "routing_mode_seen")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
def jl(p):
    return json.load(open(p)) if p and os.path.exists(p) else None
def fin(v):
    try:
        return bool(np.all(np.isfinite(np.array(v, dtype=float))))
    except (TypeError, ValueError):
        return False
def inputs():
    return json.load(open(os.path.join(HERE, "inputs.json")))["pairs"]
def refs():
    return json.load(open(os.path.join(TD, "stagePCR", "refs.json")))
def biog_log(p):
    lp = p[:-5] + ".log"
    return os.path.exists(lp) and re.search(r"mode BIOG: deployment forwards [1-9]", open(lp).read()) is not None
def hash_log(p):
    lp = p[:-5] + ".log"
    return os.path.exists(lp) and open(lp).read().startswith("[hash] PYTHONHASHSEED=0\n") and biog_log(p)
def v1(g, s, I, R):
    p = os.path.join(HERE, I["outputs"]["V1"]); j = jl(p); r = {"g": g, "seed": s, "missing": []}
    if j is None:
        r["missing"].append("output missing"); return r
    if os.path.realpath(str(j.get("result_dir"))) != os.path.realpath(I["CURRENT"]["ckpt_dir"]):
        r["missing"].append(f"result_dir {j.get('result_dir')}")
    if not fin(j.get("BIOG_valid_fraction")) or not fin(j.get("BIOG_length")):
        r["missing"].append("validity or length not recorded")
    st = jl(R["endpoints"]["collision"]["path"]); diffs = {}
    if st is None or sha(R["endpoints"]["collision"]["path"]) != R["endpoints"]["collision"]["sha256"]:
        r["missing"].append("stored collision endpoint missing or changed")
    if r["missing"]:
        return r
    for arm in ("K", "RAW", "BIOG"):
        for f in ("U_over_N", "pair_collision"):
            a, b = j.get(arm, {}).get(f), st.get(arm, {}).get(f)
            if not fin(a) or not fin(b):
                r["missing"].append(f"{arm} {f} not finite"); continue
            if float(a) != float(b):
                diffs[f"{arm} {f}"] = (float(a), float(b))
    if j.get("N") != st.get("N"):
        diffs["N"] = (j.get("N"), st.get("N"))
    r.update(N=j.get("N"), valid=float(j["BIOG_valid_fraction"]), L=int(j["BIOG_length"]), UK=j["K"]["U_over_N"], UR=j["RAW"]["U_over_N"], UB=j["BIOG"]["U_over_N"], pair=j["BIOG"]["pair_collision"], parity_exact=not diffs, parity_differences=diffs)
    return r
def v2(g, s, I, R):
    p = os.path.join(HERE, I["outputs"]["V2"]); j = jl(p); c = jl(R["endpoints"]["mideval"]["path"]); r = {"g": g, "seed": s, "missing": []}
    if j is None:
        r["missing"].append("output missing"); return r
    if os.path.realpath(str(j.get("result_dir"))) != os.path.realpath(I["OFF"]["ckpt_dir"]):
        r["missing"].append(f"result_dir {j.get('result_dir')}")
    if not biog_log(p):
        r["missing"].append("log lacks the BIOG line")
    if c is None or sha(R["endpoints"]["mideval"]["path"]) != R["endpoints"]["mideval"]["sha256"]:
        r["missing"].append("CURRENT mideval missing or changed")
    elif [j.get(x) for x in MID] != [c.get(x) for x in MID]:
        r["missing"].append("query / DB / cutoff / epoch fields differ from CURRENT: " + str({x: (c.get(x), j.get(x)) for x in MID if c.get(x) != j.get(x)}))
    if not fin(j.get("eval_mAP_at_R")) or not fin((c or {}).get("eval_mAP_at_R")):
        r["missing"].append("mAP@R not finite")
    if r["missing"]:
        return r
    r.update(on=float(c["eval_mAP_at_R"]), off=float(j["eval_mAP_at_R"]), delta=float(c["eval_mAP_at_R"]) - float(j["eval_mAP_at_R"]), n_val=j["n_val"], n_db=j["n_db"], device=j.get("device"))
    return r
def v3(g, s, I, R):
    p = os.path.join(HERE, I["outputs"]["V3"]); j = jl(p); pc = R["hash0_decoder"]; c = jl(pc); st = jl(I["stored_off_decoder"]); r = {"g": g, "seed": s, "missing": []}
    if j is None:
        r["missing"].append("output missing"); return r
    if os.path.realpath(str(j.get("result_dir"))) != os.path.realpath(I["OFF"]["ckpt_dir"]):
        r["missing"].append(f"result_dir {j.get('result_dir')}")
    if not hash_log(p):
        r["missing"].append("OFF log lacks the hash-0 / BIOG line")
    if c is None or not hash_log(pc):
        r["missing"].append("CURRENT hash-0 output or its log missing")
    elif [j.get(x) for x in IDENT] != [c.get(x) for x in IDENT]:
        r["missing"].append("identity differs: " + str([x for x in IDENT if j.get(x) != c.get(x)]))
    if j.get("text_supervision_disabled") is not True:
        r["missing"].append("OFF output does not record text supervision disabled")
    a, b = (j.get("codon") or {}).get("own_slot"), ((c or {}).get("codon") or {}).get("own_slot")
    if not (fin(a) and fin(b) and len(a) == 4 and len(b) == 4):
        r["missing"].append("own_slot not 4 finite values on both arms")
    if st is None or sha(I["stored_off_decoder"]) != I["stored_off_decoder_sha256"]:
        r["missing"].append("stored OFF output missing or changed")
    if r["missing"]:
        return r
    a, b = np.array(a, dtype=float), np.array(b, dtype=float); so = np.array(st["codon"]["own_slot"], dtype=float)
    r.update(off=a.tolist(), on=b.tolist(), delta=(b - a).tolist(), stored_off=so.tolist(), hash0_minus_stored_off=(a - so).tolist(), cov_off=float(min(min(x) for x in j["codon"]["coverage"])))
    return r
def statuses():
    p = os.path.join(OUT, "exit_status.txt")
    if not os.path.exists(p):
        return [], ["exit_status.txt missing"]
    rows = [l.strip().split("|") for l in open(p) if l.strip()]; bad = [f"{x[1]} {x[2]} s{x[3]} rc {x[0]}" for x in rows if x[0] != "0"]; keys = [tuple(x[1:4]) for x in rows]
    if len(rows) != 24 or len(set(keys)) != 24:
        bad.append(f"{len(rows)} statuses, {len(set(keys))} distinct (24 expected)")
    return rows, bad
def check_inputs():
    ok = True
    for k, I in inputs().items():
        for arm in ("CURRENT", "OFF"):
            x = I[arm]
            if sha(os.path.join(x["ckpt_dir"], "model_state_dict.pth")) != x["ckpt_sha256"] or sha(os.path.join(x["run_dir"], "args.txt")) != x["args_sha256"]:
                print(f"input changed: {k} {arm}"); ok = False
    print(f"18 inputs {'unchanged' if ok else 'CHANGED'}"); return ok
def main():
    if "--check-inputs" in sys.argv:
        sys.exit(0 if check_inputs() else 1)
    Is, Rs = inputs(), refs(); f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); f4 = lambda v: " / ".join(f"{x:+.4f}" for x in v)
    rows, sbad = statuses(); res = {"exit_statuses": rows, "exit_status_problems": sbad, "V1": [], "V2": {}, "V3": {}}; complete = not sbad
    L = ["# VG — validation gaps on the frozen CURRENT recipe", "", "Existing validation checkpoints only (CURRENT 9, OFF 9). No training, no GPU, no official test, no refit. No new gate, and nothing here changes the recipe. OFF is a system control: no text supervision, no caption-taught student, its own cache and settings, so ON - OFF is not a single-factor text effect.", "", f"Exit statuses: {sum(1 for x in rows if x[0] == '0')} of 24 zero" + (f"; problems: {'; '.join(sbad)}" if sbad else "") + ".", "", "## V1 CURRENT validity on the opt_train DB", "", "Measured on the opt_train DB codes only. This does not validate validation queries, the official test or refit codes.", "", "| dataset | seed | N | validity | length | U/N tuple / RAW / BIOG | pair | parity with stored U/N and pair |", "|---|---|---|---|---|---|---|---|"]
    for g in GROUPS:
        for s in SEEDS:
            r = v1(g, s, Is[f"{g}|{s}"], Rs[f"{g}|{s}"]); res["V1"].append(r)
            if r["missing"]:
                complete = False; L.append(f"| {g} | {s} | INCOMPLETE: {'; '.join(r['missing'])} | | | | | |")
            else:
                L.append(f"| {g} | {s} | {r['N']} | {r['valid']} | {r['L']} | {r['UK']:.4f} / {r['UR']:.4f} / {r['UB']:.4f} | {r['pair']:.3e} | {'exact' if r['parity_exact'] else 'DIFFERS: ' + json.dumps(r['parity_differences'])} |")
    ok1 = [r for r in res["V1"] if not r["missing"]]; res["V1_closed"] = len(ok1) == 9
    L += ["", f"V1: {len(ok1)} of 9 complete; validity 1.0 and length 15 on {sum(r['valid'] == 1.0 and r['L'] == 15 for r in ok1)} of {len(ok1)}; parity exact on {sum(r['parity_exact'] for r in ok1)} of {len(ok1)}.", "", "## V2 NUS and Flickr BIOG OFF mAP@R", "", "Validation queries -> opt_train DB, final BIOG, same-seed pairs. Not mixed with RAW values.", "", "| dataset | seed | CURRENT | OFF | ON - OFF |", "|---|---|---|---|---|"]
    for g in GROUPS[1:]:
        rs = [v2(g, s, Is[f"{g}|{s}"], Rs[f"{g}|{s}"]) for s in SEEDS]; bad = [r for r in rs if r["missing"]]; res["V2"][g] = {"per_seed": rs}
        for r in rs:
            L.append(f"| {g} | {r['seed']} | INCOMPLETE: {'; '.join(r['missing'])} | | |" if r["missing"] else f"| {g} | {r['seed']} | {r['on']:.4f} | {r['off']:.4f} | {r['delta']:+.4f} |")
        if bad:
            complete = False; L.append(f"| {g} | mean | INCOMPLETE | | |")
        else:
            d = [r["delta"] for r in rs]; on = [r["on"] for r in rs]; of = [r["off"] for r in rs]; res["V2"][g].update(on_mean=float(np.mean(on)), off_mean=float(np.mean(of)), off_sd=float(np.std(of, ddof=1)), delta_mean=float(np.mean(d)), delta_sd=float(np.std(d, ddof=1)), positive=sum(x > 0 for x in d))
            L.append(f"| {g} | mean ± SD (ddof 1) | {np.mean(on):.4f} | {np.mean(of):.4f} ± {np.std(of, ddof=1):.4f} | {np.mean(d):+.4f} ± {np.std(d, ddof=1):.4f} ({sum(x > 0 for x in d)} of 3 positive) |")
    L += ["", "## V3 codon AP at hash 0, CURRENT and OFF", "", "Dictionary from opt_train captions, AP on held-out rows, PYTHONHASHSEED 0 on both arms, same seed. Per axis: primary / slot 2 / action / scene.", "", "| dataset | seed | CURRENT | OFF | ON - OFF | OFF hash 0 - stored OFF |", "|---|---|---|---|---|---|"]; means = []; nseed = 0; nall = 0; ok3 = 0
    for g in GROUPS:
        rs = [v3(g, s, Is[f"{g}|{s}"], Rs[f"{g}|{s}"]) for s in SEEDS]; bad = [r for r in rs if r["missing"]]; res["V3"][g] = {"per_seed": rs}; ok3 += len(rs) - len(bad)
        for r in rs:
            if r["missing"]:
                L.append(f"| {g} | {r['seed']} | INCOMPLETE: {'; '.join(r['missing'])} | | | |")
            else:
                L.append(f"| {g} | {r['seed']} | {f3(r['on'])} | {f3(r['off'])} | {f4(r['delta'])} | {f4(r['hash0_minus_stored_off'])} |"); nseed += sum(x > 0 for x in r["delta"]); nall += 4
        if bad:
            complete = False; L.append(f"| {g} | mean | INCOMPLETE | | | |")
        else:
            D = np.array([r["delta"] for r in rs]); m = D.mean(0); sd = D.std(0, ddof=1); res["V3"][g].update(on_mean=np.mean([r["on"] for r in rs], 0).tolist(), off_mean=np.mean([r["off"] for r in rs], 0).tolist(), delta_mean=m.tolist(), delta_sd=sd.tolist(), positive_by_axis=(D > 0).sum(0).tolist()); means += m.tolist()
            L.append(f"| {g} | mean | {f3(res['V3'][g]['on_mean'])} | {f3(res['V3'][g]['off_mean'])} | {f4(m)} (SD {' / '.join(f'{x:.4f}' for x in sd)}; seeds positive {' / '.join(str(int(x)) for x in (D > 0).sum(0))}) | |")
    res["V3_axes_on_gt_off_on_means"] = int(sum(x > 0 for x in means)) if len(means) == 12 else None; res["V3_seed_axis_on_gt_off"] = [nseed, nall]
    L += ["", f"V3: {ok3} of 9 complete. ON > OFF at hash 0: {res['V3_axes_on_gt_off_on_means']} of 12 axes on the 3-seed means; {nseed} of {nall} seed-axis pairs. Smallest mean margin: {min(means) if means else float('nan'):+.4f}.", "", "Row, split and caption identity: the 18 inputs carry validation split seed 42 and ratio .1 with their own training seed; ON and OFF caches share image_ids, opt_train_rows, source_rows, train_all_rows and visual_global on all 9 pairs (inputs.json). The has_text file differs between ON and OFF caches on NUS and Flickr; it is not an input to the split, and n_val, n_db, n_train and n_heldout are compared above. Decoder caption, row, axis and vocabulary fields are compared on all 9 pairs.", "", "## What this closes", "", f"- V1 {'closed' if res['V1_closed'] else 'NOT closed'} for CURRENT opt_train DB codes only. Validation queries, official test and refit codes are not covered.", f"- V2 {'closed' if all('delta_mean' in res['V2'][g] for g in GROUPS[1:]) else 'NOT closed'} for validation BIOG retrieval on NUS and Flickr. A system-control difference; official ON - OFF is not covered.", f"- V3 {'closed' if ok3 == 9 else 'NOT closed'} for ON - OFF at one hash on validation. Refit codes are not covered; AP stays tie-order dependent even with a fixed hash.", "", "Not closed by this: R1, R2, refit semantic evidence, validation-DB baseline collisions, terminal no-shared-label collisions, composition, the match between past CURRENT training and the current source."]
    open(os.path.join(HERE, "SUMMARY_VG.md"), "w").write("\n".join(L) + "\n"); json.dump(res, open(os.path.join(HERE, "summary_vg.json"), "w"), indent=1, default=float); print("\n".join(L)); sys.exit(0 if complete else 1)
if __name__ == "__main__":
    main()
