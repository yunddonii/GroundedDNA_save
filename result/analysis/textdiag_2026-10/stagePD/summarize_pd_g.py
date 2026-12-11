"""Stage PD addendum G summary (K64 arms). Original: Stage PD addendum F summary (derived from the addendum E reducer; arms S2cPD2s35/S2cPD2s40). Original: Stage PD addendum E summary (declared before the cells finish): epoch sensitivity of PD1m runs with 5-epoch checkpoints.
For every dataset (COCO N44, NUS N19, Flickr N19), epoch checkpoint e and routing (student = the run's own student; cbmean = the same
network with codebook-mean routing, i.e. the S2c base at that epoch): retrieval (mAP@R, unique, dead), interpretability (S_obj over
the kept object axes, primary-object R, scene R, slot-1 label lift, D7c on COCO), slot similarity (slot cosine, overlap, NMI, student
kept slots). Means over seeds 42-44, per-epoch student - cbmean differences with seeds-up counts, and the best epoch per metric and
routing. Writes summary_pd_g.json and SUMMARY_G.md. Descriptive, n = 3, no test."""
import csv, glob, json, os
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; HERE = os.path.join(TD, "stagePD"); O = os.path.join(HERE, "g")
B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/eval_runs.txt"
OBJ = {"coco": ["C_primary_object", "C_secondary_object"], "nus": ["C_primary_object"], "flickr25k": ["C_primary_object", "C_secondary_object"]}
SEEDS = (42, 43, 44)
KEYS = ["mAP", "unique", "dead", "S_obj", "R_primary", "R_scene", "label_lift1", "d7_slot1", "agree", "cos", "overlap", "nmi", "kept_student"]
HIGHER_BETTER = {"mAP": True, "unique": True, "dead": False, "S_obj": True, "R_primary": True, "R_scene": True, "label_lift1": True,
                 "d7_slot1": True, "agree": True, "cos": False, "overlap": False, "nmi": False, "kept_student": False}


def jl(p):
    return json.load(open(p)) if os.path.exists(p) and os.path.getsize(p) > 0 else None


def runname(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def metrics(ds, rd, edir, routing, logrows):
    n = runname(rd) + "__" + os.path.basename(edir); e = int(os.path.basename(edir)[1:4]); o = {}
    if routing == "student":
        r = [x for x in logrows if int(x["epoch"]) == e][0]
        if r.get("eval_mAP_at_R", ""):
            o.update(mAP=float(r["eval_mAP_at_R"]), unique=float(r["eval_unique_code_ratio"]), dead=float(r["eval_dead_code_ratio_mean"]))
        md = jl(os.path.join(O, "mask_diag", n + ".json"))
        if md:
            o["kept_student"] = md["kept_slots_student_post"]; o["kept_teacher"] = md["kept_slots_teacher_post"]
    else:
        m = jl(os.path.join(O, "mideval", n + ".json"))
        if m:
            o.update(mAP=m["eval_mAP_at_R"], unique=m["eval_unique_code_ratio"], dead=m["eval_dead_code_ratio_mean"])
    g = jl(os.path.join(O, "gstrat", n + ".json"))
    if g:
        pa = g["codon"]["lexical"]["per_axis"]
        o["S_obj"] = float(np.mean([pa[a]["R"] for a in OBJ[ds]])); o["R_primary"] = pa["C_primary_object"]["R"]
        o["R_scene"] = pa["C_scene_type"]["R"] if pa.get("C_scene_type") else None
    lab = jl(os.path.join(O, "labels", n + ".json"))
    if lab:
        o["label_lift1"] = lab["codon_all"]["lift_per_local_slot"][0]
    d4 = jl(os.path.join(O, "d4d6", n + ".json"))
    if d4:
        o["agree"] = float(np.mean([v["p_same_codeword_train_vs_deploy"] for v in d4["D4_pairwise"].values()]))
    sl = jl(os.path.join(O, "slot", n + ".json"))
    if sl:
        v = list(sl.values())[0]["deployed"]; o.update(cos=v["slot_token_cos_mean"], overlap=v["slot_overlap_mean"], nmi=v["nmi_mean"])
    d7 = jl(os.path.join(O, "d7c", n + ".json"))
    if d7:
        o["d7_slot1"] = list(d7["runs"].values())[0]["deployed"]["per_slot_mean"][0]
    return e, o


def main():
    runs = {}
    for line in open(B):
        p = line.split()
        if len(p) == 4 and p[1] in ("S2cK64_N44", "S2cK64m_N44"):
            runs.setdefault((p[0], p[1]), {})[int(p[2])] = p[3]
    out, L = {}, ["# Stage PD addendum G: codebook size 64 (K64 base, K64m = K64 + PD1m; 5-epoch checkpoints; student vs codebook-mean routing on the same network)", "",
                  "Means of seeds 42-44 per epoch checkpoint; Δ = student − codebook-mean (seeds up). The codebook-mean row is the S2c base network at that "
                  "epoch (bit-identical). Within-run epochs carry this run's Sinkhorn-epsilon schedule. Descriptive, no test.", ""]
    for (ds, arm), seeds in sorted(runs.items()):
        D = {}
        for s, rd in seeds.items():
            logrows = list(csv.DictReader(open(os.path.join(rd, "log.csv"))))
            for edir in sorted(glob.glob(os.path.join(rd, "epoch_ckpt", "e[0-9][0-9][0-9]"))):
                for routing, d in (("student", edir), ("cbmean", edir + "_cb")):
                    e, o = metrics(ds, rd, d, routing, logrows)
                    D.setdefault(e, {}).setdefault(routing, {})[s] = o
        key = f"{ds} {arm}"; out[key] = {}
        L += [f"## {key}", "", "| epoch | routing | " + " | ".join(KEYS) + " |", "|" + "---|" * (len(KEYS) + 2)]
        for e in sorted(D):
            for routing in ("cbmean", "student"):
                row = []; out[key].setdefault(str(e), {})[routing] = {}
                for k in KEYS:
                    vals = [D[e][routing].get(s, {}).get(k) for s in SEEDS]
                    vals = [v for v in vals if v is not None]
                    m = float(np.mean(vals)) if vals else None
                    out[key][str(e)][routing][k] = m
                    row.append("—" if m is None else (f"{m:+.3f}" if k in ("S_obj", "R_primary", "R_scene") else f"{m:.3f}"))
                L.append(f"| {e} | {routing} | " + " | ".join(row) + " |")
            dl = []
            for k in ("mAP", "S_obj", "R_primary", "cos", "unique"):
                d = [D[e]["student"].get(s, {}).get(k) - D[e]["cbmean"].get(s, {}).get(k) for s in SEEDS
                     if D[e]["student"].get(s, {}).get(k) is not None and D[e]["cbmean"].get(s, {}).get(k) is not None]
                if d:
                    dl.append(f"Δ{k} {np.mean(d):+.3f} ({sum(x > 0 for x in d)}/{len(d)} up)")
                    out[key][str(e)].setdefault("delta", {})[k] = {"mean": float(np.mean(d)), "per_seed": d}
            L.append(f"| {e} | Δ | " + "; ".join(dl) + " |" + " |" * (len(KEYS) - 1))
        best = {}
        for routing in ("cbmean", "student"):
            for k in KEYS:
                cand = [(e, out[key][str(e)][routing][k]) for e in sorted(D) if out[key][str(e)][routing].get(k) is not None]
                if cand:
                    be = (max if HIGHER_BETTER[k] else min)(cand, key=lambda t: t[1])
                    best[f"{routing}:{k}"] = {"epoch": be[0], "value": be[1]}
        out[key]["best_epoch"] = best
        L += ["", "Best epoch per metric: " + "; ".join(f"{k} e{v['epoch']} ({v['value']:.3f})" for k, v in best.items()), ""]
    json.dump(out, open(os.path.join(HERE, "summary_pd_g.json"), "w"), indent=1)
    open(os.path.join(HERE, "SUMMARY_G.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))




def codon_collision():
    """Distinct codons per codebook from each final checkpoint: feed every codeword through its codon head (own codeword only, no
    global mix) and count distinct 3-base codons among the K codewords; also the final log row's unique codon ratio vs the slot
    structure's unique codeword-tuple ratio."""
    import torch, csv, sys
    sys.path.insert(0, "/home/yschoi/gdna_textdiag"); sys.path.insert(0, "/home/yschoi/gdna_textdiag/scripts")
    import model_siglip2 as MS
    from slot_role_probe import parse_args_txt
    S2B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/eval_runs.txt"
    out = {}
    runs = [l.split() for l in open(B)] + [l.split() for l in open(S2B)]
    for p in runs:
        if len(p) == 4 and p[0] == "coco" and p[1] in ("S2cK64_N44", "S2cK64m_N44", "S2c_N44"):
            rd = p[3]; args = parse_args_txt(os.path.join(rd, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
            m = MS.SigLIP2SemanticOTModel(args).eval()
            m.load_state_dict(torch.load(os.path.join(rd, "model_state_dict.pth"), map_location="cpu", weights_only=False), strict=False)
            cb = m.quantizer.codebooks.detach()                    # [M, K, D]
            res = []
            with torch.no_grad():
                for mi in range(cb.shape[0]):
                    lg = m.codon_heads[mi](cb[mi])["logits"] if isinstance(m.codon_heads[mi](cb[mi]), dict) else m.codon_heads[mi](cb[mi])
                    idx = lg.argmax(-1) if torch.is_tensor(lg) else lg[0].argmax(-1)
                    res.append(len(set(map(tuple, idx.tolist()))))
            last = list(csv.DictReader(open(os.path.join(rd, "log.csv"))))[-1]
            out[f"{p[1]}_s{p[2]}"] = {"K": int(cb.shape[1]), "distinct_codons_per_codebook": res, "unique_codon_codes": float(last["eval_unique_code_ratio"])}
    return out


def identity_check():
    """PD2s runs must equal PD1mE N44 (same seed) on every epoch checkpoint BEFORE the freeze: all slim tensors equal."""
    import torch
    out = {}
    runs = {}
    for line in open(B):
        p = line.split()
        if len(p) == 4 and p[0] == "coco" and (p[1] in ("S2cK64_N44", "S2cK64m_N44") or p[1] == "S2cPD1mE_N44"):
            runs[(p[1], int(p[2]))] = p[3]
    for (arm, s), rd in sorted(runs.items()):
        if not arm.startswith("S2cPD2s"):
            continue
        fe = int(arm.split("PD2s")[1].split("_")[0]); ref = runs.get(("S2cPD1mE_N44", s))
        if ref is None:
            continue
        for edir in sorted(glob.glob(os.path.join(rd, "epoch_ckpt", "e[0-9][0-9][0-9]"))):
            e = int(os.path.basename(edir)[1:4]); r = os.path.join(ref, "epoch_ckpt", os.path.basename(edir), "model_state_dict.pth")
            if not os.path.exists(r):
                continue
            a = torch.load(os.path.join(edir, "model_state_dict.pth"), map_location="cpu", weights_only=False)
            b = torch.load(r, map_location="cpu", weights_only=False)
            same = all(torch.equal(a[k], b[k]) for k in a if k in b)
            out[f"{arm}_s{s}_e{e}"] = {"before_freeze": e < fe, "equal_to_PD1mE": same}
    return out


if __name__ == "__main__":
    main()
    try:
        cc = codon_collision(); json.dump(cc, open(os.path.join(HERE, "codon_collision_g.json"), "w"), indent=1); print("codon collision:", json.dumps(cc))
    except Exception as ex:
        print("codon collision readout failed:", repr(ex))
    idc = identity_check()
    json.dump(idc, open(os.path.join(HERE, "identity_check_f.json"), "w"), indent=1)
    bad = [k for k, v in idc.items() if v["before_freeze"] and not v["equal_to_PD1mE"]]
    print("identity check: pre-freeze checkpoints equal to PD1mE:", sum(v["before_freeze"] and v["equal_to_PD1mE"] for v in idc.values()), "/", sum(v["before_freeze"] for v in idc.values()), "violations", bad)
