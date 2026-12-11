"""(2026-11-30 item 3) analysis of rd_harness outputs: the four diagnostics of reports/배포 라우터 슬롯 분산 해결 장치.md (dd3e5892).
Conditions: S = deployed student anchors, T = caption (teacher) anchors injected into the SAME deployment forward (privileged,
diagnostic). Splits: val = SR validation queries (1000 / 1050), train = opt_train gallery rows (training images).
Step 1  matched anchor contrast: per split, S vs T: effective slots per patch exp(H(q)) (q = row-normalised post-mask plan, patches
        with mass > 1e-9), support counts (q > 0 and q > .05), pre-mask cost margin (2nd-best minus best cost; eps = .1), anchor
        pairwise cosine, top-1 agreement S vs T, row TV distance, and agreement of codeword / raw codon / final codon per slot.
Step 2  per axis (slot 1..4): slot mass share, effective patches of the column-normalised weight exp(H(w_m)) / 196, top-1 recall
        of T's top-1 patches by S, and (COCO val, GT masks of stageRA/coco_targets_v6c1f.npz) mass ratio of w_m on the primary /
        other-object / background (1 - fg) maps (chance 1), plus where patches SHARED by two slots (q >= .25 in both) lie.
Step 3  (COCO) validation queries split by independent human-caption evidence for an action word (sr_axes lexicon): V >= 2 of 5
        captions agree, W exactly one caption names one, N no caption names any; per group T-S agreement of the action slot, action
        slot mass, and action-codon pair statistics (V group only has a judgeable element).
Step 4  per axis, stage chain on query x gallery pairs: codeword (pre-codon), raw codon, final BIOG codon of the axis's slot, plus
        the full 15-nt Hamming ranking AP@R (R 5000, tie-aware not used: stable gallery order) -- E1 = P(equal | share), precision =
        P(share | equal), U1 = P(equal | judged, not share), lift; S and T.
Usage: rd_analyze.py DS SEED... -> out/RD_<DS>.json"""
import json, os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageSR")); sys.path.insert(0, os.path.join(TD, "stageVIZ"))
import sr_axes as AX, sr_data as D  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
SLOT_AX = {"coco": {1: "O", 3: "A", 4: "L"}, "nus": {1: "object", 4: "scene"}}


def rownorm(P):
    s = P.sum(-1, keepdims=True); return np.where(s > 1e-9, P / np.maximum(s, 1e-12), 0), s[..., 0] > 1e-9


def ent_exp(q, axis=-1):
    q = np.clip(q, 1e-12, 1); return np.exp(-(q * np.log(q)).sum(axis))


def mean_ci(v, B=500, seed=0):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if not len(v):
        return None
    r = np.random.default_rng(seed); m = v[r.integers(0, len(v), (B, len(v)))].mean(1)
    return [round(float(v.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def plan_stats(P_post, P_pre, cost):
    q, ok = rownorm(P_post.astype(np.float32))
    eff = np.where(ok, ent_exp(q), np.nan)
    sup0 = np.where(ok, (q > 0).sum(-1), np.nan); sup05 = np.where(ok, (q > .05).sum(-1), np.nan)
    c = np.sort(cost.astype(np.float32), -1); margin = c[..., 1] - c[..., 0]
    return {"eff_slots": mean_ci(np.nanmean(eff, 1)), "support_q>0": mean_ci(np.nanmean(sup0, 1)),
            "support_q>.05": mean_ci(np.nanmean(sup05, 1)), "cost_margin_top2": mean_ci(margin.mean(1)),
            "frac_patch_margin_lt_eps": mean_ci((margin < 0.1).mean(1))}, q, ok


def pair_stats(qcode, gcode, Mq, Mg):
    """E1 / precision / U1 / lift of 'equal code' vs 'share >= 1 element' over judged query x gallery pairs."""
    eq = (qcode[:, None] == gcode[None, :]) if qcode.ndim == 1 else (qcode[:, None, :] == gcode[None, :, :]).all(-1)
    obs_q, obs_g = Mq.any(1), Mg.any(1); judged = obs_q[:, None] & obs_g[None, :]
    share = ((Mq.astype(np.float32) @ Mg.T.astype(np.float32)) > 0) & judged
    n_sh, n_ns = share.sum(), (judged & ~share).sum(); n_eq = (eq & judged).sum()
    e1 = (eq & share).sum() / max(n_sh, 1); u1 = (eq & judged & ~share).sum() / max(n_ns, 1)
    prec = (eq & share).sum() / max(n_eq, 1); base = n_sh / max(judged.sum(), 1)
    return {"E1": round(float(e1), 4), "precision": round(float(prec), 4), "U1": round(float(u1), 5), "lift": round(float(prec / max(base, 1e-12)), 3),
            "base": round(float(base), 4), "n_equal_judged": int(n_eq)}


def ap_at_r(qd, gd, Mq, Mg, R=5000):
    aps = []
    for i in range(len(qd)):
        if not Mq[i].any():
            continue
        d = (gd != qd[i][None]).sum(1); o = np.argsort(d, kind="stable")[:R]; rel = (Mg[o] & Mq[i]).any(1)
        if rel.sum() == 0:
            aps.append(0.0); continue
        cs = np.cumsum(rel); aps.append(float((cs[rel] / (np.flatnonzero(rel) + 1)).mean()))
    return round(float(np.mean(aps)), 4)


def axes(ds, z):
    q = [str(p).split("/images/", 1)[1] for p in z["q_paths"]]; g = [str(p).split("/images/", 1)[1] for p in z["g_paths"]]
    lab = np.concatenate([z["q_labels"], z["g_labels"]]).astype(bool); nq = len(q); out = {}
    if ds == "coco":
        out["O"] = lab
        A, L, av, lv = AX.caption_axes(["images/" + x for x in q + g], k=2); out["A"] = AX._to_matrix(A, av); out["L"] = AX._to_matrix(L, lv)
        A1, _, _, _ = AX.caption_axes(["images/" + x for x in q], k=1); out["A1q"] = AX._to_matrix(A1, av)
    else:
        for gname in ("object", "scene"):
            idx = [D.NUS_COLUMNS.index(m) for m in D.GROUPS["nus"][gname]]; out[gname] = lab[:, idx]
    return {k: (v[:nq], v[nq:]) if k != "A1q" else v for k, v in out.items()}


def analyze(ds, seed):
    h = np.load(os.path.join(HERE, "out", f"{ds}_s{seed}.npz")); z = np.load(os.path.join(TD, f"stageSR/out/codes_attempt2_20261125/CURRENT_{ds}_s{seed}.npz"))
    sp = h["split"]; nv = int((sp == 0).sum()); assert (h["rows"][:nv] == z["q_rows"]).all() and (h["rows"][nv:] == z["g_rows"]).all()
    AXS = axes(ds, z); res = {"step1": {}, "step2": {}, "step4": {}}
    Q = {}
    for c in "ST":
        for name, sel in (("val", sp == 0), ("train", sp == 1)):
            st, q, ok = plan_stats(h[f"{c}_plan_post"][sel], h[f"{c}_plan_pre"][sel], h[f"{c}_cost"][sel])
            st["anchor_pair_cos"] = mean_ci(h[f"{c}_anch_pair"][sel].mean(1))
            res["step1"].setdefault(name, {})[c] = st
            Q[(c, name)] = (q, ok)
    for name, sel in (("val", sp == 0), ("train", sp == 1)):
        qS, okS = Q[("S", name)]; qT, okT = Q[("T", name)]; both = okS & okT
        top_agree = np.where(both, qS.argmax(-1) == qT.argmax(-1), np.nan); tv = np.where(both, .5 * np.abs(qS - qT).sum(-1), np.nan)
        cw = (h["S_cw"][sel] == h["T_cw"][sel]).mean(0); rw = (h["S_raw"][sel].reshape(-1, 5, 3) == h["T_raw"][sel].reshape(-1, 5, 3)).all(-1).mean(0)
        bi = (h["S_bio"][sel].reshape(-1, 5, 3) == h["T_bio"][sel].reshape(-1, 5, 3)).all(-1).mean(0)
        res["step1"][name]["S_vs_T"] = {"top1_patch_agreement": mean_ci(np.nanmean(top_agree, 1)), "row_TV": mean_ci(np.nanmean(tv, 1)),
            "anchor_cross_cos_per_slot": [round(float(x), 4) for x in h["anch_cross"][sel].mean(0)],
            "pooled_token_cos_per_slot(0=global)": [round(float(x), 4) for x in h["qin_cos"][sel].mean(0)],
            "codeword_agree_per_slot": [round(float(x), 4) for x in cw], "raw_codon_agree_per_slot": [round(float(x), 4) for x in rw],
            "final_codon_agree_per_slot": [round(float(x), 4) for x in bi],
            "full_final_dna_identical": round(float((h["S_bio"][sel] == h["T_bio"][sel]).all(1).mean()), 4)}
    # step 2: per slot
    tg = np.load(os.path.join(TD, "stageRA/coco_targets_v6c1f.npz")) if ds == "coco" else None
    for c in "ST":
        P = h[f"{c}_plan_post"][sp == 0].astype(np.float32); q, ok = rownorm(P)
        tot = P.sum((1, 2)); w = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
        r = {}
        for m in range(4):
            rm = {"mass_share": mean_ci(P[:, :, m].sum(1) / np.maximum(tot, 1e-12)), "eff_patch_frac": mean_ci(ent_exp(w[:, :, m], axis=1) / 196),
                  "frac_patches_top1": mean_ci((np.where(ok, q.argmax(-1), -1) == m).mean(1))}
            if c == "S":
                qT, okT = Q[("T", "val")]; tT = np.where(okT, qT.argmax(-1), -1); tS = np.where(ok, q.argmax(-1), -1)
                rec = [((tS[i] == m) & (tT[i] == m)).sum() / max((tT[i] == m).sum(), 1) for i in range(len(P)) if (tT[i] == m).sum()]
                rm["recall_of_T_top1_patches"] = mean_ci(rec)
            if tg is not None:
                rows = h["rows"][sp == 0]; pos = {r_: i for i, r_ in enumerate(tg["rows"])}; ii = np.array([pos[r_] for r_ in rows])
                for nm in ("primary", "other"):
                    cov = tg[nm][ii]; good = np.isfinite(cov).all(1) & (cov.mean(1) > 0)
                    rm[f"mass_ratio_{nm}"] = mean_ci((w[good, :, m] * cov[good]).sum(1) / cov[good].mean(1))
                fg = tg["fg"][ii]; bg = 1 - fg; good = np.isfinite(bg).all(1) & (bg.mean(1) > 0)
                rm["mass_ratio_background"] = mean_ci((w[good, :, m] * bg[good]).sum(1) / bg[good].mean(1))
            r[f"slot{m + 1}"] = rm
        if tg is not None:
            rows = h["rows"][sp == 0]; pos = {r_: i for i, r_ in enumerate(tg["rows"])}; ii = np.array([pos[r_] for r_ in rows])
            prim, oth, fg = tg["primary"][ii], tg["other"][ii], tg["fg"][ii]
            for a_, b_ in ((0, 2), (0, 1), (2, 3), (0, 3)):
                sh = ok & (q[..., a_] >= .25) & (q[..., b_] >= .25); good = np.isfinite(prim).all(1)
                n = sh[good].sum()
                r[f"shared_slot{a_ + 1}_slot{b_ + 1}"] = {"frac_patches_shared": round(float(sh.mean()), 4), "n": int(n),
                    "on_primary": round(float((prim[good] * sh[good]).sum() / max(n, 1)), 4), "on_other": round(float((np.nan_to_num(oth[good]) * sh[good]).sum() / max(n, 1)), 4),
                    "on_background": round(float(((1 - fg[good]) * sh[good]).sum() / max(n, 1)), 4)}
        res["step2"][c] = r
    # step 4: stage chain on query x gallery pairs
    for m, a_ in SLOT_AX[ds].items():
        Mq, Mg = AXS[a_]; rr = {}
        for c in "ST":
            cw = h[f"{c}_cw"]; raw = h[f"{c}_raw"].reshape(-1, 5, 3); bio = h[f"{c}_bio"].reshape(-1, 5, 3)
            rr[c] = {"codeword": pair_stats(cw[:nv, m], cw[nv:, m], Mq, Mg), "raw_codon": pair_stats(raw[:nv, m], raw[nv:, m], Mq, Mg),
                     "final_codon": pair_stats(bio[:nv, m], bio[nv:, m], Mq, Mg),
                     "full15_APR_axis": ap_at_r(h[f"{c}_bio"][:nv], h[f"{c}_bio"][nv:], Mq, Mg)}
        res["step4"][f"slot{m}_{a_}"] = rr
    # step 3 (COCO): action visibility groups
    if ds == "coco":
        Aq, Ag = AXS["A"]; A1 = AXS["A1q"]; V = Aq.any(1); N = ~A1.any(1); W = ~V & ~N
        qT, okT = Q[("T", "val")]; qS, okS = Q[("S", "val")]
        Pv = h["S_plan_post"][:nv].astype(np.float32); PvT = h["T_plan_post"][:nv].astype(np.float32)
        g3 = {}
        for gname, msk in (("V_>=2_captions", V), ("W_one_caption", W), ("N_no_caption", N)):
            tT = np.where(okT[msk], qT[msk].argmax(-1), -1); tS = np.where(okS[msk], qS[msk].argmax(-1), -1)
            rec = [((tS[i] == 2) & (tT[i] == 2)).sum() / max((tT[i] == 2).sum(), 1) for i in range(msk.sum()) if (tT[i] == 2).sum()]
            g3[gname] = {"n": int(msk.sum()), "S_action_mass_share": mean_ci(Pv[msk][:, :, 2].sum(1) / Pv[msk].sum((1, 2))),
                         "T_action_mass_share": mean_ci(PvT[msk][:, :, 2].sum(1) / PvT[msk].sum((1, 2))),
                         "recall_of_T_action_top1_patches_by_S": mean_ci(rec),
                         "action_codeword_agree_S_T": round(float((h["S_cw"][:nv][msk, 3] == h["T_cw"][:nv][msk, 3]).mean()), 4),
                         "action_final_codon_agree_S_T": round(float((h["S_bio"][:nv].reshape(-1, 5, 3)[msk, 3] == h["T_bio"][:nv].reshape(-1, 5, 3)[msk, 3]).all(-1).mean()), 4)}
            for c in "ST":
                bio = h[f"{c}_bio"].reshape(-1, 5, 3); cq = bio[:nv, 3][msk]; key = cq[:, 0] * 16 + cq[:, 1] * 4 + cq[:, 2]
                vals, cnt = np.unique(key, return_counts=True); g3[gname][f"{c}_action_codon_top5_share"] = round(float(np.sort(cnt)[::-1][:5].sum() / max(len(key), 1)), 4)
            if gname.startswith("V"):
                for c in "ST":
                    bio = h[f"{c}_bio"].reshape(-1, 5, 3); g3[gname][f"{c}_pairs"] = pair_stats(bio[:nv, 3][msk], bio[nv:, 3], Aq[msk], Ag)
        res["step3"] = g3
    return res


def main():
    ds = sys.argv[1]; out = {}
    for s in sys.argv[2:]:
        out[f"s{s}"] = analyze(ds, int(s)); print(ds, s, "done", flush=True)
    json.dump(out, open(os.path.join(HERE, "out", f"RD_{ds}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
