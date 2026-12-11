"""Addendum RCP-R0 (2026-11-02; design_rcp_20261102.txt as amended by review_rcp_design_20261102.txt; prereg stageV6 'Addendum RCP-R0').
RC-P = one euclidean mean step of the LOCAL codewords on deployment tokens, with membership from the caption-routed (Tp) index on the ORIGINAL
codebook C0 instead of the deployment tokens' own argmin (RC-D). Fit on opt_train half A only (ema_diag.py's halves); measure on half B.
  postbio_score.py --mode BIOG -- rcp.py --result_dir EPOCH_DIR --out OUT.json [--identity]
  rcp.py selftest
Paths: Tp = train mode + captions + plain view (routing 'text'); D = eval + no captions + plain view (deployment). Quantizer frozen (no EMA, no
revival). Token = quantizer_input (no normalisation). Global slot and codon-head weights unchanged; codons are re-computed from the moved centres.
--identity: centres = C0 (control): the patched codes must equal the unpatched CURRENT codes, a collapsed-centre negative must change them, and
CURRENT with DB = all opt_train is recorded for comparison with the existing BIOG offline_mideval value. No R0 reading is produced in that mode."""
import argparse, hashlib, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch                                   # noqa: E402
LOCAL = (1, 2, 3, 4)


# ---------- pure functions (used by the real path and by the selftest) ----------
def nearest(z, C):
    """Hard euclidean assignment (the quantizer's rule when vq_distance_mode == euclidean and every codeword is active)."""
    return torch.cdist(z.float(), C.float()).argmin(1)


def fit_centres(z_pos, member, C0):
    """New centre k = mean of z_pos rows whose membership is k; an empty cell keeps C0[k]. Returns (C', counts)."""
    cnt = torch.bincount(member, minlength=C0.shape[0]).float()
    mu = torch.zeros_like(C0, dtype=torch.float32).index_add_(0, member, z_pos.float()) / cnt.clamp_min(1).unsqueeze(1)
    return torch.where((cnt > 0).unsqueeze(1), mu, C0.float()), cnt


def agreement(z_d, C, target):
    """Fraction of deployment tokens whose argmin over C equals the FIXED target index (the target is never re-assigned on C)."""
    return float((nearest(z_d, C) == target).float().mean())


def pair_stats(codes):
    from collections import Counter
    keys = [r.tobytes() for r in np.ascontiguousarray(codes)]
    n = np.array(list(Counter(keys).values()), dtype=np.int64); N = len(keys)
    return {"N": N, "U_over_N": len(n) / N, "pair_collision": float((n * (n - 1)).sum()) / (N * (N - 1))}


def r0_slot(zt_a, zd_a, zt_b, zd_b, C0m):
    """One local slot: RC-P fit on half A (membership = teacher index on C0), RC-D reference fit on half A (self membership), and agreement on
    half B with the FIXED teacher target k_T0(B) = argmin(z_Tp(B), C0) for CURRENT (C0), RC-P and RC-D."""
    kt_a = nearest(zt_a, C0m)
    Cp, cnt = fit_centres(zd_a, kt_a, C0m)
    Cr, _ = fit_centres(zd_a, nearest(zd_a, C0m), C0m)
    kt0_b = nearest(zt_b, C0m)
    return Cp, Cr, cnt, {"CURRENT": agreement(zd_b, C0m, kt0_b), "RCP": agreement(zd_b, Cp, kt0_b), "RCD_A_ref": agreement(zd_b, Cr, kt0_b)}


def selftest():
    """Synthetic (1-d on a 2-d grid): the teacher membership differs from the deployment tokens' own argmin, and one half-B teacher token changes
    its nearest centre between C0 and C', so a self-membership fit, a moving target or a dropped empty-cell rule each give other numbers."""
    C0 = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    zt_a = torch.tensor([[0.5, 0.0], [9.5, 0.0], [10.0, 0.5], [9.0, 0.0]])      # teacher on C0: 0, 1, 1, 1
    zd_a = torch.tensor([[1.0, 0.0], [4.0, 0.0], [6.0, 0.0], [9.0, 0.0]])       # own argmin on C0: 0, 0, 1, 1
    zt_b = torch.tensor([[4.5, 0.0], [9.0, 0.0]])                               # fixed target on C0: 0, 1 (on C' it would be 1, 1)
    zd_b = torch.tensor([[4.5, 0.0], [5.5, 0.0]])                               # C0: 0, 1;  C': 1, 1;  RC-D (2.5 / 7.5): 0, 1
    Cp, Cr, cnt, ag = r0_slot(zt_a, zd_a, zt_b, zd_b, C0)
    return [torch.allclose(Cp, torch.tensor([[1.0, 0.0], [19.0 / 3, 0.0], [0.0, 10.0]])),
            torch.allclose(Cr, torch.tensor([[2.5, 0.0], [7.5, 0.0], [0.0, 10.0]])),
            cnt.tolist() == [1.0, 3.0, 0.0],
            abs(ag["CURRENT"] - 1.0) < 1e-9, abs(ag["RCP"] - 0.5) < 1e-9, abs(ag["RCD_A_ref"] - 1.0) < 1e-9]


# ---------- real path ----------
def tokens(model, ds, idx, path):
    """quantizer_input and the model's own codebook_indices; Tp = train + captions + plain view, D = eval + no captions + plain view."""
    q = model.quantizer; saved = q.update_mode; q.update_mode = "frozen_for_diag"; model.train(path == "Tp")
    Z, I, modes = [], [], set()
    with torch.no_grad():
        for s0 in range(0, len(idx), 64):
            smp = [ds[i] for i in idx[s0:s0 + 64]]
            kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=torch.stack([s["cached_visual_tokens_raw"] for s in smp]),
                      cached_visual_global=torch.stack([s["cached_visual_global"] for s in smp]))
            if path == "Tp":
                kw.update(cached_text_part_raw=torch.stack([s["cached_text_part_raw"] for s in smp]),
                          cached_has_text=torch.stack([torch.as_tensor(s["has_text"]) for s in smp]).bool())
            else:
                kw.update(cached_text_part_raw=None, cached_has_text=None)
            o = model(**kw); Z.append(o["quantizer_input"].detach().float()); I.append(o["codebook_indices"].detach()); modes.add(str(o.get("routing_mode")))
    q.update_mode = saved; model.eval()
    return torch.cat(Z), torch.cat(I), sorted(modes)


def codon_table(model, C_m, m):
    """Codon of each codeword vector from the model's own head m (eval; G0 and gamma 0 asserted, so the head sees the codeword itself)."""
    head = model.codon_heads[m]; head.eval()
    with torch.no_grad():
        a = head(C_m.float())["base_indices"]
        b = head.decode_codeword(C_m.float()).argmax(-1)
    assert torch.equal(a, b), "codon head forward and decode_codeword disagree"
    return (a[:, 0] * 16 + a[:, 1] * 4 + a[:, 2]).long()


def main():
    import ema_diag as ED                                     # worktree modules (asserted there), tokens / encode / sub helpers
    MS, DL, TR = ED.MS, ED.DL, ED.TR
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--identity", action="store_true"); a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    assert float(getattr(args, "adapter_dropout", 0.0)) == 0.0 and not bool(getattr(args, "use_gumbel_softmax", False)), "train-mode forward must be deterministic"
    assert str(args.vq_distance_mode) == "euclidean" and bool(args.disable_global_gate) and float(args.codon_residual_gamma) == 0.0, "metric / G0 / gamma"
    assert str(getattr(args, "codon_input_source", "quantized")) == "quantized" and not bool(getattr(args, "quant_center_local", False))
    model = MS.SigLIP2SemanticOTModel(args); ck = os.path.join(a.result_dir, "model_state_dict.pth")
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(model, ck, args); model.eval()
    assert bool(model.quantizer.get_effective_active_mask().all()), "an inactive codeword exists: the patch would ignore the mask"
    assert len(model.codon_heads) == 5
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from val_split import carve_val_indices, get_train_labels
    from evaluation_siglip2 import evaluate_retrieval, resolve_map_at_r
    opt_idx, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    opt = opt_idx.tolist(); perm = np.random.default_rng(0).permutation(len(opt)); A = np.sort(perm[: len(opt) // 2]); B = np.sort(perm[len(opt) // 2:])
    h = lambda x: hashlib.sha256(np.asarray(x, dtype=np.int64).tobytes()).hexdigest()[:16]
    C0 = model.quantizer.get_effective_codebooks().detach().float().clone()
    Zt, It, mt = tokens(model, trainset, opt, "Tp"); Zd, Id, md = tokens(model, trainset, opt, "D")
    assert mt == ["text"] and "text" not in md and Zt.shape == Zd.shape and Zt.shape[0] == len(opt), (mt, md, Zt.shape, Zd.shape)
    for m in LOCAL:                                           # the model's own indices = the hard euclidean rule used here
        assert torch.equal(It[:, m].long(), nearest(Zt[:, m], C0[m])) and torch.equal(Id[:, m].long(), nearest(Zd[:, m], C0[m])), m
    out = {"result_dir": a.result_dir, "identity": a.identity, "routing_modes": {"Tp": mt, "D": md}, "N_opt": len(opt), "half_A": int(len(A)),
           "half_B": int(len(B)), "ids": {"opt": h(opt), "A": h(A), "B": h(B), "val": h(val_idx)}, "slots": {}}
    Crcp, Crcd = C0.clone(), C0.clone()
    for m in LOCAL:
        if a.identity:                                        # control: centres stay C0; only the teacher support is recorded
            cnt = torch.bincount(nearest(Zt[A, m], C0[m]), minlength=C0.shape[1]).float(); r = {}
        else:
            Crcp[m], Crcd[m], cnt, ag = r0_slot(Zt[A, m], Zd[A, m], Zt[B, m], Zd[B, m], C0[m])
            t0, t1 = codon_table(model, C0[m], m), codon_table(model, Crcp[m], m)
            u0, u1 = nearest(Zd[B, m], C0[m]).unique(), nearest(Zd[B, m], Crcp[m]).unique()
            r = {"agreement_B": ag, "codon": {"codewords_codon_changed": float((t0 != t1).float().mean()), "used_codewords_B_CURRENT": int(len(u0)),
                 "used_codewords_B_RCP": int(len(u1)), "codewords_per_codon_B_CURRENT": len(u0) / max(1, len(t0[u0].unique())),
                 "codewords_per_codon_B_RCP": len(u1) / max(1, len(t1[u1].unique()))}}
        r["teacher_support_A"] = {"cells_0": int((cnt == 0).sum()), "cells_1": int((cnt == 1).sum()), "cells_lt5": int((cnt < 5).sum())}
        out["slots"][m] = r
    mk = lambda idx: torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, list(idx)), batch_size=args.batch_size, shuffle=False, num_workers=0)
    qorig = MS.SemanticCodebookQuantizer.forward; state = {"C": None, "calls": 0}

    def qfwd(self, z):
        o = qorig(self, z)
        if state["C"] is None or self.training:
            return o
        o = dict(o); idx = o["codebook_indices"].clone(); qt = o["quantized_tokens_raw"].clone()
        for m in LOCAL:
            Cm = state["C"][m].to(z.device); j = torch.cdist(z[:, m].float(), Cm.float()).argmin(1)
            idx[:, m] = j; qt[:, m] = Cm[j].to(qt.dtype)
        o["codebook_indices"] = idx; o["quantized_tokens_raw"] = qt; o["quantized_tokens"] = qt; state["calls"] += 1
        return o
    MS.SemanticCodebookQuantizer.forward = qfwd
    dm = str(getattr(args, "dna_distance_mode", "base")); R = resolve_map_at_r(args.dataset)
    ev = lambda q, db: float(evaluate_retrieval(q, db, distance_mode=dm, precision_at_k_list=(1,), map_at_r=R)["mAP_at_R"])
    out["map_at_r"] = {"configured_R": R, "DB_half_B": int(len(B)), "effective_R_half_B": int(min(R, len(B))) if R else None, "DB_all": len(opt)}
    ret, codes = {}, {}
    variants = (("CURRENT", None), ("IDENTITY", C0), ("COLLAPSED_NEG", None)) if a.identity else (("CURRENT", None), ("RCP", Crcp), ("RCD_A_ref", Crcd))
    for lab, C in variants:
        if lab == "COLLAPSED_NEG":                            # negative: every slot-1 centre = C0[1, 0] (a value change; a permutation would not change codons)
            C = C0.clone(); C[1] = C0[1, :1].expand_as(C0[1])
        state["C"] = C; ext_q = ED.encode(model, mk(val_idx.tolist()))
        if lab == "COLLAPSED_NEG":
            codes[lab] = ext_q["base_indices"]; continue
        ext_db = ED.encode(model, mk(opt)); codes[lab] = (ext_q["base_indices"], ext_db["base_indices"])
        dbB = ED.sub(ext_db, B)
        ret[lab] = {"mAP_DB_half_B": ev(ext_q, dbB), **{f"half_B_{k}": v for k, v in pair_stats(dbB["base_indices"]).items()}}
        if lab == "CURRENT":
            ret[lab]["mAP_DB_all"] = ev(ext_q, ext_db)
    MS.SemanticCodebookQuantizer.forward = qorig
    out["retrieval_BIOG"] = ret; out["patched_quantizer_calls"] = state["calls"]
    if a.identity:
        out["identity_exact"] = bool(all(np.array_equal(x, y) for x, y in zip(codes["CURRENT"], codes["IDENTITY"])))
        out["negative_changes_codes"] = bool(not np.array_equal(codes["COLLAPSED_NEG"], codes["CURRENT"][0]))
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("[rcp]", json.dumps({k: out[k] for k in ("identity", "routing_modes", "patched_quantizer_calls")}), json.dumps(ret), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        r = selftest(); print(f"[rcp selftest] {sum(r)} of {len(r)} passed: {r}", flush=True); sys.exit(0 if all(r) else 1)
    main()
