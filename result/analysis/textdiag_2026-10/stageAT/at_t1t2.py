"""(2026-12-02, user order "T1/T2 진단을 해보자") Training-free T1 / T2 diagnostics of the caption-free student router on ONE fixed
checkpoint. Pre-registration: stageAT/PREREGISTRATION_T1T2.md. Validation rows only; no source edit, no training.
For every batch and every variant a FRESH deep copy of the loaded model runs one training-mode forward with captions (dropout off,
same RNG state for every variant), so the caption teacher is computed as in training and the student's own plan
(free_plan_premask / free_plan_agree) is computed by the model itself. Only the student read (FreeAnchorRouter.forward) is replaced:
  A<alpha>: logits * alpha (alpha 0 = uniform attention over valid patches);
  T2post / T2pre: attention := teacher post-mask / pre-mask plan column m normalised over patches (from the A1 forward of the batch);
  T2stu: the T2 pooling path fed the student's own A1 attention (arithmetic control).
Gates G1-G5 as pre-registered; a failed gate exits non-zero after writing the record.
v2 (2026-12-02, before the main run, after a smoke whose numbers were not read): G2 vs the original method; mask recorded;
pc of u = sum w LN(k), of W_v u and of q + W_v u for every variant; teacher column masses; teacher config recorded.
Usage: at_t1t2.py --ckpt_dir RUN/epoch_ckpt/eXXX --out OUT.npz"""
import argparse, copy, hashlib, json, math, os, sys, time
WT = "/home/yschoi/gdna_textdiag"; TD = os.path.join(WT, "result/analysis/textdiag_2026-10")
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, os.path.join(TD, "stageRA"))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F  # noqa: E402
import model_siglip2 as MS, dataloaders as DL, train_siglip2 as TR  # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch  # noqa: E402
from slot_role_probe import parse_args_txt  # noqa: E402
from val_split import carve_val_indices, get_train_labels  # noqa: E402
from torch.utils.data import Subset, DataLoader  # noqa: E402
for _m in (MS, DL, TR):
    assert _m.__file__.startswith(WT + "/"), _m.__file__

ALPHAS = {"A0": 0.0, "A1": 1.0, "A2": 2.0, "A4": 4.0, "A8": 8.0}
VARIANTS = ["A1", "A0", "A2", "A4", "A8", "T2post", "T2pre", "T2stu"]
TOL = 1e-3


def digest(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def pair_cos_rows(A):                      # A [B, L, D] -> [B] mean pairwise cos over slot pairs
    a = F.normalize(A.double(), dim=-1); G = torch.einsum("bmd,bkd->bmk", a, a)
    iu = torch.triu_indices(A.shape[1], A.shape[1], 1)
    return G[:, iu[0], iu[1]].mean(-1)


def eff_and_overlap(W):                    # W [B, L, N] rows sum to 1 -> eff [B, L], overlap [B]
    Wd = W.double(); ent = -(Wd * Wd.clamp_min(1e-30).log()).sum(-1); eff = ent.exp()
    iu = torch.triu_indices(W.shape[1], W.shape[1], 1)
    ov = torch.minimum(Wd[:, iu[0]], Wd[:, iu[1]]).sum(-1).mean(-1)
    return eff, ov


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); assert not os.path.exists(a.out), a.out
    args = parse_args_txt(os.path.join(a.ckpt_dir, "args.txt")); assert args.hash_target_mode == "siglip_cos"
    assert args.free_router == "anchors" and args.axis_center == "none" and float(args.anchor_ss_p_end) == 0.0
    assert float(args.anchor_ss_p_start) == 0.0 and not args.route_global_text and not args.use_null_centroid
    assert args.routing_dustbin_kappa in (None, "None")            # teacher plan = the 4 local caption columns only
    dev = "cuda"; args.device = dev; args.lambda_mec = 0.0; torch.manual_seed(0)
    model = MS.SigLIP2SemanticOTModel(args)
    ck = os.path.join(a.ckpt_dir, "model_state_dict.pth")
    res = model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
    assert not [k for k in res.missing_keys if "backbone." not in k] and not res.unexpected_keys
    apply_inference_epoch(model, ck, args); model.to(dev).eval(); assert model.free_router is not None
    d0 = digest(model); tm0 = copy.deepcopy(model)
    trainset, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
        test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False, return_index=True,
        return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
        siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    _, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    dl = DataLoader(Subset(trainset, val_idx.tolist()), batch_size=64, shuffle=False, num_workers=0, drop_last=False)

    gates = {"G2_A1_vs_unpatched": 0.0, "G3_teacher_identical": True, "G4_A0_pooled_equal": 0.0, "G5_T2stu_vs_A1": 0.0,
             "G5_T2_weight_sum": 0.0}
    acc = {v: {k: [] for k in ("pc", "pc_u", "pc_Wvu", "ct", "ct_slot", "agree", "eff", "ov", "plan_eff_slots")} for v in VARIANTS}
    acc_ref = {k: [] for k in ("pc_T", "T_eff", "T_ov", "Tpre_eff", "Tpre_ov", "pc_rawLN_A1", "pc_rawLN_T2post", "S_A1", "has_text",
                               "Tpost_colmass", "Tpre_colmass")}
    n_mask_none = [0, 0]                                   # [calls with mask None, all calls]
    t0 = time.time()

    def run_variant(vt, vg, tp, ht, rs, rsc, read):
        tm = copy.deepcopy(tm0); tm.train()
        for mod in tm.modules():
            if isinstance(mod, nn.Dropout):
                mod.eval()
        fr = tm.free_router; REC = {}

        def fwd(keys, mask=None):
            x = fr.norm(keys.to(fr.queries.dtype))
            logits = torch.einsum("md,bnd->bmn", fr.queries, F.linear(x, fr.w_k)) / math.sqrt(fr.dim)
            REC["unpatched"] = type(fr).forward(fr, keys, mask)                    # the original method, same keys and mask
            REC["mask_none"] = mask is None
            w = read(logits, mask)
            REC["w"] = w; REC["x"] = x
            out = fr.queries.unsqueeze(0) + torch.bmm(w, F.linear(x, fr.w_v))
            REC["S"] = out; REC["pooled"] = torch.bmm(w, F.linear(x, fr.w_v)); REC["u"] = torch.bmm(w, x)
            return out
        fr.forward = fwd
        torch.set_rng_state(rs); torch.cuda.set_rng_state_all(rsc)
        with torch.no_grad():
            o = tm(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=vt,
                   cached_visual_global=vg, cached_text_part_raw=tp, cached_has_text=ht)
        assert o["routing_mode"] == "text"
        r = {k: (o[k].detach() if torch.is_tensor(o[k]) else o[k]) for k in
             ("free_teacher_anchors", "routing_matrix_premask", "local_routing_matrix", "free_plan_agree", "free_plan_premask")}
        del tm
        return r, REC

    def alpha_read(al):
        def rd(logits, mask):
            lg = logits * al
            if mask is not None:
                lg = lg.masked_fill(~mask.to(torch.bool).unsqueeze(1), -float("inf"))
            return lg.softmax(-1)
        return rd

    for bi_, batch in enumerate(dl):
        vt = batch["cached_visual_tokens_raw"].to(dev); vg = batch["cached_visual_global"].to(dev)
        tp = batch["cached_text_part_raw"].to(dev); ht = batch["has_text"].to(dev)
        rs = torch.get_rng_state(); rsc = torch.cuda.get_rng_state_all()
        res = {}
        r1, R1 = run_variant(vt, vg, tp, ht, rs, rsc, alpha_read(1.0)); res["A1"] = (r1, R1)
        gates["G2_A1_vs_unpatched"] = max(gates["G2_A1_vs_unpatched"], float((R1["S"] - R1["unpatched"]).abs().max()))
        Tpre = r1["routing_matrix_premask"].float(); Tpost = r1["local_routing_matrix"].float()       # [B, N, L]
        assert Tpre.shape == Tpost.shape and Tpre.shape[1] == R1["x"].shape[1] and Tpre.shape[2] == 4, (Tpre.shape, R1["x"].shape)
        Wpost = (Tpost / Tpost.sum(1, keepdim=True).clamp_min(1e-12)).transpose(1, 2)               # [B, L, N]
        Wpre = (Tpre / Tpre.sum(1, keepdim=True).clamp_min(1e-12)).transpose(1, 2)
        gates["G5_T2_weight_sum"] = max(gates["G5_T2_weight_sum"], float((Wpost.sum(-1) - 1).abs().max()), float((Wpre.sum(-1) - 1).abs().max()))
        Wstu = R1["w"].detach().clone()
        reads = {"A0": alpha_read(0.0), "A2": alpha_read(2.0), "A4": alpha_read(4.0), "A8": alpha_read(8.0),
                 "T2post": (lambda lg, m: Wpost.to(lg.dtype)), "T2pre": (lambda lg, m: Wpre.to(lg.dtype)),
                 "T2stu": (lambda lg, m: Wstu.to(lg.dtype))}
        for v, rd in reads.items():
            rv, Rv = run_variant(vt, vg, tp, ht, rs, rsc, rd); res[v] = (rv, Rv)
            same = (torch.equal(rv["free_teacher_anchors"], r1["free_teacher_anchors"])
                    and torch.equal(rv["routing_matrix_premask"], r1["routing_matrix_premask"])
                    and torch.equal(rv["local_routing_matrix"], r1["local_routing_matrix"]))
            gates["G3_teacher_identical"] = gates["G3_teacher_identical"] and bool(same)
        P0 = res["A0"][1]["pooled"]
        gates["G4_A0_pooled_equal"] = max(gates["G4_A0_pooled_equal"], float((P0 - P0[:, :1]).abs().max()))
        gates["G5_T2stu_vs_A1"] = max(gates["G5_T2stu_vs_A1"], float((res["T2stu"][1]["S"] - R1["S"]).abs().max()))
        T = r1["free_teacher_anchors"].float()
        for v in VARIANTS:
            rv, Rv = res[v]; S = Rv["S"].float()
            n_mask_none[0] += int(Rv["mask_none"]); n_mask_none[1] += 1
            cs = F.cosine_similarity(S.double(), T.double(), dim=-1)                                   # [B, L]
            eff, ov = eff_and_overlap(Rv["w"].float())
            sp = rv["free_plan_premask"].double(); sp = sp / sp.sum(-1, keepdim=True).clamp_min(1e-30)
            has = rv["free_plan_premask"].sum(-1) > 0
            pe = (-(sp * sp.clamp_min(1e-30).log()).sum(-1)).exp()
            pe = (pe * has).sum(-1) / has.sum(-1).clamp_min(1)
            for k, val in (("pc", pair_cos_rows(S)), ("pc_u", pair_cos_rows(Rv["u"].float())), ("pc_Wvu", pair_cos_rows(Rv["pooled"].float())),
                           ("ct", cs.mean(-1)), ("ct_slot", cs), ("agree", rv["free_plan_agree"].double()),
                           ("eff", eff), ("ov", ov), ("plan_eff_slots", pe)):
                acc[v][k].append(val.cpu().numpy())
        eT, oT = eff_and_overlap(Wpost); ePre, oPre = eff_and_overlap(Wpre)
        x = R1["x"].float()
        for k, val in (("pc_T", pair_cos_rows(T)), ("T_eff", eT), ("T_ov", oT), ("Tpre_eff", ePre), ("Tpre_ov", oPre),
                       ("pc_rawLN_A1", pair_cos_rows(torch.bmm(Wstu.float(), x))), ("pc_rawLN_T2post", pair_cos_rows(torch.bmm(Wpost, x))),
                       ("S_A1", R1["S"].float().half()), ("has_text", ht),
                       ("Tpost_colmass", Tpost.sum(1)), ("Tpre_colmass", Tpre.sum(1))):
            acc_ref[k].append(val.cpu().numpy())
        print(f"batch {bi_}/{len(dl)} {time.time() - t0:.0f}s", flush=True)

    out = {f"{v}__{k}": np.concatenate(acc[v][k]) for v in VARIANTS for k in acc[v]}
    out.update({k: np.concatenate(v) for k, v in acc_ref.items()}); out["val_idx"] = np.asarray(val_idx)
    gates["G1_state_unchanged"] = digest(model) == d0
    ok = (gates["G1_state_unchanged"] and gates["G2_A1_vs_unpatched"] < TOL and gates["G3_teacher_identical"]
          and gates["G4_A0_pooled_equal"] < TOL and gates["G5_T2stu_vs_A1"] < TOL and gates["G5_T2_weight_sum"] < 1e-4)
    summ = {v: {k: float(np.mean(out[f"{v}__{k}"])) for k in ("pc", "pc_u", "pc_Wvu", "ct", "agree", "ov", "plan_eff_slots")} for v in VARIANTS}
    for v in VARIANTS:
        summ[v]["eff_per_slot"] = [round(float(x), 1) for x in out[f"{v}__eff"].mean(0)]
        summ[v]["ct_per_slot"] = [round(float(x), 3) for x in out[f"{v}__ct_slot"].mean(0)]
    ref = {k: float(np.mean(out[k])) for k in ("pc_T", "T_ov", "Tpre_ov", "pc_rawLN_A1", "pc_rawLN_T2post")}
    ref["T_eff_per_slot"] = [round(float(x), 1) for x in out["T_eff"].mean(0)]
    ref["Tpre_eff_per_slot"] = [round(float(x), 1) for x in out["Tpre_eff"].mean(0)]
    rec = {"ckpt": ck, "ckpt_sha256": hashlib.sha256(open(ck, "rb").read()).hexdigest(), "n_val": int(len(val_idx)),
           "gates": gates, "gates_ok": bool(ok), "student_mask_none_calls": n_mask_none,
           "teacher_config": {"anchor_ss_p_end": float(args.anchor_ss_p_end), "anchor_ss_source": args.anchor_ss_source,
                              "axis_center": args.axis_center, "route_global_text": bool(args.route_global_text),
                              "use_null_centroid": bool(args.use_null_centroid), "routing_dustbin_kappa": args.routing_dustbin_kappa},
           "n_rows_without_text": int((~out["has_text"].astype(bool)).sum()),
           "n_zero_mass_slots_post": int((out["Tpost_colmass"] <= 1e-8).sum()), "n_zero_mass_slots_pre": int((out["Tpre_colmass"] <= 1e-8).sum()), "summary": summ, "reference": ref, "seconds": round(time.time() - t0, 1)}
    np.savez_compressed(a.out, **out); json.dump(rec, open(os.path.splitext(a.out)[0] + ".json", "x"), indent=1)
    print(json.dumps({"gates": gates, "gates_ok": ok, "seconds": rec["seconds"]}))
    if not ok:
        sys.exit(3)


if __name__ == "__main__":
    main()
