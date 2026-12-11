"""RO / TSOT mechanism readouts (descriptive; stageRO/DESIGN_RO_TSOT.md "Mechanism" + Amendment 1 item 3) on ONE fixed checkpoint.
Based on stageAT/at_t1t2.py (PREREGISTRATION_T1T2.md): the A1 / unpatched reading only -- NOTHING is patched. The model's own
FreeAnchorRouter.forward (model_siglip2.py) runs in both forwards; a forward HOOK only records its output. So the tool works for the
shared readout (W_v) and for the RO per-slot low-rank readout (W_c / W_o) alike. Validation rows only (carve_val_indices on the train
split, as sr_codes.py / at_t1t2.py); CPU; no source edit, no training, no gradient.
Per batch:
  deployed forward  the loaded model in eval mode WITHOUT captions = the extraction call (routing_mode 'free_router'): student anchors
                    (free_anchor_tokens) and the deployed plan (local_routing_matrix).
  teacher forward   a FRESH deep copy of the loaded model in training mode (dropout off, torch.manual_seed(0) before every batch) WITH
                    captions, as in training (routing_mode 'text'): caption (teacher) anchors free_teacher_anchors,
                    routing_matrix_premask, the post-mask target, the student plan free_plan_premask and the model's free_plan_agree.
Plan tensors, by what they are (verified at the source: model_siglip2.py 6339-6372 / 6386-6399 / 7239-7246, loss_siglip2.py 3555-3591):
  routing_matrix_premask = the PRE-SPARSE ENTROPIC teacher plan (also for TSOT: the sparse solver does not replace it).
  postmask target        = what the plan-distillation loss uses with --plan_distill_target postmask: routing_matrix_with_null when the
                           model publishes it (dustbin; not used in these runs), else local_routing_matrix of the caption-routed forward =
                           entropic UOT + confidence-adaptive top-p for base / RO, the quadratic sparse UOT plan for TSOT.
  free_plan_premask      = the student's entropic plan (the student side of the distillation; never sparse).
Measures (per validation row; aggregated over rows with a caption unless stated):
  pc_dep       mean pairwise cosine of the 4 DEPLOYED student anchors (6 local slot pairs); also over ALL validation rows
  pc_T         mean pairwise cosine of the 4 teacher (caption) anchors
  ct           cos(student anchor m, teacher anchor m), mean over the 4 slots (student = the teacher forward's own student call)
  agree_pre    the model's free_plan_agree: share of patches whose top slot under free_plan_premask equals the top slot under
               routing_matrix_premask, over patches with premask teacher mass > 0 (labelled: agreement with the ENTROPIC pre-mask
               plan, NOT with the sparse TSOT target)
  agree_post   the same top-slot agreement against the POSTMASK TARGET the loss uses. Normalisation: each target row divided by its
               sum over the 4 local slots (argmax unchanged; the loss's KL uses the same row normalisation). Valid rows = the loss's
               rows: target row mass > 0 and the image has a caption. Coverage = #valid rows / #patches with premask teacher mass > 0,
               reported per image and pooled. Ties inside a row resolve to the lowest slot index (torch.argmax).
  kl_post      per-image macro KL: the loss's row-normalised per-patch KL(target_n || student_n), averaged over the valid patches
               WITHIN each image, then over images (descriptive). It is NOT the pooled-valid-patch training-loss scalar.
  patch share  per slot: column mass of the deployed plan (eval) and of the postmask target, divided by the row total
Gates (exit 3 after writing the record if any fails): G1 model state digest unchanged; G2 the class forward of model.free_router is
model_siglip2.FreeAnchorRouter.forward with no instance-level override, the hook fired once per forward, and the deployed
free_anchor_tokens equal the hooked output exactly; G3 routing_mode = 'free_router' (deployed) / 'text' (teacher) for every batch;
G4 the built readout / TSOT flag equal the manifest expectation (--expect_readout, --expect_tsot); G5 free_plan_agree recomputed from
the two premask tensors equals the model's value on supported images (|diff| <= 1e-6); G6 every anchor / plan tensor finite, every
plan mass >= 0, and every reported / recomputed agreement and KL finite on supported images (corrupt numbers fail the record and the
stream; legitimate sparse zero rows are NA with counts, no coverage threshold).
A lower anchor cosine or a higher agreement is not success by itself (descriptive readout, not an endpoint).
Usage: ro_mech.py --ckpt_dir RUN/epoch_ckpt/eXXX --expect_readout shared|per_slot_lowrank --expect_tsot 0|1 --out OUT.json"""
import sys
sys.dont_write_bytecode = True     # the runner starts this tool with -I, which ignores PYTHONDONTWRITEBYTECODE
import argparse
import copy
import hashlib
import json
import math
import os
import time

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT)
sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import model_siglip2 as MS  # noqa: E402
import dataloaders as DL  # noqa: E402
import train_siglip2 as TR  # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch  # noqa: E402
from slot_role_probe import parse_args_txt  # noqa: E402
from val_split import carve_val_indices, get_train_labels  # noqa: E402
from torch.utils.data import Subset, DataLoader  # noqa: E402
for _m in (MS, DL, TR):
    assert _m.__file__.startswith(WT + "/"), _m.__file__

TOL_AGREE = 1e-6


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def digest(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def pair_cos_rows(A):
    """A [B, L, D] -> [B] mean pairwise cosine over the L(L-1)/2 slot pairs (at_t1t2.pair_cos_rows)."""
    a = F.normalize(A.double(), dim=-1)
    G = torch.einsum("bmd,bkd->bmk", a, a)
    iu = torch.triu_indices(A.shape[1], A.shape[1], 1)
    return G[:, iu[0], iu[1]].mean(-1)


def top_slot_agreement(target, student, valid):
    """target / student [B, N, L], valid [B, N] bool -> per image share of valid patches whose argmax slot agrees ([B]; NaN when an
    image has no valid patch) and the per-image valid counts."""
    same = (target.argmax(dim=-1) == student.argmax(dim=-1)) & valid
    nv = valid.sum(dim=-1)
    agree = torch.where(nv > 0, same.sum(dim=-1).double() / nv.clamp_min(1).double(), torch.full_like(nv, float("nan"), dtype=torch.float64))
    return agree, nv


def loss_kl_rows(target, student, valid):
    """loss_siglip2 plan-distillation KL per patch (rows normalised over L), mean over valid rows per image ([B], NaN if none)."""
    t, s = target.double(), student.double()
    tn = t / t.sum(-1, keepdim=True).clamp_min(1e-12)
    sn = s / s.sum(-1, keepdim=True).clamp_min(1e-12)
    kl = (tn * (tn.clamp_min(1e-12).log() - sn.clamp_min(1e-12).log())).sum(-1)
    nv = valid.sum(-1)
    return torch.where(nv > 0, (kl * valid).sum(-1) / nv.clamp_min(1), torch.full_like(nv, float("nan"), dtype=torch.float64))


def col_share(P):
    """P [B, N, L] -> [B, L] column mass / total mass (NaN when the plan is empty)."""
    c = P.double().sum(1)
    tot = c.sum(-1, keepdim=True)
    return torch.where(tot > 0, c / tot.clamp_min(1e-30), torch.full_like(c, float("nan")))


def tensor_problems(anchors, plans):
    """(audit_RO_TSOT_score_package_20261203) validated BEFORE any comparison, mask, argmax or mean: every anchor tensor finite; every
    plan tensor finite with non-negative mass ('sane' = finite and >= 0; no threshold on the amount). Returns the problems ([] = valid).
    A legitimate sparse zero row (all-zero mass) is valid here; it is reported later as zero coverage / NA with its count."""
    bad = []
    for n, t in anchors.items():
        if not bool(torch.isfinite(t).all()):
            bad.append(f"{n}: non-finite values")
    for n, t in plans.items():
        if not bool(torch.isfinite(t).all()):
            bad.append(f"{n}: non-finite mass")
        elif bool((t < 0).any()):
            bad.append(f"{n}: negative mass")
    return bad


def agreement_problems(reported, ag_pre, n_pre, ag_post, n_post, kl):
    """On SUPPORTED images (n > 0 valid patches) the reported free_plan_agree, the recomputed agreements and the KL must be finite; an image
    without a supported patch keeps NaN (= NA) and is counted, never failed."""
    bad = []
    sp, sq = n_pre > 0, n_post > 0
    for n, v, m in (("free_plan_agree (reported)", reported, sp), ("agree_pre (recomputed)", ag_pre, sp), ("agree_post", ag_post, sq),
                    ("kl_post", kl, sq)):
        if not bool(torch.isfinite(v.double()[m]).all()):
            bad.append(f"{n}: non-finite on a supported image")
    return bad


def nanmean(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.nanmean(x)) if np.isfinite(x).any() else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--expect_readout", required=True, choices=("shared", "per_slot_lowrank"))
    ap.add_argument("--expect_tsot", required=True, choices=("0", "1"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_batches", type=int, default=0, help="test hook only (0 = all validation rows)")
    a = ap.parse_args(argv)
    assert a.out.endswith(".json") and not os.path.exists(a.out) and not os.path.exists(a.out[:-5] + ".npz"), a.out
    args = parse_args_txt(os.path.join(a.ckpt_dir, "args.txt"))
    assert args.hash_target_mode == "siglip_cos"
    assert args.free_router == "anchors" and args.axis_center == "none" and float(args.anchor_ss_p_end) == 0.0
    assert float(args.anchor_ss_p_start) == 0.0 and not args.route_global_text and not args.use_null_centroid
    assert args.routing_dustbin_kappa in (None, "None")            # postmask target = local_routing_matrix (no dustbin column)
    dev = "cpu"
    args.device = dev
    args.lambda_mec = 0.0
    torch.manual_seed(0)
    model = MS.SigLIP2SemanticOTModel(args)
    ck = os.path.join(a.ckpt_dir, "model_state_dict.pth")
    res = model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
    assert not [k for k in res.missing_keys if "backbone." not in k] and not res.unexpected_keys
    apply_inference_epoch(model, ck, args)
    model.to(dev).eval()
    fr = model.free_router
    assert fr is not None
    gates = {}
    gates["G4_readout_as_expected"] = fr.readout == a.expect_readout
    gates["G4_tsot_flag_as_expected"] = bool(getattr(model, "routing_sparse_ot_teacher_only", False)) == (a.expect_tsot == "1")
    gates["G2_class_forward_is_model_siglip2"] = (type(fr) is MS.FreeAnchorRouter and type(fr).forward is MS.FreeAnchorRouter.forward
                                                  and os.path.realpath(MS.FreeAnchorRouter.forward.__code__.co_filename) == os.path.realpath(MS.__file__)
                                                  and "forward" not in vars(fr))
    d0 = digest(model)
    tm0 = copy.deepcopy(model)
    trainset, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
                                     test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False,
                                     return_index=True, return_paired_aug_img=True,
                                     qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
                                     siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    _, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    dl = DataLoader(Subset(trainset, val_idx.tolist()), batch_size=64, shuffle=False, num_workers=0, drop_last=False)
    HOOK = []
    hk = fr.register_forward_hook(lambda mod, inp, outp: HOOK.append(outp.detach().clone()))
    acc = {k: [] for k in ("pc_dep", "pc_T", "pc_stu_train", "ct", "agree_pre", "agree_pre_recomputed", "agree_post", "n_valid_post",
                           "n_premask_rows", "kl_post", "has_text", "share_dep", "share_post", "ct_slot")}
    gates.update({"G2_hook_once_and_equal": True, "G3_routing_modes": True})
    max_dep_train_diff, max_agree_diff, n_batches = 0.0, 0.0, 0
    numeric = []
    t0 = time.time()
    for bi, batch in enumerate(dl):
        if a.max_batches and bi >= a.max_batches:
            break
        vt = batch["cached_visual_tokens_raw"].to(dev); vg = batch["cached_visual_global"].to(dev)
        tp = batch["cached_text_part_raw"].to(dev); ht = batch["has_text"].to(dev).bool()
        HOOK.clear()
        with torch.no_grad():
            oe = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=vt,
                       cached_visual_global=vg, cached_text_part_raw=None, cached_has_text=None)
        gates["G3_routing_modes"] &= oe["routing_mode"] == "free_router"
        S_dep = oe["free_anchor_tokens"].detach()
        gates["G2_hook_once_and_equal"] &= len(HOOK) == 1 and torch.equal(HOOK[0], S_dep)
        tm = copy.deepcopy(tm0)
        tm.train()
        for mod in tm.modules():
            if isinstance(mod, nn.Dropout):
                mod.eval()
        torch.manual_seed(0)
        with torch.no_grad():
            o = tm(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=vt,
                   cached_visual_global=vg, cached_text_part_raw=tp, cached_has_text=ht)
        del tm
        gates["G3_routing_modes"] &= o["routing_mode"] == "text"
        T = o["free_teacher_anchors"].float()
        S_tr = o["free_anchor_tokens"].float()
        pre = o["routing_matrix_premask"].float()
        tgt = o["routing_matrix_with_null"] if o.get("routing_matrix_with_null") is not None else o["local_routing_matrix"]
        tgt = tgt.float()
        stu = o["free_plan_premask"].float()
        dep_plan = oe["local_routing_matrix"].float()
        assert pre.shape == tgt.shape == stu.shape and pre.shape[-1] == 4, (pre.shape, tgt.shape, stu.shape)
        probs = tensor_problems({"deployed student anchors": S_dep, "teacher-forward student anchors": S_tr, "teacher anchors": T},
                                {"routing_matrix_premask": pre, "postmask target": tgt, "free_plan_premask": stu, "deployed plan": dep_plan})
        if probs:
            numeric += [f"batch {bi}: {x}" for x in probs]
            break
        fpa = o["free_plan_agree"].double()
        max_dep_train_diff = max(max_dep_train_diff, float((S_dep.float() - S_tr).abs().max()))
        has_pre = pre.sum(-1) > 0
        ag_pre, n_pre = top_slot_agreement(pre, stu, has_pre)
        valid = (tgt.sum(-1) > 0) & ht.unsqueeze(-1)
        ag_post, n_post = top_slot_agreement(tgt, stu, valid)
        kl_b = loss_kl_rows(tgt, stu, valid)
        probs = agreement_problems(fpa, ag_pre, n_pre, ag_post, n_post, kl_b)
        if probs:
            numeric += [f"batch {bi}: {x}" for x in probs]
            break
        if bool((n_pre > 0).any()):
            max_agree_diff = max(max_agree_diff, float((ag_pre - fpa)[n_pre > 0].abs().max()))
        cs = F.cosine_similarity(S_tr.double(), T.double(), dim=-1)
        for k, v in (("pc_dep", pair_cos_rows(S_dep)), ("pc_T", pair_cos_rows(T)), ("pc_stu_train", pair_cos_rows(S_tr)), ("ct", cs.mean(-1)),
                     ("ct_slot", cs), ("agree_pre", fpa), ("agree_pre_recomputed", ag_pre), ("agree_post", ag_post),
                     ("n_valid_post", n_post), ("n_premask_rows", n_pre), ("kl_post", kl_b), ("has_text", ht),
                     ("share_dep", col_share(dep_plan)), ("share_post", col_share(tgt))):
            acc[k].append(v.detach().cpu().numpy())
        n_batches += 1
        print(f"batch {bi}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
    hk.remove()
    gates["G1_state_unchanged"] = digest(model) == d0
    gates["G6_numeric_valid"] = not numeric
    if numeric:                                   # corrupt numbers: no summary, no npz; the record names the problems; exit 3
        rec = {"schema": "ro_mech/1", "ckpt": ck, "ckpt_sha256": sha(ck), "gates": gates, "gates_ok": False, "summary": None,
               "numeric_problems": numeric[:50], "n_batches_completed": n_batches, "seconds": round(time.time() - t0, 1)}
        with open(a.out, "x") as f:
            json.dump(rec, f, indent=1, allow_nan=False, default=float)
        print(json.dumps({"gates_ok": False, "numeric_problems": numeric[:5]}))
        return 3
    R = {k: np.concatenate(v) for k, v in acc.items()}
    gates["G5_free_plan_agree_recomputed"] = max_agree_diff <= TOL_AGREE
    ok = all(v is True for v in gates.values())
    h = R["has_text"].astype(bool)
    npre, npost = R["n_premask_rows"][h].astype(np.float64), R["n_valid_post"][h].astype(np.float64)
    summ = {"pc_dep_all_rows": nanmean(R["pc_dep"]), "pc_dep": nanmean(R["pc_dep"][h]), "pc_T": nanmean(R["pc_T"][h]),
            "pc_student_teacher_forward": nanmean(R["pc_stu_train"][h]), "ct": nanmean(R["ct"][h]),
            "ct_per_slot": [nanmean(R["ct_slot"][h][:, m]) for m in range(R["ct_slot"].shape[1])],
            "agree_pre": nanmean(R["agree_pre"][h]), "agree_post": nanmean(R["agree_post"][h]), "kl_post": nanmean(R["kl_post"][h]),
            "post_valid_row_coverage_pooled": float(npost.sum() / npre.sum()) if npre.sum() else None,
            "post_valid_row_coverage_mean_per_image": nanmean(np.where(npre > 0, npost / np.maximum(npre, 1), np.nan)),
            "images_with_no_valid_post_row": int((npost == 0).sum()),
            "patch_share_deployed": [nanmean(R["share_dep"][:, m]) for m in range(4)],
            "patch_share_postmask_target": [nanmean(R["share_post"][h][:, m]) for m in range(4)]}
    rec = {"schema": "ro_mech/1", "ckpt": ck, "ckpt_sha256": sha(ck), "args_sha256": sha(os.path.join(a.ckpt_dir, "args.txt")),
           "device": dev, "n_val": int(len(val_idx)), "n_rows_read": int(h.size), "n_batches": n_batches,
           "n_rows_with_caption": int(h.sum()), "n_rows_without_caption": int((~h).sum()),
           "readout": fr.readout, "tsot_teacher_only": bool(getattr(model, "routing_sparse_ot_teacher_only", False)),
           "postmask_target_tensor": "local_routing_matrix (no routing_matrix_with_null in these runs)",
           "max_abs_diff_deployed_vs_teacher_forward_student_anchors": max_dep_train_diff,
           "max_abs_diff_free_plan_agree_recomputed": max_agree_diff,
           "gates": gates, "gates_ok": bool(ok), "summary": summ, "seconds": round(time.time() - t0, 1),
           "labels": {"agree_pre": "vs routing_matrix_premask = pre-sparse entropic teacher plan",
                      "agree_post": "vs the postmask target the plan-distillation loss uses (row-normalised over 4 slots; valid rows = target "
                                    "mass > 0 and caption present); TSOT: the quadratic sparse UOT plan",
                      "kl_post": "per-image macro KL (valid patches averaged within each image, then images); NOT the pooled-valid-patch "
                                 "training-loss scalar",
                      "reading": "descriptive only; a lower anchor cosine or a higher agreement is not success by itself"}}
    np.savez_compressed(a.out[:-5] + ".npz", **R)
    with open(a.out, "x") as f:
        json.dump(rec, f, indent=1, allow_nan=False, default=float)
    print(json.dumps({"gates_ok": ok, "gates": gates, "seconds": rec["seconds"]}))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
