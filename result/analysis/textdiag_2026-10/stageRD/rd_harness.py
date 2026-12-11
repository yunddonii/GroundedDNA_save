"""(2026-11-30 user order item 3) router diagnostics, forward harness. Fixed CURRENT checkpoint, NO training, no source edit.
Two anchor conditions on the SAME deployment forward (eval mode, plain view, same keys, epsilon, top-p mask, values, quantizer,
codon head, projection):
  S  the deployed student anchors (free_router output)            = the real deployment path
  T  the teacher anchors = the caption anchors this checkpoint used in training (out['free_teacher_anchors'] of a training-mode
     forward with the image's own captions; privileged, diagnostic only) injected in place of the student output
The training-mode forward runs on a deep COPY of the model (its state is reloaded from the original before every batch; dropout
modules off; torch RNG saved / restored), so the deployed model's parameters and buffers are never touched (state digest checked
before / after). Positive controls (any failure -> exit 3):
  C1  S-condition final BIOG DNA of the validation rows == the stored SR attempt-2 codes of the same run family (bitwise)
  C2  T-condition post-mask plan == the plan of the training-mode teacher forward (same visual input; max abs diff <= 1e-5)
  C3  model state digest unchanged after all forwards
Per row and condition: post-mask plan, pre-mask plan, cost = 1 - cos(key, anchor) [196, 4] (float16), anchor geometry, pooled slot
tokens (quantizer input) cosine T vs S, codeword indices [5], raw codon bases [15], final BIOG bases [15].
Usage: rd_harness.py --ckpt_dir RUN/epoch_ckpt/eXXX --stored SR_CODES.npz --out OUT.npz"""
import argparse, copy, hashlib, json, os, sys, time
WT = "/home/yschoi/gdna_textdiag"; TD = os.path.join(WT, "result/analysis/textdiag_2026-10")
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, os.path.join(TD, "stageRA"))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F  # noqa: E402
import model_siglip2 as MS, dataloaders as DL, train_siglip2 as TR  # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch  # noqa: E402
from slot_role_probe import parse_args_txt  # noqa: E402
from val_split import carve_val_indices, get_train_labels  # noqa: E402
from slot_aware_projection import batch_global_first  # noqa: E402
from torch.utils.data import Subset, DataLoader  # noqa: E402
for _m in (MS, DL, TR):
    assert _m.__file__.startswith(WT + "/"), _m.__file__


def digest(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt_dir", required=True); ap.add_argument("--stored", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--max_rows", type=int, default=0); a = ap.parse_args()
    assert not os.path.exists(a.out), a.out
    args = parse_args_txt(os.path.join(a.ckpt_dir, "args.txt")); assert args.hash_target_mode == "siglip_cos"
    dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    torch.manual_seed(0)
    model = MS.SigLIP2SemanticOTModel(args)
    ck = os.path.join(a.ckpt_dir, "model_state_dict.pth")
    res = model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
    assert not [k for k in res.missing_keys if "backbone." not in k] and not res.unexpected_keys
    resolved = apply_inference_epoch(model, ck, args); model.to(dev).eval()
    assert model.free_router is not None
    d0 = digest(model)
    tm = copy.deepcopy(model)
    trainset, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
        test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False, return_index=True,
        return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
        siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    opt_idx, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    st = np.load(a.stored); assert (st["q_rows"] == val_idx).all() and (st["g_rows"] == opt_idx).all(), "rows differ from the stored codes"
    rows = np.concatenate([val_idx, opt_idx]); split = np.array([0] * len(val_idx) + [1] * len(opt_idx), np.int8)
    if a.max_rows:
        rows, split = rows[:a.max_rows], split[:a.max_rows]
    dl = DataLoader(Subset(trainset, rows.tolist()), batch_size=64, shuffle=False, num_workers=0, drop_last=False)
    # hooks
    REC = {}
    orig_router_fwd = model.router.forward

    def router_wrap(*aa, **kw):
        r = orig_router_fwd(*aa, **kw)
        REC["keys"] = kw["visual_tokens"].detach(); REC["anch"] = kw["text_part_tokens"].detach()
        REC["post"] = r["routing_matrix"].detach(); REC["pre"] = r["routing_matrix_premask"].detach()
        return r
    model.router.forward = router_wrap
    model.quantizer.register_forward_hook(lambda m, i, o: REC.__setitem__("qin", i[0].detach()))
    orig_fr = model.free_router.forward; INJ = {"a": None}

    def fr_wrap(*aa, **kw):
        out = orig_fr(*aa, **kw)
        REC["student_anchors"] = out.detach()
        if INJ["a"] is not None:
            assert INJ["a"].shape == out.shape
            return INJ["a"].to(out.dtype)
        return out
    model.free_router.forward = fr_wrap
    acc = {k: [] for k in ("plan_post", "plan_pre", "cost", "cw", "raw", "bio", "qin_cos", "anch_pair", "anch_cross", "c2")}
    acc = {c: {k: [] for k in ("plan_post", "plan_pre", "cost", "cw", "raw", "bio", "anch_pair")} for c in "ST"}
    extra = {"qin_cos": [], "anch_cross": [], "c2_maxabs": [], "teacher_has_text": []}
    t0 = time.time()
    with torch.no_grad():
        for bi_, batch in enumerate(dl):
            vt = batch["cached_visual_tokens_raw"].to(dev); vg = batch["cached_visual_global"].to(dev)
            tp = batch["cached_text_part_raw"].to(dev); ht = batch["has_text"].to(dev)
            # teacher anchors from a training-mode forward of the COPY (reset every batch)
            tm.load_state_dict(model.state_dict()); tm.train()
            for mod in tm.modules():
                if isinstance(mod, nn.Dropout):
                    mod.eval()
            rs = torch.get_rng_state(); rsc = torch.cuda.get_rng_state_all() if dev == "cuda" else None
            ot = tm(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=vt,
                    cached_visual_global=vg, cached_text_part_raw=tp, cached_has_text=ht)
            torch.set_rng_state(rs)
            if rsc is not None:
                torch.cuda.set_rng_state_all(rsc)
            assert ot["routing_mode"] == "text", ot["routing_mode"]
            TA = ot["free_teacher_anchors"].detach(); t_plan_train = ot["local_routing_matrix"].detach()
            extra["teacher_has_text"].append(ht.cpu().numpy())
            per = {}
            for c in "ST":
                INJ["a"] = TA if c == "T" else None
                o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                          cached_visual_tokens_raw=vt, cached_visual_global=vg, cached_text_part_raw=None, cached_has_text=None)
                assert o["routing_mode"] == "free_router" and not model.training
                anch = REC["anch"].float(); keys = REC["keys"].float()
                cost = 1.0 - torch.einsum("bnd,bmd->bnm", F.normalize(keys, dim=-1), F.normalize(anch, dim=-1))
                an = F.normalize(anch, dim=-1); G = torch.einsum("bmd,bkd->bmk", an, an); iu = torch.triu_indices(4, 4, 1)
                raw = o["base_indices"].detach().cpu().numpy().astype(np.int8)
                A = acc[c]
                A["plan_post"].append(o["local_routing_matrix"].detach().float().cpu().numpy().astype(np.float16))
                A["plan_pre"].append(REC["pre"].float().cpu().numpy().astype(np.float16))
                A["cost"].append(cost.cpu().numpy().astype(np.float16))
                A["cw"].append(o["codebook_indices"].detach().cpu().numpy().astype(np.int16))
                A["raw"].append(raw); A["bio"].append(batch_global_first(raw).astype(np.int8))
                A["anch_pair"].append(G[:, iu[0], iu[1]].cpu().numpy())
                per[c] = (REC["qin"].float(), anch, o["local_routing_matrix"].detach().float())
            INJ["a"] = None
            extra["qin_cos"].append(F.cosine_similarity(per["S"][0], per["T"][0], dim=-1).cpu().numpy())
            extra["anch_cross"].append(F.cosine_similarity(per["S"][1], per["T"][1], dim=-1).cpu().numpy())
            extra["c2_maxabs"].append(float((per["T"][2] - t_plan_train.float()).abs().max()))
            if bi_ % 20 == 0:
                print(f"batch {bi_}/{len(dl)} {time.time() - t0:.0f}s c2 {extra['c2_maxabs'][-1]:.2e}", flush=True)
    model.router.forward = orig_router_fwd; model.free_router.forward = orig_fr
    out = {f"{c}_{k}": np.concatenate(v) for c in "ST" for k, v in acc[c].items()}
    out.update({k: np.concatenate(v) if k != "c2_maxabs" else np.array(v) for k, v in extra.items()})
    out.update(rows=rows, split=split)
    nv = int((split == 0).sum())
    c1 = bool((out["S_bio"][:nv] == st["q_dna"][:nv]).all()) if nv else None
    c2 = float(out["c2_maxabs"].max()); c3 = digest(model) == d0
    rec = {"ckpt": ck, "ckpt_sha256": hashlib.sha256(open(ck, "rb").read()).hexdigest(), "epoch": getattr(resolved, "epoch", None),
           "eps": float(model._current_sinkhorn_epsilon()) if hasattr(model, "_current_sinkhorn_epsilon") else None,
           "n_rows": int(len(rows)), "n_val": nv, "C1_S_bio_equals_stored_val": c1, "C2_T_plan_vs_train_teacher_maxabs": c2,
           "C3_state_unchanged": c3, "seconds": round(time.time() - t0, 1)}
    print(json.dumps(rec))
    np.savez_compressed(a.out, **out)
    json.dump(rec, open(os.path.splitext(a.out)[0] + ".json", "x"), indent=1)
    if not (c1 is not False and c2 <= 1e-5 and c3):
        print("POSITIVE CONTROL FAILED", file=sys.stderr); sys.exit(3)


if __name__ == "__main__":
    main()
