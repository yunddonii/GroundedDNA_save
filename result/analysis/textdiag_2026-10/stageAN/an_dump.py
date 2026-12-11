"""(2026-12-01, user question 2) Why are the student anchors similar to each other? Dump, for a FIXED CURRENT checkpoint (no
training, no source edit), per row: the student anchors S [4, D] and their two parts (learned query q_m; attention-pooled value
p_m = sum_n attn_mn W_v LN(k_n)), the attention entropy per slot, the teacher (caption) anchors T [4, D] from a training-mode
forward of a deep copy (dropout off, RNG restored; as rd_harness.py), and image features (mean LN key, cached global).
Rows: validation queries then the opt_train gallery. State digest checked before / after (exit 3 on change).
Usage: an_dump.py --ckpt_dir RUN/epoch_ckpt/eXXX --out OUT.npz"""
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


def digest(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); assert not os.path.exists(a.out), a.out
    args = parse_args_txt(os.path.join(a.ckpt_dir, "args.txt")); assert args.hash_target_mode == "siglip_cos"
    dev = "cuda"; args.device = dev; args.lambda_mec = 0.0; torch.manual_seed(0)
    model = MS.SigLIP2SemanticOTModel(args)
    ck = os.path.join(a.ckpt_dir, "model_state_dict.pth")
    res = model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
    assert not [k for k in res.missing_keys if "backbone." not in k] and not res.unexpected_keys
    apply_inference_epoch(model, ck, args); model.to(dev).eval(); fr = model.free_router; assert fr is not None
    d0 = digest(model); tm = copy.deepcopy(model)
    trainset, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
        test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False, return_index=True,
        return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
        siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    opt_idx, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    rows = np.concatenate([val_idx, opt_idx]); split = np.array([0] * len(val_idx) + [1] * len(opt_idx), np.int8)
    dl = DataLoader(Subset(trainset, rows.tolist()), batch_size=64, shuffle=False, num_workers=0, drop_last=False)
    REC = {}; orig = fr.forward

    def fr_wrap(*aa, **kw):
        out = orig(*aa, **kw); REC["keys"] = aa[0].detach(); REC["S"] = out.detach(); return out
    fr.forward = fr_wrap
    acc = {k: [] for k in ("S", "T", "Q", "P", "ent", "kmean", "vglob", "has_text")}
    t0 = time.time()
    with torch.no_grad():
        for bi_, batch in enumerate(dl):
            vt = batch["cached_visual_tokens_raw"].to(dev); vg = batch["cached_visual_global"].to(dev)
            tp = batch["cached_text_part_raw"].to(dev); ht = batch["has_text"].to(dev)
            tm.load_state_dict(model.state_dict()); tm.train()
            for mod in tm.modules():
                if isinstance(mod, nn.Dropout):
                    mod.eval()
            rs = torch.get_rng_state(); rsc = torch.cuda.get_rng_state_all()
            ot = tm(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=vt,
                    cached_visual_global=vg, cached_text_part_raw=tp, cached_has_text=ht)
            torch.set_rng_state(rs); torch.cuda.set_rng_state_all(rsc)
            assert ot["routing_mode"] == "text"
            T = ot["free_teacher_anchors"].detach().float()
            o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=vt, cached_visual_global=vg, cached_text_part_raw=None, cached_has_text=None)
            assert o["routing_mode"] == "free_router" and not model.training
            keys = REC["keys"]; S = REC["S"].float()
            x = fr.norm(keys.to(fr.queries.dtype))
            logits = torch.einsum("md,bnd->bmn", fr.queries, F.linear(x, fr.w_k)) / math.sqrt(fr.dim)
            attn = logits.softmax(-1); P = torch.bmm(attn, F.linear(x, fr.w_v)).float()
            Q = fr.queries.unsqueeze(0).expand_as(P).float()
            err = float((Q + P - S).abs().max()); assert err < 1e-3, f"decomposition mismatch {err}"
            ent = -(attn * attn.clamp_min(1e-12).log()).sum(-1)
            acc["S"].append(S.cpu().numpy().astype(np.float16)); acc["T"].append(T.cpu().numpy().astype(np.float16))
            acc["P"].append(P.cpu().numpy().astype(np.float16)); acc["Q"].append(Q[:1].cpu().numpy())
            acc["ent"].append(ent.float().cpu().numpy()); acc["kmean"].append(x.float().mean(1).cpu().numpy().astype(np.float16))
            acc["vglob"].append(vg.float().cpu().numpy().astype(np.float16)); acc["has_text"].append(ht.cpu().numpy())
            if bi_ % 40 == 0:
                print(f"batch {bi_}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
    fr.forward = orig
    out = {k: (np.concatenate(v) if k != "Q" else v[0][0]) for k, v in acc.items()}
    out.update(rows=rows, split=split)
    c3 = digest(model) == d0
    rec = {"ckpt": ck, "ckpt_sha256": hashlib.sha256(open(ck, "rb").read()).hexdigest(), "n_rows": int(len(rows)),
           "n_val": int(len(val_idx)), "state_unchanged": c3, "seconds": round(time.time() - t0, 1)}
    np.savez_compressed(a.out, **out); json.dump(rec, open(os.path.splitext(a.out)[0] + ".json", "x"), indent=1); print(json.dumps(rec))
    if not c3:
        sys.exit(3)


if __name__ == "__main__":
    main()
