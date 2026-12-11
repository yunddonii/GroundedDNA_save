"""Step 0 of R3 (2026-10-21, user decision "진단부터"): which loss terms drive the slot tokens, and do they conflict? (no training)

Harness of gate_grad_probe.py: rebuild the model from args.txt, load an epoch checkpoint, set the run's epoch (Sinkhorn epsilon), freeze the
codebook EMA, replay the trainer's per-batch forward on training rows (view 1 + view 2 with captions, the cached paired-aug path) through the
real DNACodonHashLoss. For every loss term with lambda > 0, the gradient of (lambda x term) is taken separately w.r.t.
  (i)  the pre-VQ slot tokens `semantic_visual_tokens` of both views [B, 5, D] (every slot-token-reading term reaches them; the codon terms
       through the straight-through quantizer), and
  (ii) four parameter groups: visual_adapter, text_adapter, codon heads, free (student) router.
Per slot m: the gradient norm of each term (both views), its share of the summed norms, and the cosine between the visual instance term
(loss_cibhash_ntxent) and the summed text terms (text_hash_ntxent + xmodal_commit + text_code_kl) — PCGrad's conflict criterion (cos < 0).
The sum of the per-term gradients is checked against the gradient of the total loss. Usage:
  grad_share_probe.py --run RUN --epochs 4,9 --batches 10 --out OUT.json
"""
import argparse, json, os, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np, torch                                   # noqa: E402
import model_siglip2 as MS                                  # noqa: E402  worktree modules FIRST
import loss_siglip2 as LS                                   # noqa: E402
import dataloaders as DL                                    # noqa: E402
import train_siglip2 as TR                                  # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402

for _m in (MS, LS, DL, TR):
    assert _m.__file__.startswith(WT + "/"), _m.__file__

LAM = {"loss_cibhash_ntxent": "lambda_cibhash_ntxent", "loss_text_hash_ntxent_add": "lambda_text_hash_ntxent",
       "loss_xmodal_commit": "lambda_xmodal_commit", "loss_text_code_kl": "lambda_text_code_kl", "loss_quant": "lambda_quant",
       "loss_dna": "lambda_dna", "loss_codon_joint": "lambda_codon_joint", "loss_vq": "lambda_vq", "loss_bu": "lambda_bu",
       "loss_wasserstein": "lambda_wasserstein", "loss_plan_distill": "lambda_plan_distill",
       "loss_anchor_distill": "lambda_anchor_distill", "loss_anchor": "lambda_anchor"}
TEXT = ("loss_text_hash_ntxent_add", "loss_xmodal_commit", "loss_text_code_kl")


def groups(model):
    g = {"visual_adapter": getattr(model, "visual_adapter", None), "text_adapter": getattr(model, "text_adapter", None),
         "codon_heads": getattr(model, "codon_heads", None), "free_router": getattr(model, "free_router", None)}
    return {k: [p for p in v.parameters() if p.requires_grad] for k, v in g.items() if v is not None}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--epochs", required=True)
    ap.add_argument("--batches", type=int, default=10); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.run, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = dev; args.lambda_mec = 0.0
    assert not bool(getattr(args, "use_gumbel_softmax", False))
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir,
        force_pixel_decode=False)
    from torch.utils.data import Subset
    from val_split import carve_val_indices, get_train_labels
    opt_idx, _, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    out = {"run": a.run, "text_adapter_form": getattr(args, "text_adapter_form", "mlp"), "text_adapter_proj": getattr(args, "text_adapter_proj", "shared"),
           "probe": {}}
    for ep in [int(x) for x in a.epochs.split(",")]:
        ck = os.path.join(a.run, "epoch_ckpt", f"e{ep:03d}", "model_state_dict.pth")
        model = MS.SigLIP2SemanticOTModel(args)
        res = model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
        assert all("backbone." in k for k in res.missing_keys), [k for k in res.missing_keys if "backbone." not in k][:5]
        resolved = apply_inference_epoch(model, ck, args)
        model.to(dev).train(); model.quantizer.update_mode = "frozen_for_diag"
        crit = LS.DNACodonHashLoss(args); G = groups(model)
        g = torch.Generator().manual_seed(1234)
        loader = torch.utils.data.DataLoader(Subset(trainset, opt_idx.tolist()), batch_size=args.batch_size, shuffle=True, drop_last=True,
                                             num_workers=4, generator=g)
        slot_norm, grp_norm, cos_ct, resid, nb = {}, {}, [], [], 0
        for batch in loader:
            if nb >= a.batches:
                break
            tp = batch["cached_text_part_raw"].to(dev); ht = torch.as_tensor(batch["has_text"]).bool().to(dev)
            common = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                          cached_text_part_raw=tp, cached_has_text=ht)
            o1 = model(**common, cached_visual_tokens_raw=batch["cached_visual_tokens_aug0"].to(dev), cached_visual_global=batch["cached_visual_global_aug0"].to(dev))
            o2 = model(**common, cached_visual_tokens_raw=batch["cached_visual_tokens_aug1"].to(dev), cached_visual_global=batch["cached_visual_global_aug1"].to(dev))
            z = [o1["semantic_visual_tokens"], o2["semantic_visual_tokens"]]
            lab = batch.get("label"); lab = lab.to(dev) if lab is not None else None
            ld = crit(outputs=o1, labels=None, multi_hot_labels=lab, epoch=int(resolved.epoch), pixel_target=None, outputs_view2=o2,
                      enable_counterfactual=True, outputs_notext=None, outputs_notext_view2=None)
            gt = torch.autograd.grad(ld["loss"], z, retain_graph=True, allow_unused=True)
            gt = [torch.zeros_like(zz) if x is None else x for x, zz in zip(gt, z)]
            per = {}
            for k, attr in LAM.items():
                v = ld.get(k); lam = float(getattr(crit, attr, 0.0) or 0.0)
                if v is None or lam == 0.0 or not torch.is_tensor(v) or not v.requires_grad:
                    continue
                gz = torch.autograd.grad(lam * v, z, retain_graph=True, allow_unused=True)
                gz = [torch.zeros_like(zz) if x is None else x for x, zz in zip(gz, z)]
                per[k] = gz
                n = torch.sqrt(sum((x.float() ** 2).sum(dim=(0, 2)) for x in gz)).cpu().numpy()          # [5] per slot
                slot_norm.setdefault(k, []).append(n)
                for gname, ps in G.items():
                    gp = torch.autograd.grad(lam * v, ps, retain_graph=True, allow_unused=True)
                    grp_norm.setdefault(gname, {}).setdefault(k, []).append(float(torch.sqrt(sum((x.float() ** 2).sum() for x in gp if x is not None)).item()) if any(x is not None for x in gp) else 0.0)
            ssum = [sum(per[k][i] for k in per) for i in range(2)]
            resid.append(float(sum(((ssum[i] - gt[i]).float() ** 2).sum() for i in range(2)).sqrt() / (sum((gt[i].float() ** 2).sum() for i in range(2)).sqrt() + 1e-12)))
            if "loss_cibhash_ntxent" in per and any(k in per for k in TEXT):
                gc = per["loss_cibhash_ntxent"]; gx = [sum(per[k][i] for k in TEXT if k in per) for i in range(2)]
                c = []
                for m in range(z[0].shape[1]):
                    u = torch.cat([gc[i][:, m].reshape(-1) for i in range(2)]).float(); w = torch.cat([gx[i][:, m].reshape(-1) for i in range(2)]).float()
                    c.append(float((u @ w / (u.norm() * w.norm() + 1e-12)).item()))
                cos_ct.append(c)
            nb += 1
        mean_slot = {k: np.mean(v, axis=0) for k, v in slot_norm.items()}
        tot = np.sum(list(mean_slot.values()), axis=0)
        share = {k: (v / np.maximum(tot, 1e-12)).round(4).tolist() for k, v in mean_slot.items()}
        txt_share = np.sum([mean_slot[k] for k in TEXT if k in mean_slot], axis=0) / np.maximum(tot, 1e-12) if any(k in mean_slot for k in TEXT) else None
        out["probe"][ep] = {"epoch_resolved": int(resolved.epoch), "batches": nb,
                            "slot_grad_norm": {k: v.round(6).tolist() for k, v in mean_slot.items()}, "slot_share": share,
                            "text_terms_share": None if txt_share is None else txt_share.round(4).tolist(),
                            "cos_cibhash_vs_text_per_slot": np.mean(cos_ct, axis=0).round(4).tolist() if cos_ct else None,
                            "group_grad_norm": {gname: {k: round(float(np.mean(v)), 6) for k, v in d.items()} for gname, d in grp_norm.items()},
                            "sum_check_rel_error": round(float(np.mean(resid)), 6)}
        print(f"epoch {ep}: cibhash share per slot {share.get('loss_cibhash_ntxent')}  text share {None if txt_share is None else txt_share.round(3).tolist()}"
              f"  cos(cib, text) {out['probe'][ep]['cos_cibhash_vs_text_per_slot']}  sum-check {out['probe'][ep]['sum_check_rel_error']}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
