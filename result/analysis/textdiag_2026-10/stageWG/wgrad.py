"""Plan v4 §000 step 2 (2026-10-29): how much of the training gradient comes from the Wasserstein term, base vs Sparse OT.
No training, CPU. Same loading and forward as scripts/audit_loss_gradients.py (two views, the training call, set_current_epoch so the epsilon
and the Sparse OT gamma follow the schedule), batch = the first B training rows. For the weighted Wasserstein term (lambda_w * loss_wasserstein)
and the total loss it reports gradient norms over (a) all trainable parameters and (b) the routing-input adapters (text_adapter + visual_adapter),
the share ||grad lambda_w W|| / ||grad total|| and the cosine between grad(lambda_w W) and grad(total - lambda_w W). Usage:
  wgrad.py --result_dir <epoch_ckpt/eXXX> --epoch E [--batch 64] --out OUT.json
"""
import argparse, json, os, sys

import numpy as np
import torch

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result_dir", required=True); ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from regen_viz_routing import _parse_args_txt
    import model_siglip2 as MS
    from loss_siglip2 import DNACodonHashLoss
    from dataloaders import load_dataset
    assert MS.__file__.startswith(WT + "/"), MS.__file__
    torch.manual_seed(0)
    args = _parse_args_txt(os.path.join(a.result_dir, "args.txt")); args.device = "cpu"
    assert args.hash_target_mode == "siglip_cos" and not bool(getattr(args, "use_gumbel_softmax", False))
    model = MS.SigLIP2SemanticOTModel(args)
    res = model.load_state_dict(torch.load(os.path.join(a.result_dir, "model_state_dict.pth"), map_location="cpu", weights_only=False), strict=False)
    bad = [k for k in res.missing_keys if "backbone." not in k]
    assert not bad, bad[:5]
    model.train(); model.set_current_epoch(a.epoch)
    crit = DNACodonHashLoss(args)
    tr, _, _ = load_dataset(getattr(args, "dataset_dir", "dataset"), args.dataset, setting=getattr(args, "setting", "setting1"),
                            train_transform=None, test_transform=None, load_train=True, load_database=False, load_test=False,
                            return_index=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
                            siglip2_feature_cache_dir=getattr(args, "siglip2_feature_cache_dir", None))
    samples = [tr[i] for i in range(a.batch)]; b = {}
    for k in samples[0]:
        v = [s[k] for s in samples]
        if torch.is_tensor(v[0]):
            b[k] = torch.stack(v)
        elif isinstance(v[0], np.ndarray):
            b[k] = torch.from_numpy(np.stack(v))
        elif isinstance(v[0], (bool, np.bool_, int, float)):
            b[k] = torch.as_tensor(v)
        else:
            b[k] = v
    kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
              cached_text_part_raw=b.get("cached_text_part_raw"), cached_has_text=b.get("has_text"),
              cached_text_tokens=b.get("cached_text_tokens"), cached_text_token_mask=b.get("cached_text_token_mask"))
    out = model(cached_visual_tokens_raw=b["cached_visual_tokens_raw"], cached_visual_global=b["cached_visual_global"], **kw)
    assert "cached_visual_tokens_aug1" in b, "no second view in this cache"
    out2 = model(cached_visual_tokens_raw=b["cached_visual_tokens_aug1"], cached_visual_global=b["cached_visual_global_aug1"], **kw)
    ld = crit(outputs=out, labels=b.get("label", b.get("labels")), multi_hot_labels=b.get("multi_hot_labels"), epoch=a.epoch,
              outputs_view2=out2, enable_counterfactual=True)
    lam = float(args.lambda_wasserstein); W = ld["loss_wasserstein"]; tot = ld["loss"]
    groups = {"all": [p for p in model.parameters() if p.requires_grad],
              "adapters": [p for n, p in model.named_parameters() if p.requires_grad and n.split(".")[0] in ("text_adapter", "visual_adapter")]}
    res = {"dir": a.result_dir, "epoch": a.epoch, "batch": a.batch, "lambda_w": lam, "W": float(W.detach()), "total": float(tot.detach()),
           "sparse_ot_gamma_per_eps": getattr(args, "routing_sparse_ot_gamma_per_eps", None),
           "eps": model._current_sinkhorn_epsilon()}
    for g, P in groups.items():
        gw = torch.autograd.grad(lam * W, P, retain_graph=True, allow_unused=True)
        gt = torch.autograd.grad(tot, P, retain_graph=True, allow_unused=True)
        fw = torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for x, p in zip(gw, P)])
        ft = torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for x, p in zip(gt, P)])
        fo = ft - fw
        res[g] = {"n_tensors": len(P), "grad_w": float(fw.norm()), "grad_total": float(ft.norm()), "share": float(fw.norm() / ft.norm().clamp_min(1e-30)),
                  "cos_w_vs_rest": float(torch.nn.functional.cosine_similarity(fw, fo, dim=0))}
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
