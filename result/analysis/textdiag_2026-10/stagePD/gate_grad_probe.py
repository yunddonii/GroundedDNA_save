"""Which loss term moves the codon-stage global gate? (2026-10-15, user question; no training)

For one run and a list of its epoch checkpoints: rebuild the model from args.txt, load the checkpoint, set the run's epoch
(Sinkhorn epsilon), freeze the codebook EMA, and replay the trainer's per-batch forward on training rows (view 1 + view 2, both
with captions, as train_siglip2 does under the cached paired-aug path) through the real DNACodonHashLoss. For every loss term
the gradient of (lambda x term) w.r.t. global_gate_logits [4] is taken separately; their sum is checked against the gradient of
the total. A negative gradient means the optimiser RAISES the gate. Also reports the gate value of every epoch checkpoint.
Usage: gate_grad_probe.py --run RUN --epochs 4,24,44 --batches 20 --out OUT.json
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

# loss-dict key -> criterion attribute holding the multiplier used in the total
LAM = {"loss_cibhash_ntxent": "lambda_cibhash_ntxent", "loss_text_hash_ntxent_add": "lambda_text_hash_ntxent",
       "loss_xmodal_commit": "lambda_xmodal_commit", "loss_text_code_kl": "lambda_text_code_kl", "loss_quant": "lambda_quant",
       "loss_dna": "lambda_dna", "loss_codon_joint": "lambda_codon_joint", "loss_vq": "lambda_vq", "loss_bu": "lambda_bu",
       "loss_wasserstein": "lambda_wasserstein", "loss_plan_distill": "lambda_plan_distill",
       "loss_anchor_distill": "lambda_anchor_distill", "loss_anchor": "lambda_anchor"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--epochs", default="4,24,44")
    ap.add_argument("--batches", type=int, default=20); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.run, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = dev; args.lambda_mec = 0.0
    assert not bool(getattr(args, "use_gumbel_softmax", False))
    out = {"run": a.run, "gate_by_epoch": {}, "probe": {}}
    for e in sorted(os.listdir(os.path.join(a.run, "epoch_ckpt"))):
        if e.startswith("e") and len(e) == 4:
            sd = torch.load(os.path.join(a.run, "epoch_ckpt", e, "model_state_dict.pth"), map_location="cpu", weights_only=False)
            out["gate_by_epoch"][int(e[1:])] = torch.sigmoid(sd["global_gate_logits"]).tolist()
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir,
        force_pixel_decode=False)
    from torch.utils.data import Subset
    from val_split import carve_val_indices, get_train_labels
    opt_idx, _, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    for ep in [int(x) for x in a.epochs.split(",")]:
        ck = os.path.join(a.run, "epoch_ckpt", f"e{ep:03d}", "model_state_dict.pth")
        model = MS.SigLIP2SemanticOTModel(args)
        res = model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
        assert all("backbone." in k for k in res.missing_keys), [k for k in res.missing_keys if "backbone." not in k][:5]
        resolved = apply_inference_epoch(model, ck, args)
        model.to(dev).train(); model.quantizer.update_mode = "frozen_for_diag"
        crit = LS.DNACodonHashLoss(args)
        g = torch.Generator().manual_seed(1234)
        loader = torch.utils.data.DataLoader(Subset(trainset, opt_idx.tolist()), batch_size=args.batch_size, shuffle=True, drop_last=True,
                                             num_workers=4, generator=g)
        gate = model.global_gate_logits
        acc, tot, nb = {}, [], 0
        for batch in loader:
            if nb >= a.batches:
                break
            tp = batch["cached_text_part_raw"].to(dev); ht = torch.as_tensor(batch["has_text"]).bool().to(dev)
            common = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                          cached_text_part_raw=tp, cached_has_text=ht)
            o1 = model(**common, cached_visual_tokens_raw=batch["cached_visual_tokens_aug0"].to(dev), cached_visual_global=batch["cached_visual_global_aug0"].to(dev))
            o2 = model(**common, cached_visual_tokens_raw=batch["cached_visual_tokens_aug1"].to(dev), cached_visual_global=batch["cached_visual_global_aug1"].to(dev))
            lab = batch.get("label"); lab = lab.to(dev) if lab is not None else None
            ld = crit(outputs=o1, labels=None, multi_hot_labels=lab, epoch=int(resolved.epoch), pixel_target=None, outputs_view2=o2,
                      enable_counterfactual=True, outputs_notext=None, outputs_notext_view2=None)
            gt = torch.autograd.grad(ld["loss"], gate, retain_graph=True, allow_unused=True)[0]
            tot.append(np.zeros(4) if gt is None else gt.detach().cpu().numpy())
            for k, attr in LAM.items():
                v = ld.get(k)
                lam = float(getattr(crit, attr, 0.0) or 0.0)
                if v is None or lam == 0.0 or not torch.is_tensor(v) or not v.requires_grad:
                    continue
                gk = torch.autograd.grad(lam * v, gate, retain_graph=True, allow_unused=True)[0]
                acc.setdefault(k, []).append(np.zeros(4) if gk is None else gk.detach().cpu().numpy())
            nb += 1
        tot = np.mean(tot, axis=0); per = {k: np.mean(v, axis=0) for k, v in acc.items()}
        resid = tot - (np.sum(list(per.values()), axis=0) if per else 0)
        out["probe"][ep] = {"epoch_resolved": int(resolved.epoch), "batches": nb, "gate": torch.sigmoid(gate.detach()).cpu().tolist(),
                            "grad_total": tot.tolist(), "grad_per_term": {k: v.tolist() for k, v in per.items()}, "residual_unmapped": resid.tolist()}
        print(f"epoch {ep}: gate {np.round(torch.sigmoid(gate.detach()).cpu().numpy(), 4)}  total grad {np.round(tot, 7)}", flush=True)
        for k, v in sorted(per.items(), key=lambda t: -abs(t[1].mean())):
            print(f"   {k:28s} {np.round(v, 7)}  mean {v.mean():+.2e}", flush=True)
        print(f"   residual (unmapped terms)    {np.round(resid, 7)}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
