"""Router analysis, gradient part (2026-10-22, user question: does the dominant per-slot instance term (cibhash) pull every slot toward the
"primary"?). No training, no buffer update.

Harness of stagePD/diag8/grad_share_probe.py on the frozen source snapshot (GDNA_SNAP): rebuild the model from args.txt, load a checkpoint,
set its epoch, freeze the codebook EMA, replay the trainer's paired-view forward (view 1 + view 2, captions in, caption-anchor routing) on
held-out rows through the real DNACodonHashLoss. For each loss term with lambda > 0 the gradient of (lambda x term) is taken w.r.t.
  P  the routing plan local_routing_matrix of both views [B, 196, 4] (what each slot pools), and
  V  the adapted patch tokens (visual_adapter output = routing keys and pooled values) of both views [B, 196, D].
Readings per term (both views pooled):
  norm share on P and on V;
  desired mass map d_m = -dL/dP[:, m], centred over patches per image (the direction that lowers the loss: more mass from these patches
  into slot m); common_frac = M ||mean_m d_m||^2 / sum_m ||d_m||^2 (1 = every slot wants the same patches, ~1/M = unrelated);
  COCO: Pearson r(d_m, coverage) per slot for the primary / other-object / foreground maps (build_coco_targets.py), image mean;
  patch gradient norm map ||dL/dV_p||: concentration exp(H)/196 and r with the primary map;
  cosine between the cibhash gradient and the summed text-term gradient on P and on V.
The sum of the per-term gradients is checked against the gradient of the total loss. Usage:
  router_grad.py --run RUN [--ckpt ...] [--targets coco_targets.npz] [--batches 10] --out OUT.json
"""
import argparse, json, os, sys

SNAP = os.environ.get("GDNA_SNAP", "/home/yschoi/gdna_textdiag_snap/ra_20261022")
sys.path.insert(0, SNAP); sys.path.insert(0, os.path.join(SNAP, "scripts"))
os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
import numpy as np, torch, torch.nn.functional as F          # noqa: E402
import model_siglip2 as MS                                   # noqa: E402  snapshot modules FIRST
import loss_siglip2 as LS                                    # noqa: E402
import dataloaders as DL                                     # noqa: E402
import train_siglip2 as TR                                   # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch    # noqa: E402
from slot_role_probe import parse_args_txt                   # noqa: E402

for _m in (MS, LS, DL, TR):
    assert os.path.abspath(_m.__file__).startswith(SNAP + os.sep), _m.__file__

LAM = {"loss_cibhash_ntxent": "lambda_cibhash_ntxent", "loss_text_hash_ntxent_add": "lambda_text_hash_ntxent",
       "loss_xmodal_commit": "lambda_xmodal_commit", "loss_text_code_kl": "lambda_text_code_kl", "loss_quant": "lambda_quant",
       "loss_dna": "lambda_dna", "loss_codon_joint": "lambda_codon_joint", "loss_vq": "lambda_vq", "loss_bu": "lambda_bu",
       "loss_wasserstein": "lambda_wasserstein", "loss_plan_distill": "lambda_plan_distill",
       "loss_anchor_distill": "lambda_anchor_distill", "loss_anchor": "lambda_anchor"}
TEXT = ("loss_text_hash_ntxent_add", "loss_xmodal_commit", "loss_text_code_kl")
M = 4


def pearson(x, y):
    """x, y [B, N] -> [B] (NaN where y is constant)."""
    xc, yc = x - x.mean(-1, keepdim=True), y - y.mean(-1, keepdim=True)
    den = xc.norm(dim=-1) * yc.norm(dim=-1)
    return torch.where(den > 1e-12, (xc * yc).sum(-1) / den.clamp_min(1e-12), torch.full_like(den, float("nan")))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="model_state_dict.pth")
    ap.add_argument("--targets", default=None); ap.add_argument("--batches", type=int, default=10); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.run, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    assert not bool(getattr(args, "use_gumbel_softmax", False)) and getattr(args, "hash_target_mode", "") == "siglip_cos"
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir,
        force_pixel_decode=False)
    cache = args.siglip2_feature_cache_dir
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
    rows = np.asarray(trainset._feat_cache_rows)
    held = [i for i in range(len(trainset)) if int(rows[i]) in (allr - opt)]
    T = None
    if a.targets:
        T = np.load(a.targets); pos = {int(r): j for j, r in enumerate(T["rows"])}
        held = [i for i in held if int(rows[i]) in pos]
    ckpt = os.path.join(a.run, a.ckpt)
    model = MS.SigLIP2SemanticOTModel(args)
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    assert all("backbone." in k for k in res.missing_keys), [k for k in res.missing_keys if "backbone." not in k][:5]
    resolved = apply_inference_epoch(model, ckpt, args)
    model.to(dev).train(); model.quantizer.update_mode = "frozen_for_diag"
    assert float(getattr(args, "adapter_dropout", 0.0)) == 0.0
    crit = LS.DNACodonHashLoss(args)
    capV = []
    model.visual_adapter.register_forward_hook(lambda mod, i, o: capV.append(o))
    from torch.utils.data import Subset
    g = torch.Generator().manual_seed(1234)
    loader = torch.utils.data.DataLoader(Subset(trainset, held), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, generator=g)
    acc, resid, nb = {}, [], 0
    for batch in loader:
        if nb >= a.batches:
            break
        tp = batch["cached_text_part_raw"].to(dev); ht = torch.as_tensor(batch["has_text"]).bool().to(dev)
        common = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_text_part_raw=tp, cached_has_text=ht)
        capV.clear()
        o1 = model(**common, cached_visual_tokens_raw=batch["cached_visual_tokens_aug0"].to(dev), cached_visual_global=batch["cached_visual_global_aug0"].to(dev))
        o2 = model(**common, cached_visual_tokens_raw=batch["cached_visual_tokens_aug1"].to(dev), cached_visual_global=batch["cached_visual_global_aug1"].to(dev))
        assert len(capV) == 2 and o1["routing_mode"] == "text", (len(capV), o1["routing_mode"])
        Ps, Vs = [o1["local_routing_matrix"], o2["local_routing_matrix"]], list(capV)
        lab = batch.get("label"); lab = lab.to(dev) if lab is not None else None
        ld = crit(outputs=o1, labels=None, multi_hot_labels=lab, epoch=int(resolved.epoch), pixel_target=None, outputs_view2=o2,
                  enable_counterfactual=True, outputs_notext=None, outputs_notext_view2=None)
        tgt = Ps + Vs
        gt = torch.autograd.grad(ld["loss"], tgt, retain_graph=True, allow_unused=True)
        gt = [torch.zeros_like(t) if x is None else x for x, t in zip(gt, tgt)]
        cov = None
        if T is not None:
            rr = rows[batch["idx"].numpy()]
            cov = {k: torch.as_tensor(np.stack([T[k][pos[int(r)]] for r in rr]), device=dev) for k in ("primary", "other", "fg")}
        per = {}
        for k, attr in LAM.items():
            v = ld.get(k); lam = float(getattr(crit, attr, 0.0) or 0.0)
            if v is None or lam == 0.0 or not torch.is_tensor(v) or not v.requires_grad:
                continue
            gg = torch.autograd.grad(lam * v, tgt, retain_graph=True, allow_unused=True)
            per[k] = [torch.zeros_like(t) if x is None else x.detach() for x, t in zip(gg, tgt)]
        ssum = [sum(per[k][i] for k in per) for i in range(4)]
        resid.append(float(sum(((ssum[i] - gt[i]).float() ** 2).sum() for i in range(4)).sqrt() / (sum((gt[i].float() ** 2).sum() for i in range(4)).sqrt() + 1e-12)))
        if any(k in per for k in TEXT):
            per["TEXT_SUM"] = [sum(per[k][i] for k in TEXT if k in per) for i in range(4)]
        for k, gg in per.items():
            d = acc.setdefault(k, {})
            gP = torch.cat([gg[0], gg[1]]).float(); gV = torch.cat([gg[2], gg[3]]).float()        # [2B, N, 4], [2B, N, D]
            d.setdefault("normP", []).append(float(gP.norm())); d.setdefault("normV", []).append(float(gV.norm()))
            dm = -(gP - gP.mean(1, keepdim=True))                                                   # desired mass map, centred over patches
            num = M * dm.mean(-1).pow(2).sum(1); den = dm.pow(2).sum((1, 2)).clamp_min(1e-30)
            d.setdefault("common_frac", []).extend((num / den).cpu().tolist())
            nV = gV.norm(dim=-1); pn = nV / nV.sum(-1, keepdim=True).clamp_min(1e-30)
            d.setdefault("patchgrad_eff_frac", []).extend(((-(pn * pn.clamp_min(1e-30).log()).sum(-1)).exp() / pn.shape[1]).cpu().tolist())
            if cov is not None:
                for name, cv in cov.items():
                    cv2 = torch.cat([cv, cv]).float()
                    ok = torch.isfinite(cv2).all(-1) & (torch.nan_to_num(cv2).mean(-1) >= 0.01) & (torch.nan_to_num(cv2).mean(-1) <= 0.80)
                    if not bool(ok.any()):
                        continue
                    for m in range(M):
                        d.setdefault(f"r_{name}_slot{m + 1}", []).extend(pearson(dm[ok, :, m], cv2[ok]).cpu().tolist())
                    d.setdefault(f"r_{name}_common", []).extend(pearson(dm[ok].mean(-1), cv2[ok]).cpu().tolist())
                    if name == "primary":
                        d.setdefault("r_patchgrad_primary", []).extend(pearson(nV[ok], cv2[ok]).cpu().tolist())
        if "loss_cibhash_ntxent" in per and "TEXT_SUM" in per:
            c, t = per["loss_cibhash_ntxent"], per["TEXT_SUM"]
            for nm, ix in (("P", (0, 1)), ("V", (2, 3))):
                u = torch.cat([c[i].reshape(-1) for i in ix]).float(); w = torch.cat([t[i].reshape(-1) for i in ix]).float()
                acc.setdefault("_cos", {}).setdefault(f"cos_cib_text_{nm}", []).append(float(u @ w / (u.norm() * w.norm() + 1e-30)))
        nb += 1
    out = {"run": a.run, "ckpt": ckpt, "dataset": args.dataset, "epoch_resolved": int(resolved.epoch), "batches": nb, "snapshot": SNAP,
           "sum_check_rel_error": round(float(np.mean(resid)), 6), "terms": {}}
    totP = sum(np.mean(v["normP"]) for k, v in acc.items() if k not in ("TEXT_SUM", "_cos"))
    totV = sum(np.mean(v["normV"]) for k, v in acc.items() if k not in ("TEXT_SUM", "_cos"))
    for k, d in acc.items():
        if k == "_cos":
            out["cos"] = {kk: round(float(np.mean(vv)), 4) for kk, vv in d.items()}; continue
        e = {"normP": float(np.mean(d["normP"])), "normV": float(np.mean(d["normV"])),
             "shareP": round(float(np.mean(d["normP"]) / max(totP, 1e-30)), 4), "shareV": round(float(np.mean(d["normV"]) / max(totV, 1e-30)), 4)}
        for kk, vv in d.items():
            if kk in ("normP", "normV"):
                continue
            v = np.asarray(vv, float); v = v[np.isfinite(v)]
            if len(v) == 0:
                e[kk] = None; continue
            bs = np.random.default_rng(1234).integers(0, len(v), (1000, len(v)))
            lo, hi = np.percentile(v[bs].mean(1), [2.5, 97.5])
            e[kk] = round(float(v.mean()), 4); e[kk + "_ci95"] = [round(float(lo), 4), round(float(hi), 4)]
        out["terms"][k] = e
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({"sum_check": out["sum_check_rel_error"], "cos": out.get("cos")}))
    for k, e in out["terms"].items():
        print(k, {kk: e.get(kk) for kk in ("shareP", "shareV", "common_frac", "r_primary_slot1", "r_primary_slot2", "r_primary_slot3",
                                            "r_primary_slot4", "r_other_slot2", "r_primary_common", "r_patchgrad_primary")})


if __name__ == "__main__":
    main()
