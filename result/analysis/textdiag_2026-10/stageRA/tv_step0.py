"""Step 0 for the per-slot text<->visual contrastive (t<->v, `--lambda_text_preq_contrastive`, local slots only) — 2026-10-28, user
decisions: add it as one EXTRA term (exception to the fixed term count) and fix its lambda in the pre-registration by the addendum-AB rule
("two-view (cibhash) gradient ratio"). No training, no buffer update.

Harness of router_grad.py (same snapshot import, same paired-view caption-routed forward, codebook EMA frozen), with the t<->v term switched
on in the LOSS only (the model never reads lambda_text_preq_contrastive): lambda 1, tau from args.txt (.07), skip_global True.
Per term (lambda x term), on the forward's two views:
  P / V readings as router_grad.py (norm share, common_frac, Pearson r of the desired mass map with the COCO GT maps per slot);
  normTheta = || d(lambda x term) / d theta ||, theta = every trainable parameter of model.visual_adapter and model.text_adapter
  (the addendum-AB rule's "gradient on the visual + text adapters").
Ratio (the AB rule): R = mean_batches normTheta(1 x t<->v) / mean_batches normTheta(lambda_cib x cibhash); lambda_tv = 1/R rounded to one
significant figure (AB: R 2.08 -> .5). Also reported against the summed three text terms (AB reported 2.39).
Rows: --rows train = opt_train rows (the AB rule's "training rows"); --rows held = held-out rows (with --targets for the GT r readings).
Usage: tv_step0.py --run RUN [--ckpt ...] --rows {train,held} [--targets coco_targets.npz] [--batches 10] --out OUT.json
"""
import argparse, json, math, os, sys

SNAP = os.environ.get("GDNA_SNAP", "/home/yschoi/gdna_textdiag_snap/ra_20261028")
sys.path.insert(0, SNAP); sys.path.insert(0, os.path.join(SNAP, "scripts"))
os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
import numpy as np, torch                                    # noqa: E402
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
       "loss_anchor_distill": "lambda_anchor_distill", "loss_anchor": "lambda_anchor",
       "loss_text_preq_contrastive": "lambda_text_preq_contrastive"}
TEXT = ("loss_text_hash_ntxent_add", "loss_xmodal_commit", "loss_text_code_kl")
TV, CIB = "loss_text_preq_contrastive", "loss_cibhash_ntxent"
M = 4


def pearson(x, y):
    """x, y [B, N] -> [B] (NaN where y is constant)."""
    xc, yc = x - x.mean(-1, keepdim=True), y - y.mean(-1, keepdim=True)
    den = xc.norm(dim=-1) * yc.norm(dim=-1)
    return torch.where(den > 1e-12, (xc * yc).sum(-1) / den.clamp_min(1e-12), torch.full_like(den, float("nan")))


def one_sig_fig(x):
    if not (x > 0 and math.isfinite(x)):
        return None
    e = math.floor(math.log10(x))
    return round(round(x / 10 ** e) * 10 ** e, max(0, -e))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ckpt", default="model_state_dict.pth")
    ap.add_argument("--rows", choices=["train", "held"], required=True); ap.add_argument("--targets", default=None)
    ap.add_argument("--batches", type=int, default=10); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    args = parse_args_txt(os.path.join(a.run, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    assert not bool(getattr(args, "use_gumbel_softmax", False)) and getattr(args, "hash_target_mode", "") == "siglip_cos"
    assert float(getattr(args, "lambda_text_preq_contrastive", 0.0) or 0.0) == 0.0, "run already trains the t<->v term"
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir,
        force_pixel_decode=False)
    cache = args.siglip2_feature_cache_dir
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
    rows = np.asarray(trainset._feat_cache_rows)
    keep = opt if a.rows == "train" else (allr - opt)
    sel = [i for i in range(len(trainset)) if int(rows[i]) in keep]
    T = None
    if a.targets:
        assert a.rows == "held", "GT maps exist for held-out rows only"
        T = np.load(a.targets); pos = {int(r): j for j, r in enumerate(T["rows"])}
        sel = [i for i in sel if int(rows[i]) in pos]
    ckpt = os.path.join(a.run, a.ckpt)
    model = MS.SigLIP2SemanticOTModel(args)                  # built from the run's own args (t<->v off: the model never reads it)
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    assert all("backbone." in k for k in res.missing_keys), [k for k in res.missing_keys if "backbone." not in k][:5]
    resolved = apply_inference_epoch(model, ckpt, args)
    model.to(dev).train(); model.quantizer.update_mode = "frozen_for_diag"
    assert float(getattr(args, "adapter_dropout", 0.0)) == 0.0
    largs = argparse.Namespace(**vars(args)); largs.lambda_text_preq_contrastive = 1.0; largs.text_preq_contrastive_skip_global = True
    crit = LS.DNACodonHashLoss(largs)
    assert crit.lambda_text_preq_contrastive == 1.0 and crit.text_preq_contrastive_skip_global is True
    theta = [p for mod in (model.visual_adapter, model.text_adapter) for p in mod.parameters() if p.requires_grad]
    assert theta, "no trainable adapter parameters"
    capV = []
    model.visual_adapter.register_forward_hook(lambda mod, i, o: capV.append(o))
    from torch.utils.data import Subset
    g = torch.Generator().manual_seed(1234)
    loader = torch.utils.data.DataLoader(Subset(trainset, sel), batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=4, generator=g)
    acc, resid, nb, tv_vals = {}, [], 0, []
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
        assert torch.is_tensor(ld.get(TV)) and ld[TV].requires_grad and float(ld[TV]) > 0, "t<->v term not computed"
        tv_vals.append(float(ld[TV]))
        tgt = Ps + Vs + theta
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
        ssum = [sum(per[k][i] for k in per) for i in range(len(tgt))]
        resid.append(float(sum(((ssum[i] - gt[i]).float() ** 2).sum() for i in range(len(tgt))).sqrt()
                           / (sum((gt[i].float() ** 2).sum() for i in range(len(tgt))).sqrt() + 1e-12)))
        if any(k in per for k in TEXT):
            per["TEXT_SUM"] = [sum(per[k][i] for k in TEXT if k in per) for i in range(len(tgt))]
        for k, gg in per.items():
            d = acc.setdefault(k, {})
            gP = torch.cat([gg[0], gg[1]]).float(); gV = torch.cat([gg[2], gg[3]]).float()        # [2B, N, 4], [2B, N, D]
            d.setdefault("normP", []).append(float(gP.norm())); d.setdefault("normV", []).append(float(gV.norm()))
            d.setdefault("normTheta", []).append(float(sum((x.float() ** 2).sum() for x in gg[4:]).sqrt()))
            dm = -(gP - gP.mean(1, keepdim=True))                                                   # desired mass map, centred over patches
            num = M * dm.mean(-1).pow(2).sum(1); den = dm.pow(2).sum((1, 2)).clamp_min(1e-30)
            d.setdefault("common_frac", []).extend((num / den).cpu().tolist())
            if cov is not None:
                for name, cv in cov.items():
                    cv2 = torch.cat([cv, cv]).float()
                    ok = torch.isfinite(cv2).all(-1) & (torch.nan_to_num(cv2).mean(-1) >= 0.01) & (torch.nan_to_num(cv2).mean(-1) <= 0.80)
                    if not bool(ok.any()):
                        continue
                    for m in range(M):
                        d.setdefault(f"r_{name}_slot{m + 1}", []).extend(pearson(dm[ok, :, m], cv2[ok]).cpu().tolist())
                    d.setdefault(f"r_{name}_common", []).extend(pearson(dm[ok].mean(-1), cv2[ok]).cpu().tolist())
        if CIB in per and TV in per:
            for nm, ix in (("P", (0, 1)), ("V", (2, 3)), ("Theta", tuple(range(4, len(tgt))))):
                u = torch.cat([per[CIB][i].reshape(-1) for i in ix]).float(); w = torch.cat([per[TV][i].reshape(-1) for i in ix]).float()
                acc.setdefault("_cos", {}).setdefault(f"cos_cib_tv_{nm}", []).append(float(u @ w / (u.norm() * w.norm() + 1e-30)))
        nb += 1
    assert nb == a.batches, f"only {nb} batches of {a.batches}"
    out = {"run": a.run, "ckpt": ckpt, "dataset": args.dataset, "rows": a.rows, "epoch_resolved": int(resolved.epoch), "batches": nb,
           "rows_used": nb * int(args.batch_size), "snapshot": SNAP, "theta_params": int(sum(p.numel() for p in theta)),
           "lambda_cib": float(crit.lambda_cibhash_ntxent), "tv_tau": float(crit.text_preq_contrastive_tau),
           "tv_loss_mean": round(float(np.mean(tv_vals)), 4), "sum_check_rel_error": round(float(np.mean(resid)), 6), "terms": {}}
    real = [k for k in acc if k not in ("TEXT_SUM", "_cos")]
    tot = {q: sum(np.mean(acc[k][q]) for k in real) for q in ("normP", "normV", "normTheta")}
    for k, d in acc.items():
        if k == "_cos":
            out["cos"] = {kk: round(float(np.mean(vv)), 4) for kk, vv in d.items()}; continue
        e = {q: float(np.mean(d[q])) for q in ("normP", "normV", "normTheta")}
        e.update({"share" + q[4:]: round(e[q] / max(tot[q], 1e-30), 4) for q in ("normP", "normV", "normTheta")})
        for kk, vv in d.items():
            if kk in ("normP", "normV", "normTheta"):
                continue
            v = np.asarray(vv, float); v = v[np.isfinite(v)]
            if len(v) == 0:
                e[kk] = None; continue
            bs = np.random.default_rng(1234).integers(0, len(v), (1000, len(v)))
            lo, hi = np.percentile(v[bs].mean(1), [2.5, 97.5])
            e[kk] = round(float(v.mean()), 4); e[kk + "_ci95"] = [round(float(lo), 4), round(float(hi), 4)]
        out["terms"][k] = e
    R = out["terms"][TV]["normTheta"] / out["terms"][CIB]["normTheta"]
    Rt = out["terms"][TV]["normTheta"] / out["terms"]["TEXT_SUM"]["normTheta"] if "TEXT_SUM" in out["terms"] else None
    out["ab_rule"] = {"ratio_tv_over_cib_at_lambda1": round(R, 4), "ratio_tv_over_text_sum_at_lambda1": None if Rt is None else round(Rt, 4),
                      "lambda_tv_rule": one_sig_fig(1.0 / R), "ratio_at_rule_lambda": round(R * one_sig_fig(1.0 / R), 4)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({"sum_check": out["sum_check_rel_error"], "ab_rule": out["ab_rule"], "cos": out.get("cos"), "tv_loss": out["tv_loss_mean"]}))
    for k, e in out["terms"].items():
        print(k, {kk: e.get(kk) for kk in ("shareP", "shareV", "shareTheta", "common_frac", "r_primary_slot1", "r_other_slot2",
                                            "r_fg_slot4", "r_primary_common")})


if __name__ == "__main__":
    main()
