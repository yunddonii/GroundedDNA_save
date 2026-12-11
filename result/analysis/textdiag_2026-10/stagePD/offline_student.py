"""Stage PD addendum D: train (or not) a caption-free student router on a FROZEN finished base network.

PD1's network is bit-identical to the S2c base (2026-10-14): the student only routes at deployment. So a student variant can
be trained on the base checkpoint with every other tensor frozen, and scored like a run directory.

Variants (student = FreeAnchorRouter, same init generator as PD1):
  U0   no training (the initial student).
  U1   text-free: per-slot two-view instance contrastive (the recipe's cibhash term with the caption-dependent dynamic
       temperature OFF) on student-routed slot tokens of the two cached augmented views.
  U2   text loss without plan teaching: the recipe's own-caption text_code_kl on a student-routed caption-free forward
       (K1d0's loss), text side from the caption-routed forward.
  Poff plan distillation as PD1 (pre-mask teacher target), trained offline: positive control vs the online PD1.
Steps = steps_per_epoch x (stop_after_epoch + 1) of the base run (= the online PD1 student's update count); Adam at the run's
proj_lr with the same per-epoch cosine values the online student saw. The base network stays frozen; the quantizer EMA is
frozen ("frozen_for_diag"); the saved checkpoint = the base checkpoint's own non-backbone tensors + the student.
Usage: offline_student.py --base_run RUN --variant U0|U1|U2|Poff --out_dir DIR [--seed S] [--steps N]
"""
import argparse, json, math, os, sys, time

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np, torch                                   # noqa: E402
import torch.nn.functional as F                             # noqa: E402
import model_siglip2 as MS                                  # noqa: E402  worktree modules FIRST
import dataloaders as DL                                    # noqa: E402
import train_siglip2 as TR                                  # noqa: E402
import loss_siglip2 as LS                                   # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch, write_checkpoint_metadata  # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402

for _m in (MS, DL, TR, LS):
    assert _m.__file__.startswith(WT + "/"), _m.__file__


def plan_kl(teacher, student, has_text):
    """The PD1 loss (loss_siglip2, plan distillation, premask target), recomputed: per patch KL(teacher row || student row)."""
    t = teacher.detach().float(); s = student.float()
    tr = t.sum(-1, keepdim=True); sr = s.sum(-1, keepdim=True)
    valid = tr.squeeze(-1) > 0
    if has_text is not None:
        valid = valid & has_text.bool().unsqueeze(-1)
    pt = t / tr.clamp_min(1e-12); ps = s / sr.clamp_min(1e-12)
    kl = (pt * (pt.clamp_min(1e-12).log() - ps.clamp_min(1e-12).log())).sum(-1)
    return kl[valid].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_run", required=True); ap.add_argument("--variant", required=True, choices=["U0", "U1", "U2", "Poff", "A", "AP"])
    ap.add_argument("--out_dir", required=True); ap.add_argument("--seed", type=int, default=None); ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args()
    t_start = time.time()
    args = parse_args_txt(os.path.join(a.base_run, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = dev; args.lambda_mec = 0.0; args.free_router = "anchors"
    seed = int(a.seed if a.seed is not None else getattr(args, "random_seed", 42))
    torch.manual_seed(seed); np.random.seed(seed)
    assert float(getattr(args, "adapter_dropout", 0.0)) == 0.0 and not bool(getattr(args, "use_gumbel_softmax", False))
    base_ckpt = os.path.join(a.base_run, "model_state_dict.pth")
    base_sd = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    assert not any(k.startswith("free_router.") for k in base_sd), "base run already has a student"
    model = MS.SigLIP2SemanticOTModel(args)
    res = model.load_state_dict(base_sd, strict=False)
    assert all(k.startswith("free_router.") for k in res.missing_keys) and not res.unexpected_keys, (res.missing_keys[:5], res.unexpected_keys[:5])
    resolved = apply_inference_epoch(model, base_ckpt, args)
    model.to(dev)
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("free_router."))
    model.quantizer.update_mode = "frozen_for_diag"
    stud = [p for p in model.free_router.parameters()]

    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir,
        force_pixel_decode=False)
    from torch.utils.data import Subset
    from val_split import carve_val_indices, get_train_labels
    opt_idx, _, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    g = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(Subset(trainset, opt_idx.tolist()), batch_size=args.batch_size, shuffle=True, drop_last=True,
                                         num_workers=4, generator=g)
    spe = len(loader); n_epochs = int(args.stop_after_epoch) + 1
    steps = int(a.steps) if a.steps is not None else (0 if a.variant == "U0" else spe * n_epochs)
    anchor_cos = lambda sa, ta: (1.0 - F.cosine_similarity(sa.float(), ta.detach().float(), dim=-1)).mean()
    lr0 = float(args.proj_lr); horizon = int(getattr(args, "lr_schedule_horizon", None) or args.epoch)
    lr_at = lambda t: lr0 * 0.5 * (1.0 + math.cos(math.pi * min(t // spe, horizon) / horizon))
    opt = torch.optim.Adam(stud, lr=lr0) if steps > 0 else None

    crit = None
    if a.variant in ("U1", "U2"):
        model._free_router_grad = True
        crit = LS.DNACodonHashLoss(args)
    log = []; step = 0; t0 = time.time()
    model.train()
    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step)
            v1 = dict(cached_visual_tokens_raw=batch["cached_visual_tokens_aug0"].to(dev), cached_visual_global=batch["cached_visual_global_aug0"].to(dev))
            v2 = dict(cached_visual_tokens_raw=batch["cached_visual_tokens_aug1"].to(dev), cached_visual_global=batch["cached_visual_global_aug1"].to(dev))
            tp = batch["cached_text_part_raw"].to(dev); ht = torch.as_tensor(batch["has_text"]).bool().to(dev)
            common = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True)
            if a.variant in ("Poff", "A", "AP"):
                o = model(**common, **v1, cached_text_part_raw=tp, cached_has_text=ht)
                assert o["routing_mode"] == "text"
                # the caption anchors the router actually used: adapted local text tokens, axis-centred (axis_center anchors)
                tloc = o["text_part_tokens"][:, 1:, :]
                if model.axis_center in ("anchors", "both"):
                    tloc = model._axis_center_local(tloc, 0, None)
                l_plan = plan_kl(o["routing_matrix_premask"], o["free_plan_premask"], ht)
                l_anc = anchor_cos(o["free_anchor_tokens"][ht.bool()], tloc[ht.bool()]) if bool(ht.any()) else l_plan * 0
                loss = l_plan if a.variant == "Poff" else (l_anc if a.variant == "A" else l_plan + l_anc)
                if step % 100 == 0:
                    print(json.dumps({"step": step, "plan_kl": float(l_plan.detach()), "anchor_1mcos": float(l_anc.detach())}), flush=True)
                if step == 0:   # positive control: the recomputed loss equals the trainer's loss_plan_distill on this batch
                    args.lambda_plan_distill = 1.0
                    ref = LS.DNACodonHashLoss(args)(outputs=o, outputs_notext=None, epoch=int(resolved.epoch))["loss_plan_distill"]
                    assert abs(float(ref) - float(l_plan)) < 1e-5, (float(ref), float(l_plan))
                    print("plan_kl matches loss_plan_distill:", float(ref), float(l_plan), flush=True)
            elif a.variant == "U1":
                o1 = model(**common, **v1, cached_text_part_raw=None, cached_has_text=None)
                o2 = model(**common, **v2, cached_text_part_raw=None, cached_has_text=None)
                assert o1["routing_mode"] == "free_router" and o2["routing_mode"] == "free_router"
                z1 = o1.get("cibhash_visual_tokens") if o1.get("cibhash_visual_tokens") is not None else o1["semantic_visual_tokens"]
                z2 = o2.get("cibhash_visual_tokens") if o2.get("cibhash_visual_tokens") is not None else o2["semantic_visual_tokens"]
                loss, _ = crit._loss_cibhash_visual_per_codebook(z1, z2, temperature=crit.cibhash_temperature, text_part_raw=None,
                                                                 dynamic_tau_alpha=0.0, dynamic_tau_skip_global=False,
                                                                 local_target=crit.cibhash_local_target, local_target_tau=crit.cibhash_local_target_tau)
            else:  # U2
                with torch.no_grad():
                    ot = model(**common, **v1, cached_text_part_raw=tp, cached_has_text=ht)
                assert ot["routing_mode"] == "text"
                on = model(**common, **v1, cached_text_part_raw=None, cached_has_text=None)
                assert on["routing_mode"] == "free_router"
                crit.text_code_kl_path = "notext"
                out = crit(outputs=ot, outputs_notext=on, epoch=int(resolved.epoch))
                loss = out["loss_text_code_kl"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            bad = [n for n, p in model.named_parameters() if not n.startswith("free_router.") and p.grad is not None]
            assert not bad, bad[:3]
            opt.step()
            if step % 100 == 0 or step == steps - 1:
                log.append({"step": step, "loss": float(loss.detach()), "lr": lr_at(step), "sec": round(time.time() - t0, 1)})
                print(json.dumps(log[-1]), flush=True)
            step += 1
    # assemble: the base checkpoint's OWN non-backbone tensors + the student (the network stays bit-identical to the base)
    bbp = {v.untyped_storage().data_ptr() for k, v in base_sd.items() if k.startswith("backbone.") and torch.is_tensor(v)}
    slim = {k: v for k, v in base_sd.items() if not (torch.is_tensor(v) and v.untyped_storage().data_ptr() in bbp)}
    for k, v in model.state_dict().items():
        if k.startswith("free_router."):
            slim[k] = v.detach().cpu().clone()
    os.makedirs(a.out_dir, exist_ok=True)
    p = os.path.join(a.out_dir, "model_state_dict.pth"); torch.save(slim, p)
    with open(os.path.join(a.base_run, "args.txt")) as fh:
        txt = fh.read()
    txt = "".join(l for l in txt.splitlines(True) if not l.startswith(("free_router-", "lambda_plan_distill-", "plan_distill_target-")))
    pad = lambda k, v: k + "-" * max(3, 100 - len(k) - len(str(v))) + str(v) + "\n"
    txt += pad("free_router", "anchors") + pad("offline_student_variant", a.variant) + pad("offline_student_base_run", a.base_run)
    open(os.path.join(a.out_dir, "args.txt"), "w").write(txt)
    md = json.load(open(base_ckpt + ".runtime.json"))
    write_checkpoint_metadata(p, checkpoint_epoch_zero_based=md["checkpoint_epoch_zero_based"], training_epoch_budget=md["training_epoch_budget"],
                              stop_after_epoch=md["stop_after_epoch"], lr_schedule_horizon=md["lr_schedule_horizon"],
                              sinkhorn_schedule_horizon=md["sinkhorn_schedule_horizon"], sinkhorn_epsilon_init=md["sinkhorn_epsilon_init"],
                              sinkhorn_epsilon_final=md["sinkhorn_epsilon_final"], lr_scheduler=md.get("lr_scheduler"),
                              extra={"checkpoint_role": "offline_student", "variant": a.variant, "base_run": a.base_run})
    json.dump({"variant": a.variant, "base_run": a.base_run, "seed": seed, "steps": steps, "steps_per_epoch": spe, "epochs_equiv": n_epochs,
               "inference_epoch": int(resolved.epoch), "lr0": lr0, "lr_horizon": horizon, "log": log, "seconds": round(time.time() - t_start, 1),
               "network_tensors_from_base": len(slim) - sum(k.startswith("free_router.") for k in slim)},
              open(os.path.join(a.out_dir, "offline_student.json"), "w"), indent=1)
    print("saved", a.out_dir, "steps", steps, "seconds", round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
