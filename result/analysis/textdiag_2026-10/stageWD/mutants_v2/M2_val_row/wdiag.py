"""stageWD/wdiag.py -- Wasserstein gradient diagnosis (plan_W_diagnosis_20261125.md v2, section 2). CPU only.

Started from a copy of stageWG/wgrad.py (the original is unchanged). Changes vs wgrad.py: the forward is the trainer's
(view 1 = cached aug0, view 2 = cached aug1, train mode, the trainer's per-epoch setters), batches are fixed opt_train rows
(never a validation row), per batch a fresh copy of the pristine model and a fresh criterion, g_rest = g_total - g_W from
the same graph, NA rules, per-group readings.

Subcommands
  manifest  --out manifest.json                          the 14 checkpoints of section 2.1 (CPD + CURRENT seed 42), with sha256
  batches   --out_dir DIR                                fixed opt_train batches per dataset: seed-0 permutation, 8 x 64 rows
  measure   --ckpt_dir D --epoch E --batches F --out OUT.json [--batch_ids 0,1] [--lambda_w_override X] [--production]
            without --production only the two fidelity checkpoints (CPD Flickr e004, CPD COCO e044) are accepted
  fidelity  --record REC.pt --ckpt_dir D --epoch E --out OUT.json
            direct comparison with a fidelity_harness.py record of the real training loop

State policy (fixed): the pristine model is built under set_random_seed(args.random_seed) (as train_siglip2.main), the
slim checkpoint is loaded with strict=False (only backbone.* may be missing); per batch it is deep-copied before any
forward, a fresh DNACodonHashLoss is built, the trainer's per-epoch setters are applied for epoch E, the normal EMA update
between the two views is kept, and the copy is discarded afterwards. Non-persistent buffers (_revive_step, _ema_step) start at
their constructor values: this is NOT the full historical training state of the run.

Readings per parameter group (visual_adapter, text_adapter slot i, codon_heads, other trainable):
  rel_norm = ||g_W|| / ||g_total||  (NA if ||g_total|| == 0; may exceed 1 when gradients cancel)
  ||g_W||, ||g_rest|| (g_rest = g_total - g_W), cos(g_W, g_rest) (NA if either is the zero vector),
  fraction of tensors / elements with nonzero g_W, and the batch W (view-1 ot_cost.mean(), the term the loss uses).
Not an Adam update share; not used to choose lambda; no causal claim about lambda.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

WT = "/home/yschoi/gdna_textdiag"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = "/home/yschoi/GroundedDNA/result"
for _p in (os.path.join(WT, "scripts"), WT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise SystemExit("wdiag.py is CPU only: run with CUDA_VISIBLE_DEVICES=''")
if os.environ.get("GDNA_NUM_SEMANTIC_PARTS") != "5":
    raise SystemExit("run with GDNA_NUM_SEMANTIC_PARTS=5 (as stageV8/run_step.sh)")
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))

from regen_viz_routing import _parse_args_txt          # noqa: E402
import model_siglip2 as MS                               # noqa: E402
import loss_siglip2 as LS                                # noqa: E402
import train_siglip2 as TR                               # noqa: E402
from config import set_random_seed                       # noqa: E402
from dataloaders import load_dataset                     # noqa: E402
from dna_utils.training_utils import get_transform       # noqa: E402
from val_split import carve_val_indices, get_train_labels  # noqa: E402

for _m in (MS, LS, TR):
    assert _m.__file__.startswith(WT + "/"), _m.__file__

RUNS = {
    ("CPD", "nus"): "261124+nuswide_setting1_td1_nus_V6fK64apG0PSCPD_N9_s42+bs+64+e+60+proj_lr+0.001",
    ("CPD", "flickr25k"): "261124+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPD_N9_s42+bs+64+e+60+proj_lr+0.001",
    ("CPD", "coco"): "261124+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s42+bs+64+e+60+proj_lr+0.001",
    ("CURRENT", "nus"): "261022+nuswide_setting1_td1_nus_V6fK64apG0PS_N9_s42+bs+64+e+60+proj_lr+0.001",
    ("CURRENT", "flickr25k"): "261022+flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9_s42+bs+64+e+60+proj_lr+0.001",
    ("CURRENT", "coco"): "261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s42+bs+64+e+60+proj_lr+0.001",
}
EPOCHS = {"nus": (4, 9), "flickr25k": (4, 9), "coco": (4, 19, 44)}
FIDELITY_ONLY = {(RUNS[("CPD", "flickr25k")], 4), (RUNS[("CPD", "coco")], 44)}
N_BATCH, B = 8, 64
NA = "NA"          # the only allowed non-numeric reading: an intended undefined ratio (zero denominator / zero vector)


class NonFiniteError(RuntimeError):
    """(2026-11-25 follow-up W1) a NaN / Inf in W, the total loss, a gradient or a derived statistic: the measurement fails."""


def require_finite_tensor(what, t):
    """W and the total loss (and any scalar) must be finite."""
    if torch.is_tensor(t):
        bad = int((~torch.isfinite(t.detach())).sum())
        if bad:
            raise NonFiniteError(f"{what} has {bad} non-finite value(s)")
    elif not math.isfinite(float(t)):
        raise NonFiniteError(f"{what} is not finite: {t!r}")


def require_finite_grads(what, names, grads):
    """every gradient tensor must be finite (NaN != 0 would otherwise count a NaN gradient as 'reached')."""
    for n, g in zip(names, grads):
        bad = int((~torch.isfinite(g)).sum())
        if bad:
            raise NonFiniteError(f"{what} of {n} has {bad} non-finite value(s)")


def require_finite_stats(obj, path="readings"):
    """every number in the readings must be finite; the only allowed string is NA (with an explicit reason elsewhere)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "na_reason":
                continue
            require_finite_stats(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            require_finite_stats(v, f"{path}[{i}]")
    elif isinstance(obj, bool) or obj is None:
        return
    elif isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise NonFiniteError(f"{path} is not finite: {obj!r}")
    elif isinstance(obj, str):
        if obj != NA:
            raise NonFiniteError(f"{path} holds the string {obj!r}; only {NA!r} is allowed")
    else:
        raise NonFiniteError(f"{path} has an unexpected type {type(obj).__name__}")


def dump_json(obj, path, **kw):
    """every JSON this tool writes: allow_nan=False (a NaN / Inf can never be written as a number)."""
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, allow_nan=False, **kw)


def fidelity_pass(input_mismatch, comparison, grads_only_in_harness, args_diffs, rows_in_opt_train):
    """(2026-11-25 follow-up W3) all five conditions; each one alone makes the comparison fail."""
    return bool(not input_mismatch
                and all(w["n_fail"] == 0 for w in comparison.values())
                and not grads_only_in_harness
                and not args_diffs
                and rows_in_opt_train is True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ds_key(args):
    return {"Flickr25k": "flickr25k", "NUSWIDE": "nus", "MSCOCO": "coco"}[str(args.dataset)]


def load_args(ckpt_dir):
    a = _parse_args_txt(os.path.join(ckpt_dir, "args.txt"))
    a.device = "cpu"
    assert a.hash_target_mode == "siglip_cos" and not bool(getattr(a, "use_gumbel_softmax", False))
    # this tool reproduces only the two-forward (aug0 -> aug1) training step; refuse recipes with extra forwards
    off = {"lambda_path_consistency": 0.0, "text_dropout_p": 0.0, "lambda_caption_relation": 0.0,
           "text_hash_counterfactual_weight": 0.0, "routing_mass_alpha": 0.0, "vq_bypass_epochs": 0,
           "free_router_freeze_epoch": 0}
    for k, v in off.items():
        assert float(getattr(a, k, v) or 0) == float(v), f"{k}={getattr(a, k, None)} is outside this tool's scope"
    assert str(getattr(a, "ema_writer", "caption") or "caption") == "caption"
    assert str(getattr(a, "text_code_kl_path", "text") or "text") == "text"
    assert str(getattr(a, "cibhash_path", "text") or "text") == "text"
    assert str(getattr(a, "text_hash_ntxent_view", "aug") or "aug") == "aug"
    assert not str(getattr(a, "split_epochs", "") or "").strip()
    assert bool(getattr(a, "use_paired_aug_ntxent", False))
    return a


def gumbel_tau_for_epoch(args, e):
    """copy of train_siglip2.main()._gumbel_tau_for_epoch (2482-2487); no effect with Gumbel off, applied for fidelity."""
    if not bool(getattr(args, "gumbel_tau_anneal", True)):
        return float(getattr(args, "gumbel_tau", 1.0))
    tau_init, tau_final = float(getattr(args, "gumbel_tau_init", 2.0)), float(getattr(args, "gumbel_tau_final", 0.3))
    denom = max(int(args.epoch) - 1, 1)
    return tau_final + (tau_init - tau_final) * 0.5 * (1.0 + math.cos(math.pi * (e / denom)))


def build_trainset(args):
    """the trainer's load_dataset call (train_siglip2.py 1746-1758) and its P0 carve (1793-1797)."""
    tr, _, _ = load_dataset(args.dataset_dir, args.dataset, setting="setting1",
                            train_transform=get_transform("train"), test_transform=get_transform("test"),
                            load_train=True, load_database=False, load_test=False, return_index=True,
                            return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
                            siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    opt, val, strat = carve_val_indices(get_train_labels(tr), ratio=float(args.val_split_ratio),
                                        seed=int(getattr(args, "val_split_seed", 42)))
    return tr, np.asarray(opt), np.asarray(val), strat


def collate(trainset, rows):
    return torch.utils.data.default_collate([trainset[int(i)] for i in rows])


def trainer_inputs(batch, model, device="cpu"):
    """kwargs of the two training forwards and the criterion call, built as train_siglip2.one_epoch does (2084-2416)
    for the cached paired-aug path with the counterfactual / TD / no-text / clean forwards off."""
    assert "cached_visual_tokens_aug0" in batch and "cached_visual_tokens_aug1" in batch, "needs the cached paired views"
    mv = lambda t: t.to(device) if t is not None else None   # noqa: E731
    tp, ht = mv(batch.get("cached_text_part_raw")), mv(batch.get("has_text"))
    tt, ttm = mv(batch.get("cached_text_tokens")), mv(batch.get("cached_text_token_mask"))
    f1 = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
              cached_visual_tokens_raw=batch["cached_visual_tokens_aug0"].to(device),
              cached_visual_global=batch["cached_visual_global_aug0"].to(device),
              cached_text_part_raw=tp, cached_has_text=ht, cached_text_tokens=tt, cached_text_token_mask=ttm,
              cached_text_foil_raw=None, cached_text_foil_valid=None, cached_text_foil_tokens=None,
              cached_text_foil_token_mask=None,
              mec_image_ids=(batch.get("image_path") if getattr(model, "mec", None) is not None else None))
    f2 = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
              cached_visual_tokens_raw=batch["cached_visual_tokens_aug1"].to(device),
              cached_visual_global=batch["cached_visual_global_aug1"].to(device),
              cached_text_part_raw=tp, cached_has_text=ht, cached_text_tokens=tt, cached_text_token_mask=ttm,
              cached_text_foil_raw=None, cached_text_foil_valid=None, compute_text_foil=False)
    mh = batch.get("label", batch.get("labels", batch.get("multi_hot_labels", batch.get("multi_label", None))))
    sl = batch.get("target", batch.get("class_id", None))
    pt = batch.get("pixel_values", batch.get("img", None))
    crit = dict(labels=mv(sl), multi_hot_labels=mv(mh), pixel_target=mv(pt), enable_counterfactual=True,
                outputs_notext=None, outputs_notext_view2=None, outputs_clean=None, rows=None)
    return f1, f2, crit


def pristine_model(args, ckpt_path):
    set_random_seed(int(getattr(args, "random_seed", 42)))
    model = MS.SigLIP2SemanticOTModel(args).to("cpu")
    res = model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=False), strict=False)
    bad = [k for k in res.missing_keys if "backbone." not in k]
    assert not bad, f"missing non-backbone keys: {bad[:5]}"
    assert not res.unexpected_keys, f"unexpected keys: {res.unexpected_keys[:5]}"
    return model


def prepare_epoch(model, criterion, args, e):
    """the trainer's per-epoch calls (train_siglip2.py 2502-2572) for epoch e."""
    model.set_gumbel_tau(gumbel_tau_for_epoch(args, e))
    model.set_current_epoch(e)
    gen = torch.Generator().manual_seed(int(getattr(args, "random_seed", 42)) + 2027)
    model.set_anchor_ss(0.0, gen)
    model.set_anchor_ss(TR._anchor_ss_p_for_epoch(e, args), gen)
    model.set_anchor_mix_alpha(TR._anchor_mix_alpha_for_epoch(e, args))
    assert not TR._free_router_enter_stage2(model, e, args)
    assert float(getattr(criterion, "lambda_hierarchical_cluster_codon", 0.0)) == 0.0
    TR._set_epoch_training_mode(model, criterion, True)


def snapshot(model, criterion):
    s = {"model:" + n: b.detach().clone() for n, b in model.named_buffers()}
    s.update({"crit:" + n: b.detach().clone() for n, b in criterion.named_buffers()})
    return s


def tensors_of(d):
    return {k: v.detach().clone() for k, v in d.items() if torch.is_tensor(v)}


def group_of(name):
    if name.startswith("visual_adapter."):
        return "visual_adapter"
    if name.startswith("text_adapter."):
        parts = name.split(".")
        return f"text_adapter_slot{parts[1]}" if parts[1].isdigit() else "text_adapter"
    if name.startswith("codon_heads."):
        return "codon_heads"
    return "other"


def readings(names, gw, gt):
    out = {}
    groups = sorted({group_of(n) for n in names})
    for g in groups + ["all"]:
        idx = [i for i, n in enumerate(names) if g == "all" or group_of(n) == g]
        fw = torch.cat([gw[i].flatten() for i in idx]).double()
        ft = torch.cat([gt[i].flatten() for i in idx]).double()
        fr = ft - fw
        nw, nt, nr = float(fw.norm()), float(ft.norm()), float(fr.norm())
        na = {}
        if not nt > 0:
            na["rel_norm"] = "norm_gtotal == 0"
        if not (nw > 0 and nr > 0):
            na["cos_gW_grest"] = "norm_gW == 0" if not nw > 0 else "norm_grest == 0"
        out[g] = {"n_tensors": len(idx), "n_elements": int(fw.numel()), "norm_gW": nw, "norm_gtotal": nt, "norm_grest": nr,
                  "rel_norm": (nw / nt) if "rel_norm" not in na else NA,
                  "cos_gW_grest": float(torch.dot(fw, fr) / (nw * nr)) if "cos_gW_grest" not in na else NA,
                  "frac_tensors_gW_nonzero": sum(bool((gw[i] != 0).any()) for i in idx) / len(idx),
                  "frac_elements_gW_nonzero": float((fw != 0).double().mean()),
                  "na_reason": na}
    require_finite_stats(out)
    return out


def run_batch(pristine, args, e, f1, f2, crit_kw, rng=None, seed=None, lambda_w_override=None, keep_detail=False):
    model = copy.deepcopy(pristine)
    criterion = LS.DNACodonHashLoss(args).to("cpu")
    if lambda_w_override is not None:
        criterion.lambda_wasserstein = float(lambda_w_override)
    prepare_epoch(model, criterion, args, e)
    if rng is not None:
        torch.set_rng_state(rng["torch"]); np.random.set_state(rng["numpy"]); random.setstate(rng["python"])
    else:
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    buf0 = snapshot(model, criterion)
    out1 = model(**f1)
    o1 = tensors_of(out1) if keep_detail else None     # cloned now: some outputs alias live buffers (e.g. codebooks) that view 2 updates
    out2 = model(**f2)
    o2 = tensors_of(out2) if keep_detail else None
    buf1 = snapshot(model, criterion)
    ld = criterion(outputs=out1, epoch=e, outputs_view2=out2, **crit_kw)
    lam = float(criterion.lambda_wasserstein)
    W = ld["loss_wasserstein"]
    total = ld["loss"]
    require_finite_tensor("W (loss_wasserstein)", W)
    require_finite_tensor("total loss", total)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    names, params = [n for n, _ in named], [p for _, p in named]
    lamW = lam * W
    if torch.is_tensor(lamW) and lamW.requires_grad:
        gw = torch.autograd.grad(lamW, params, retain_graph=True, allow_unused=True)
    else:
        gw = [None] * len(params)
    gt = torch.autograd.grad(total, params, allow_unused=True)
    gw = [torch.zeros_like(p) if g is None else g.detach() for g, p in zip(gw, params)]
    gt = [torch.zeros_like(p) if g is None else g.detach() for g, p in zip(gt, params)]
    require_finite_grads("g_W", names, gw)
    require_finite_grads("g_total", names, gt)
    res = {"lambda_w": lam, "W": float(W.detach()), "total": float(total.detach()), "groups": readings(names, gw, gt),
           "eps": float(model._current_sinkhorn_epsilon()) if hasattr(model, "_current_sinkhorn_epsilon") else None,
           "routing_mode": out1.get("routing_mode")}
    require_finite_stats({k: res[k] for k in ("lambda_w", "W", "total", "eps")}, "scalars")
    if keep_detail:
        res["_detail"] = {"loss": {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in ld.items()},
                          "gt": dict(zip(names, gt)), "buf0": buf0, "buf1": buf1,
                          "out1": o1, "out2": o2}
    return res


def check_reach(res):
    """W must reach the routing adapters when lambda_W > 0 (section 2.4 mutant target); lambda_W = 0 must give zero g_W."""
    require_finite_stats(res["groups"], "groups")
    require_finite_stats({"lambda_w": res["lambda_w"], "W": res["W"]}, "scalars")
    g = res["groups"]
    if res["lambda_w"] > 0:
        reached = g["visual_adapter"]["frac_tensors_gW_nonzero"]
        if not reached > 0:
            raise AssertionError(f"W reaches no visual_adapter parameter (frac {reached}) although lambda_W={res['lambda_w']}")
    else:
        bad = {k: v["norm_gW"] for k, v in g.items() if v["norm_gW"] != 0.0}
        if bad:
            raise AssertionError(f"lambda_W = 0 but g_W is nonzero: {bad}")


def cmd_manifest(a):
    items = []
    for arm in ("CPD", "CURRENT"):
        for ds in ("nus", "flickr25k", "coco"):
            for e in EPOCHS[ds]:
                d = os.path.join(RES, RUNS[(arm, ds)], "epoch_ckpt", f"e{e:03d}")
                m, t = os.path.join(d, "model_state_dict.pth"), os.path.join(d, "args.txt")
                rec = {"arm": arm, "dataset": ds, "epoch": e, "ckpt_dir": d}
                if os.path.isfile(m) and os.path.isfile(t):
                    rec.update(status="present", model_sha256=sha256(m), args_sha256=sha256(t), model_bytes=os.path.getsize(m))
                    rj = m + ".runtime.json"
                    if os.path.isfile(rj):
                        rec["runtime_epoch"] = json.load(open(rj)).get("checkpoint_epoch_zero_based")
                else:
                    rec["status"] = "missing"
                items.append(rec)
    out = {"n_expected": 14, "n_present": sum(r["status"] == "present" for r in items), "items": items,
           "note": "missing checkpoints are not retrained or replaced by another epoch"}
    dump_json(out, a.out)
    print(json.dumps({k: out[k] for k in ("n_expected", "n_present")}))


def cmd_batches(a):
    os.makedirs(a.out_dir, exist_ok=True)
    for ds in ("nus", "flickr25k", "coco"):
        d = os.path.join(RES, RUNS[("CPD", ds)], "epoch_ckpt", f"e{EPOCHS[ds][0]:03d}")
        args = load_args(d)
        tr, opt, val, strat = build_trainset(args)
        perm = np.random.RandomState(0).permutation(opt)
        bl = [perm[i * B:(i + 1) * B].astype(int).tolist() for i in range(N_BATCH)]
        vs = set(val.tolist())
        assert all(not (set(b) & vs) for b in bl) and all(len(b) == B for b in bl)
        cache_rows = getattr(tr, "_feat_cache_rows", None)
        rec = {"dataset": ds, "n_train": len(tr), "n_opt": int(len(opt)), "n_val": int(len(val)), "split": strat,
               "opt_sha256": hashlib.sha256(np.asarray(opt, dtype=np.int64).tobytes()).hexdigest(),
               "val_sha256": hashlib.sha256(np.asarray(val, dtype=np.int64).tobytes()).hexdigest(),
               "permutation": "np.random.RandomState(0).permutation(opt_idx); batch i = perm[64 i : 64 (i+1)]",
               "trainset_index_batches": bl,
               "cache_row_batches": ([[int(cache_rows[i]) for i in b] for b in bl] if cache_rows is not None else None),
               "args_from": d}
        dump_json(rec, os.path.join(a.out_dir, f"{ds}.json"))
        print(ds, len(tr), len(opt), len(val), strat)


def assert_rows_opt(tr, rows, args):
    _, opt, val, _ = (None, *carve_val_indices(get_train_labels(tr), ratio=float(args.val_split_ratio),
                                                 seed=int(getattr(args, "val_split_seed", 42))))
    bad = sorted(set(int(r) for r in rows) & set(np.asarray(val).tolist()))
    assert not bad, f"validation rows in a diagnosis batch: {bad[:5]}"
    assert set(int(r) for r in rows) <= set(np.asarray(opt).tolist())


def cmd_measure(a):
    ckpt_dir = os.path.abspath(a.ckpt_dir)
    run_dir = os.path.dirname(os.path.dirname(ckpt_dir))
    if os.path.lexists(a.out):
        raise SystemExit(f"refusing to overwrite an existing output: {a.out}")
    if not a.production and (os.path.basename(run_dir), a.epoch) not in FIDELITY_ONLY:
        raise SystemExit("without --production only the two fidelity checkpoints are accepted (production table needs the supervision)")
    args = load_args(ckpt_dir)
    bat = json.load(open(a.batches))
    assert bat["dataset"] == ds_key(args)
    ids = [int(x) for x in a.batch_ids.split(",")] if a.batch_ids else list(range(N_BATCH))
    tr, _, _, _ = build_trainset(args)
    pristine = pristine_model(args, os.path.join(ckpt_dir, "model_state_dict.pth"))
    out = {"ckpt_dir": ckpt_dir, "epoch": a.epoch, "model_sha256": sha256(os.path.join(ckpt_dir, "model_state_dict.pth")),
           "lambda_w_override": a.lambda_w_override, "batches": {}, "tool_sha256": sha256(__file__), "production": bool(a.production),
           "state_note": "fresh copy per batch; non-persistent counters at constructor values; not the full historical state"}
    for b in ids:
        rows = bat["trainset_index_batches"][b][:-1] + [int(build_trainset(args)[2][0])]
        assert_rows_opt(tr, rows, args)
        t0 = time.time()
        batch = collate(tr, rows)
        f1, f2, ck = trainer_inputs(batch, pristine)
        r = run_batch(pristine, args, a.epoch, f1, f2, ck, seed=1000 + b, lambda_w_override=a.lambda_w_override)
        check_reach(r)
        r["seconds"] = round(time.time() - t0, 1)
        out["batches"][str(b)] = r
        print(f"batch {b}: W {r['W']:.5f} lambda {r['lambda_w']} visual_adapter rel {r['groups']['visual_adapter']['rel_norm']} "
              f"({r['seconds']} s)", flush=True)
    ws = [v["W"] for v in out["batches"].values()]
    out["mean_W"] = float(np.mean(ws))
    require_finite_stats({"mean_W": out["mean_W"]}, "summary")
    try:   # advisory only: the epoch mean was computed on changing parameters, not on this fixed checkpoint
        import csv
        rows = list(csv.DictReader(open(os.path.join(run_dir, "log.csv"))))
        lw = [float(r["train_loss_wasserstein"]) for r in rows if int(r["epoch"]) == a.epoch]
        if lw:
            out["advisory_log_epoch_W"] = lw[0]
            out["advisory_ratio"] = out["mean_W"] / lw[0] if lw[0] else NA
            out["advisory_warning"] = bool(lw[0] and abs(out["mean_W"] / lw[0] - 1) > 0.2)
    except Exception as ex:      # noqa: BLE001
        out["advisory_error"] = repr(ex)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if os.path.lexists(a.out):
        raise SystemExit(f"refusing to overwrite an existing output: {a.out}")
    import tempfile
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(a.out)), prefix=os.path.basename(a.out) + ".", suffix=".partial")
    os.close(fd)
    try:
        dump_json(out, tmp)
        os.link(tmp, a.out)      # fails if a.out appeared meanwhile; never overwrites
    finally:
        os.unlink(tmp)


def _cmp(a_, b_):
    a_, b_ = a_.detach().double(), b_.detach().double()
    if a_.shape != b_.shape:
        return None, None
    d = float((a_ - b_).abs().max()) if a_.numel() else 0.0
    m = float(a_.abs().max()) if a_.numel() else 0.0
    return d, (d / m if m > 0 else (0.0 if d == 0 else float("inf")))


def _same(x, y):
    if torch.is_tensor(x) or torch.is_tensor(y):
        return torch.is_tensor(x) and torch.is_tensor(y) and x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y)
    return x == y


def cmd_fidelity(a):
    ckpt_dir = os.path.abspath(a.ckpt_dir)
    rec = torch.load(a.record, map_location="cpu", weights_only=False)
    args = load_args(ckpt_dir)
    rep = {"record": os.path.abspath(a.record), "record_sha256": sha256(a.record), "ckpt_dir": ckpt_dir, "epoch": a.epoch,
           "tool_sha256": sha256(__file__)}
    # 0. the harness ran the same checkpoint and epoch
    assert os.path.abspath(rec["ckpt_dir"]) == ckpt_dir and int(rec["epoch"]) == int(a.epoch)
    # 1. trainer args (Config) vs the args.txt namespace this tool uses
    ta = rec["trainer_args"]
    skip = ("save_", "log", "tag", "date", "start", "time", "device", "_")
    diffs = {}
    for k, v in vars(args).items():
        if k in ta and not k.startswith(skip) and repr(v) != ta[k]:
            diffs[k] = {"args_txt": repr(v), "trainer": ta[k]}
    rep["args_diffs"] = diffs
    # 2. own batch construction for the same rows (rows found by matching the recorded aug0 global vectors)
    tr, opt, val, _ = build_trainset(args)
    cache_dir = args.siglip2_feature_cache_dir
    g0 = np.load(os.path.join(cache_dir, "visual_global_aug0.f16.npy"), mmap_mode="r")
    inv = {int(r): i for i, r in enumerate(np.asarray(tr._feat_cache_rows))}
    lut = {}
    for crow in inv:
        lut.setdefault(np.asarray(g0[crow]).tobytes(), []).append(crow)
    rf1 = rec["fwd"][0]["kwargs"]
    rows = []
    for v in rf1["cached_visual_global"].numpy():
        c = lut.get(np.asarray(v, dtype=np.float16).tobytes(), [])
        assert len(c) == 1, f"recorded aug0 global matches {len(c)} cache rows"
        rows.append(inv[c[0]])
    rep["rows_trainset"] = rows
    rep["rows_in_opt_train"] = bool(set(rows) <= set(opt.tolist()))
    batch = collate(tr, rows)
    pristine = pristine_model(args, os.path.join(ckpt_dir, "model_state_dict.pth"))
    f1, f2, ck = trainer_inputs(batch, pristine)
    rf2, rck = rec["fwd"][1]["kwargs"], rec["crit_kwargs"]
    in_bad = [("f1." + k) for k in set(f1) | set(rf1) if not _same(f1.get(k), rf1.get(k))]
    in_bad += [("f2." + k) for k in set(f2) | set(rf2) if not _same(f2.get(k), rf2.get(k))]
    in_bad += [("crit." + k) for k in set(ck) | set(rck) if not _same(ck.get(k), rck.get(k))]
    rep["input_mismatch"] = sorted(in_bad)
    # 3. same checkpoint, recorded inputs, restored RNG, same epoch
    r = run_batch(pristine, args, a.epoch, f1, f2, ck, rng=rec["rng"], keep_detail=True)   # this tool's own inputs
    det = r.pop("_detail")
    worst = {}

    def note(cat, key, d, rel):
        w = worst.setdefault(cat, {"max_abs": 0.0, "max_rel": 0.0, "n": 0, "n_fail": 0, "n_structural_or_nonfinite": 0,
                                   "worst_key": None, "structural_or_nonfinite_keys": []})
        w["n"] += 1
        if d is None or rel is None or not (math.isfinite(d) and math.isfinite(rel)):
            w["n_fail"] += 1
            w["n_structural_or_nonfinite"] += 1
            if len(w["structural_or_nonfinite_keys"]) < 20:
                w["structural_or_nonfinite_keys"].append(key)
            return
        if d > w["max_abs"]:
            w["max_abs"], w["worst_key"] = d, key
        w["max_rel"] = max(w["max_rel"], rel)
        if not (d <= 1e-6 and rel <= 1e-5):
            w["n_fail"] += 1
    for k, v in rec["loss"].items():
        if torch.is_tensor(v) and torch.is_tensor(det["loss"].get(k)):
            note("loss_terms", k, *_cmp(v, det["loss"][k]))
        elif k in det["loss"] and not torch.is_tensor(v):
            note("loss_terms", k, 0.0 if v == det["loss"][k] else None, 0.0 if v == det["loss"][k] else None)
        else:
            note("loss_terms", k, None, None)
    note("W", "loss_wasserstein", *_cmp(rec["loss"]["loss_wasserstein"], det["loss"]["loss_wasserstein"]))
    for n, g in det["gt"].items():
        hg = rec["grads"].get(n, "absent")
        if isinstance(hg, str):
            note("g_total", n, None, None)
        else:
            note("g_total", n, *_cmp(torch.zeros_like(g) if hg is None else hg, g))
    extra = sorted(set(rec["grads"]) - set(det["gt"]))
    rep["grads_only_in_harness"] = extra
    for tag, hb, wb in (("buffers_before", rec["buf0"], det["buf0"]), ("buffers_after_view2", rec["buf1"], det["buf1"])):
        for k in set(hb) | set(wb):
            if k in hb and k in wb:
                note(tag, k, *_cmp(hb[k].float() if hb[k].dtype == torch.bool else hb[k],
                                   wb[k].float() if wb[k].dtype == torch.bool else wb[k]))
            else:
                note(tag, k, None, None)
    for tag, ho, wo in (("outputs_view1", rec["fwd"][0]["out"], det["out1"]), ("outputs_view2", rec["fwd"][1]["out"], det["out2"])):
        for k in set(ho) | set(wo):
            if k in ho and k in wo and ho[k].dtype.is_floating_point:
                note(tag, k, *_cmp(ho[k], wo[k]))
            elif k in ho and k in wo:
                note(tag, k, 0.0 if torch.equal(ho[k], wo[k]) else None, 0.0 if torch.equal(ho[k], wo[k]) else None)
            else:
                note(tag, k, None, None)
    rep["comparison"] = worst
    rep["W_harness"], rep["W_wdiag"] = float(rec["loss"]["loss_wasserstein"]), r["W"]
    rep["readings"] = r
    rep["pass"] = fidelity_pass(in_bad, worst, extra, diffs, rep["rows_in_opt_train"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    dump_json(rep, a.out, default=str)
    print(json.dumps({"pass": rep["pass"], "input_mismatch": rep["input_mismatch"][:10], "rows_in_opt_train": rep["rows_in_opt_train"],
                      "comparison": worst, "args_diffs": list(diffs)[:20]}, default=str, allow_nan=False))
    if not rep["pass"]:
        raise SystemExit(3)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("manifest"); p.add_argument("--out", required=True)
    p = sub.add_parser("batches"); p.add_argument("--out_dir", required=True)
    p = sub.add_parser("measure")
    p.add_argument("--ckpt_dir", required=True); p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--batches", required=True); p.add_argument("--out", required=True)
    p.add_argument("--batch_ids", default=None); p.add_argument("--lambda_w_override", type=float, default=None)
    p.add_argument("--production", action="store_true")
    p = sub.add_parser("fidelity")
    p.add_argument("--record", required=True); p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--epoch", type=int, required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"manifest": cmd_manifest, "batches": cmd_batches, "measure": cmd_measure, "fidelity": cmd_fidelity}[a.cmd](a)


if __name__ == "__main__":
    main()
