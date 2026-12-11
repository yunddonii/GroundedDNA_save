"""(2026-12-03, stageRO) real-composition runtime check of TSOT (--routing_sparse_ot_teacher_only) on the two TSOT Flickr smoke runs.
No training, no optimizer step, no write outside the two output files below; no shared source is edited.

Per run: restore the saved config.pt exactly as standalone extraction does, build SigLIP2SemanticOTModel, load the final checkpoint
through the standard extraction loader and check it strictly (no unexpected key; every missing key is a frozen backbone tensor the
slim save omits; every saved tensor equals the loaded one), set the inference epoch (dna_utils.runtime_state), restore the criterion
state strictly. Take ONE real cached Flickr training batch: the first batch_size opt-train rows of the trainer's P0 split, as the
trainer feeds it (cached aug-0 / aug-1 views, captions). Run (a) training-mode forwards as the trainer does (view 1 caption-routed,
view 2 caption-routed) and the real criterion, and (b) an eval-mode forward without captions as encode_split does (clean view).
The router's forward is wrapped (the call is unchanged) to record per call: the calling source line, routing_mode, sparse_ot_gamma
(and 400 x current eps), the adaptive top-p kwargs, part / visual masks, exact-zero fraction, slots per patch, patches per slot, mass
on masked rows / columns, and wall time of the whole call and of the sparse solve (models.semantic_router.sparse_uot_plan, timed
with CUDA synchronisation).

  GDNA_NUM_SEMANTIC_PARTS=5 CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 python tsot_runtime_check.py OUT.json"""
import sys

sys.dont_write_bytecode = True
import datetime  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import linecache  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

WT = "/home/yschoi/gdna_textdiag"
OUT = sys.argv[1]
RUN_GLOBS = ["/home/yschoi/GroundedDNA/result/*td1_flickr_V6fK64apG0PSCURBTSOTSMK_N1_s42*",
             "/home/yschoi/GroundedDNA/result/*td1_flickr_V6fK64apG0PSCPDXBTSOTSMK_N1_s42*"]
assert os.environ.get("GDNA_NUM_SEMANTIC_PARTS") == "5"
assert not os.path.exists(OUT), f"{OUT} exists; refusing"
for p in (os.path.join(WT, "scripts"), WT):
    sys.path.insert(0, p)
os.chdir(WT)

import torch  # noqa: E402
import models.semantic_router as SR  # noqa: E402
import train_siglip2 as TR  # noqa: E402
from config import Config, set_random_seed  # noqa: E402
from dataloaders import load_dataset  # noqa: E402
from dna_utils.run_identity import load_model_state_dict_for_extraction  # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch  # noqa: E402
from loss_siglip2 import DNACodonHashLoss  # noqa: E402
from model_siglip2 import SigLIP2SemanticOTModel  # noqa: E402
from p0_protocol import should_load_official_test_split  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402
from val_split import carve_val_indices, get_train_labels  # noqa: E402

for m in (TR, SR):
    assert os.path.realpath(m.__file__).startswith(WT + "/"), m.__file__
DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
TOPP = ("adaptive_topp_min", "adaptive_topp_max", "adaptive_topp_use_entropy")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize(DEV)


# ---- timed sparse solver (same function, same arguments) ------------------------------------------------------------
_orig_sparse = SR.sparse_uot_plan
_sparse_t = []


def _timed_sparse(*a, **k):
    sync(); t0 = time.perf_counter()
    r = _orig_sparse(*a, **k)
    sync(); _sparse_t.append(time.perf_counter() - t0)
    return r


SR.sparse_uot_plan = _timed_sparse


def restore_args(run):
    args = Config()
    sd = torch.load(os.path.join(run, "config.pt"), map_location="cpu")
    for k, v in sd.items():
        setattr(args, k, v)
    args.save_result_path = run
    args.save_log_path = os.path.join(run, "")
    args.save_model_state_path = os.path.join(run, "")
    args.device = DEV
    return args


def build(run):
    args = restore_args(run)
    model = SigLIP2SemanticOTModel(args).to(DEV)
    ck = os.path.join(run, "model_state_dict.pth")
    missing, unexpected, p3 = load_model_state_dict_for_extraction(model, ck, map_location=DEV)
    full = model.state_dict()
    bb = {v.untyped_storage().data_ptr() for k, v in full.items() if k.startswith("backbone.") and torch.is_tensor(v)}
    non_bb_missing = [k for k in missing if full[k].untyped_storage().data_ptr() not in bb]
    saved = torch.load(ck, map_location="cpu", weights_only=True)
    neq = [k for k, v in saved.items() if not torch.equal(v, full[k].detach().cpu())]
    strict = {"unexpected": list(unexpected), "n_missing": len(missing), "missing_not_backbone": non_bb_missing,
              "n_saved": len(saved), "saved_not_equal_after_load": neq,
              "pass": not unexpected and not non_bb_missing and not neq and len(saved) > 0}
    assert strict["pass"], strict
    resolved = apply_inference_epoch(model, ck, args)
    crit = DNACodonHashLoss(args).to(DEV)
    csd = torch.load(os.path.join(run, "criterion_state_dict.pth"), map_location=DEV)
    # lazily sized buffers (e.g. ema_text_anchor starts as shape [0] and takes the batch shape on first use): give them the
    # saved shape first, then load strictly. Attempt 1 (log _attempt1) failed on exactly this.
    resized = []
    for k, v in csd.items():
        cur = dict(crit.named_buffers()).get(k)
        if cur is not None and cur.numel() == 0 and tuple(cur.shape) != tuple(v.shape) and "." not in k:
            setattr(crit, k, torch.empty_like(v)); resized.append([k, list(v.shape)])
    crit.load_state_dict(csd, strict=True)
    return args, model, crit, resolved, {"checkpoint": [ck, sha(ck)], "config_pt": [os.path.join(run, "config.pt"),
                                         sha(os.path.join(run, "config.pt"))], "strict_load": strict,
                                         "criterion_state": {"strict": True, "lazily_sized_buffers_resized": resized}}


def one_batch(args):
    """The trainer's train dataset (same transform rule), the P0 carve, the first batch_size opt-train rows."""
    from torchvision import transforms as T
    transform = TR.get_transform("train")
    if getattr(args, "use_paired_aug_ntxent", False):
        cj = T.ColorJitter(0.4, 0.4, 0.4, 0.1)
        transform = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip(p=0.5),
                               T.RandomApply([cj], p=0.8), T.RandomGrayscale(p=0.2), T.ToTensor(),
                               T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    fc = args.siglip2_feature_cache_dir
    aug = all(os.path.exists(os.path.join(fc, f"visual_tokens_aug{i}.f16.npy")) for i in (0, 1))
    trainset, testset, _ = load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=transform,
        test_transform=TR.get_transform("test"), load_train=True, load_database=False,
        load_test=should_load_official_test_split(val_protocol_active=True, p0_refit_active=False),
        return_index=True, return_paired_aug_img=True, qwen_text_cache_path=args.qwen_text_cache_path,
        siglip2_feature_cache_dir=fc, force_pixel_decode=bool(args.use_paired_aug_ntxent and not aug))
    assert testset is None
    opt_idx, val_idx, strat = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio),
                                                seed=int(getattr(args, "val_split_seed", 42)))
    rows = opt_idx[: int(args.batch_size)].tolist()
    batch = next(iter(DataLoader(Subset(trainset, rows), batch_size=len(rows), shuffle=False, num_workers=0)))
    info = {"n_train": len(trainset), "n_opt": len(opt_idx), "n_val": len(val_idx), "strategy": str(strat),
            "rows_first5": rows[:5], "batch_size": len(rows), "aug_cache": aug,
            "has_text_frac": float(batch["has_text"].float().mean()) if "has_text" in batch else None,
            "keys": sorted(k for k in batch if not isinstance(batch[k], list))}
    return batch, info


def recorder(model, calls, label):
    orig = model.router.forward

    def rec(**kw):
        f = sys._getframe(1)
        while f is not None and not f.f_code.co_filename.endswith("model_siglip2.py"):
            f = f.f_back
        site = (f.f_lineno, linecache.getline(f.f_code.co_filename, f.f_lineno).strip()) if f else (None, "?")
        n0 = len(_sparse_t)
        sync(); t0 = time.perf_counter()
        r = orig(**kw)
        sync(); dt = time.perf_counter() - t0
        ts = sum(_sparse_t[n0:]) if len(_sparse_t) > n0 else 0.0
        with torch.no_grad():
            P = r["routing_matrix"].detach().float(); Pp = r["routing_matrix_premask"].detach().float()
            B, N, M = P.shape
            vm = kw.get("visual_mask")
            valid = vm.to(torch.bool) if vm is not None else torch.ones(B, N, dtype=torch.bool, device=P.device)
            pm = kw.get("part_mask")
            nz = (P > 0)
            rows = valid & (P.sum(-1) > 0)
            spp = nz.sum(-1)[rows].float()
            eps_now = model._current_sinkhorn_epsilon()
            eps_now = float(eps_now) if eps_now is not None else float(model.router.epsilon)
            g = kw.get("sparse_ot_gamma")
            calls.append({
                "forward": label, "call": len(calls), "site_line": site[0], "site": site[1],
                "sparse_ot_gamma": None if g is None else float(g),
                "gamma_expected_400xeps": 400.0 * eps_now, "epsilon_now": eps_now,
                "epsilon_override": kw.get("epsilon_override"),
                "topp_kwargs": {k: kw[k] for k in TOPP if k in kw},
                "part_mask": None if pm is None else {"shape": list(pm.shape), "n_false": int((~pm.to(torch.bool)).sum())},
                "visual_mask": None if vm is None else {"shape": list(vm.shape), "valid_frac": float(valid.float().mean())},
                "cost_bias": kw.get("cost_bias") is not None, "dustbin": kw.get("dustbin") is not None,
                "uot_lambda": [kw.get("uot_lambda_a"), kw.get("uot_lambda_b")],
                "plan_shape": [B, N, M],
                "plan_exact_zero_frac": float((P[valid] == 0).float().mean()),
                "premask_exact_zero_frac": float((Pp[valid] == 0).float().mean()),
                "rows_with_a_zero_frac": float((~nz)[rows].any(-1).float().mean()) if bool(rows.any()) else None,
                "slots_per_patch_mean": float(spp.mean()) if spp.numel() else None,
                "one_slot_patch_frac": float((spp == 1).float().mean()) if spp.numel() else None,
                "patches_per_slot_mean": [float(x) for x in nz.sum(1).float().mean(0)],
                "mass_on_invalid_rows": float(P[~valid].abs().sum()),
                "mass_on_masked_parts": (float(P[..., :pm.shape[1]][(~pm.to(torch.bool)).unsqueeze(1).expand(B, N, -1)].abs().sum())
                                         if pm is not None else None),
                "sparse_col_residual_max": (float(r["sparse_ot_col_residual"].max()) if r.get("sparse_ot_col_residual") is not None
                                            else None),
                "wall_s_call": dt, "wall_s_sparse_solve": ts, "wall_s_entropic_and_rest": dt - ts,
            })
            calls[-1]["_P"] = r["routing_matrix"].detach(); calls[-1]["_Pp"] = r["routing_matrix_premask"].detach()
        return r
    model.router.forward = rec
    return orig


def plan_distill_hand(out, target_key):
    t = out[target_key].detach().float(); s = out["free_plan_premask"].float()
    tr = t.sum(-1, keepdim=True); sr = s.sum(-1, keepdim=True)
    valid = tr.squeeze(-1) > 0
    if out.get("has_text_mask") is not None:
        valid = valid & out["has_text_mask"].to(torch.bool).unsqueeze(-1)
    pt = t / tr.clamp_min(1e-12); ps = s / sr.clamp_min(1e-12)
    kl = (pt * (pt.clamp_min(1e-12).log() - ps.clamp_min(1e-12).log())).sum(-1)
    return float(kl[valid].mean()), float(valid.float().mean())


def check_run(run, batch_cache):
    args, model, crit, resolved, prov = build(run)
    cfg = {k: getattr(args, k, None) for k in ("routing_sparse_ot_gamma_per_eps", "routing_sparse_ot_teacher_only", "routing_adaptive_topp",
                                               "no_routing_adaptive_topp", "routing_adaptive_topp_min", "routing_adaptive_topp_max",
                                               "plan_distill_target", "free_router", "free_router_readout", "routing_plan_detach_pool",
                                               "sinkhorn_epsilon_init", "sinkhorn_epsilon_final", "sinkhorn_schedule_horizon",
                                               "stop_after_epoch", "tag")}
    if "batch" not in batch_cache:
        batch_cache["batch"], batch_cache["info"] = one_batch(args)
    batch = batch_cache["batch"]
    dv = lambda k: batch[k].to(DEV) if batch.get(k) is not None else None  # noqa: E731
    calls = []
    # (a) training mode, caption-routed, as the trainer (v29 cached path): view 1 = aug0, view 2 = aug1, same captions
    set_random_seed(42)
    model.train(); crit.train()
    recorder(model, calls, "train_view1_caption")
    common = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                  cached_text_part_raw=dv("cached_text_part_raw"), cached_has_text=dv("has_text"),
                  cached_text_tokens=dv("cached_text_tokens"), cached_text_token_mask=dv("cached_text_token_mask"),
                  cached_text_foil_raw=None, cached_text_foil_valid=None)
    out = model(cached_visual_tokens_raw=dv("cached_visual_tokens_aug0"), cached_visual_global=dv("cached_visual_global_aug0"),
                cached_text_foil_tokens=None, cached_text_foil_token_mask=None, mec_image_ids=None, **common)
    del model.router.forward
    recorder(model, calls, "train_view2_caption")
    out2 = model(cached_visual_tokens_raw=dv("cached_visual_tokens_aug1"), cached_visual_global=dv("cached_visual_global_aug1"),
                 compute_text_foil=False, **common)
    del model.router.forward
    v1 = [c for c in calls if c["forward"] == "train_view1_caption"]
    teacher = [c for c in v1 if c["sparse_ot_gamma"] is not None]
    student = [c for c in v1 if "self.router(**_kw)" in c["site"]]
    links = {
        "routing_mode_view1": out["routing_mode"], "routing_mode_view2": out2["routing_mode"],
        "n_calls_view1": len(v1), "n_teacher_calls_with_gamma_view1": len(teacher),
        "local_routing_matrix_is_teacher_plan": bool(len(teacher) == 1 and torch.equal(out["local_routing_matrix"], teacher[0]["_P"])),
        "routing_matrix_premask_is_teacher_premask": bool(len(teacher) == 1 and torch.equal(out["routing_matrix_premask"], teacher[0]["_Pp"])),
        "free_plan_premask_is_student_premask": bool(len(student) == 1 and torch.equal(out["free_plan_premask"], student[0]["_Pp"])),
    }
    # the real criterion (same call as the trainer, no backward) and the plan-distillation target
    try:
        ld = crit(outputs=out, labels=None, multi_hot_labels=None, epoch=int(resolved.epoch), pixel_target=None,
                  outputs_view2=out2, enable_counterfactual=True, outputs_notext=None, outputs_notext_view2=None,
                  outputs_clean=None, rows=None)
        crit_pd = float(ld["loss_plan_distill"]); crit_err = None
        finite = {k: bool(torch.isfinite(v).all()) for k, v in ld.items() if torch.is_tensor(v)}
    except Exception as ex:                                              # recorded, not hidden
        crit_pd, crit_err, finite = None, f"{type(ex).__name__}: {ex}", {}
    hand_post, cov_post = plan_distill_hand(out, "local_routing_matrix")
    hand_pre, _ = plan_distill_hand(out, "routing_matrix_premask")
    links.update({"plan_distill_target_arg": args.plan_distill_target, "criterion_loss_plan_distill": crit_pd,
                  "criterion_error": crit_err, "criterion_all_finite": all(finite.values()) if finite else None,
                  "hand_kl_target_postmask": hand_post, "hand_kl_target_premask": hand_pre,
                  "valid_row_coverage_postmask_target": cov_post,
                  "criterion_equals_postmask_hand": (crit_pd is not None and abs(crit_pd - hand_post) <= 1e-5 * max(1.0, abs(hand_post))),
                  "criterion_differs_from_premask_hand": (crit_pd is not None and abs(crit_pd - hand_pre) > 1e-6)})
    # (b) eval mode, no captions, as encode_split (clean cached view)
    model.eval()
    recorder(model, calls, "eval_nocaption")
    with torch.no_grad():
        oe = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                   cached_visual_tokens_raw=dv("cached_visual_tokens_raw"), cached_visual_global=dv("cached_visual_global"),
                   cached_text_part_raw=None, cached_has_text=None)
    del model.router.forward
    links["routing_mode_eval"] = oe["routing_mode"]
    for c in calls:
        c.pop("_P", None); c.pop("_Pp", None)
        c["kind"] = ("teacher (caption-routed main)" if c["sparse_ot_gamma"] is not None else
                     "student (aux)" if "self.router(**_kw)" in c["site"] else
                     "ground (aux)" if "_gkw" in c["site"] else "main (base kwargs)")
    # expectations
    exp = []
    for c in calls:
        cap = c["forward"].startswith("train") and c["kind"].startswith("teacher")
        # attempt 2 matched "main" inside "teacher (caption-routed main)": compare the exact label
        if c["forward"].startswith("train") and c["kind"] == "main (base kwargs)":
            exp.append((c["call"], "caption-routed main call must carry gamma", False))
        if cap:
            exp.append((c["call"], "gamma == 400 x eps", abs(c["sparse_ot_gamma"] - c["gamma_expected_400xeps"]) <= 1e-9 * c["gamma_expected_400xeps"]))
            exp.append((c["call"], "no top-p kwargs", not c["topp_kwargs"]))
            exp.append((c["call"], "exact zeros", c["plan_exact_zero_frac"] > 0.0))
            exp.append((c["call"], "no mass on masked rows/parts", c["mass_on_invalid_rows"] == 0.0 and (c["mass_on_masked_parts"] in (None, 0.0))))
        else:
            exp.append((c["call"], "no gamma", c["sparse_ot_gamma"] is None))
            exp.append((c["call"], "top-p kwargs = config", c["topp_kwargs"].get("adaptive_topp_min") == args.routing_adaptive_topp_min
                        and c["topp_kwargs"].get("adaptive_topp_max") == args.routing_adaptive_topp_max))
    for k in ("local_routing_matrix_is_teacher_plan", "routing_matrix_premask_is_teacher_premask", "free_plan_premask_is_student_premask",
              "criterion_equals_postmask_hand", "criterion_differs_from_premask_hand"):
        exp.append((None, k, bool(links[k])))
    exp.append((None, "routing modes text / text / free_router",
                (links["routing_mode_view1"], links["routing_mode_view2"], links["routing_mode_eval"]) == ("text", "text", "free_router")))
    exp.append((None, "config TSOT + top-p + postmask", cfg["routing_sparse_ot_teacher_only"] is True and cfg["routing_adaptive_topp"] is True
                and not cfg["no_routing_adaptive_topp"] and cfg["plan_distill_target"] == "postmask"
                and float(cfg["routing_sparse_ot_gamma_per_eps"]) == 400.0))
    ok = all(e[2] for e in exp)
    return {"run": run, "provenance": prov, "inference_epoch": resolved.epoch, "inference_epoch_source": resolved.source,
            "effective_sinkhorn_epsilon": resolved.effective_sinkhorn_epsilon, "config": cfg, "calls": calls, "links": links,
            "expectations": [{"call": a, "check": b, "pass": bool(c)} for a, b, c in exp], "pass": ok}


def main():
    t0 = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    runs = []
    for gp in RUN_GLOBS:
        m = sorted(glob.glob(gp)); assert len(m) == 1, (gp, m); runs.append(m[0])
    cache, res = {}, []
    for run in runs:
        print(f"== {os.path.basename(run)} on {DEV}", flush=True)
        r = check_run(run, cache)
        res.append(r)
        for c in r["calls"]:
            print(f"  [{c['forward']:<20}] #{c['call']} {c['kind']:<30} line {c['site_line']}: gamma={c['sparse_ot_gamma']} "
                  f"(400eps={c['gamma_expected_400xeps']:.4g}) topp={bool(c['topp_kwargs'])} part_mask={c['part_mask'] is not None} "
                  f"vis_mask={c['visual_mask'] is not None} zero={c['plan_exact_zero_frac']:.3f} premask_zero={c['premask_exact_zero_frac']:.3f} "
                  f"slots/patch={c['slots_per_patch_mean']:.2f} patches/slot={[round(x, 1) for x in c['patches_per_slot_mean']]} "
                  f"t_call={c['wall_s_call'] * 1e3:.1f}ms t_sparse={c['wall_s_sparse_solve'] * 1e3:.1f}ms", flush=True)
        print("  links:", json.dumps(r["links"]), flush=True)
        print("  PASS" if r["pass"] else "  FAIL: " + str([e for e in r["expectations"] if not e["pass"]]), flush=True)
    rec = {"started": t0, "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "script": [os.path.abspath(__file__), sha(os.path.abspath(__file__))], "device": str(DEV),
           "gpu": torch.cuda.get_device_name(DEV) if DEV.type == "cuda" else None,
           "shared_sources_sha": {f: sha(os.path.join(WT, f)) for f in ("model_siglip2.py", "config.py", "train_siglip2.py",
                                                                         "loss_siglip2.py", "models/semantic_router.py", "models/sparse_ot.py")},
           "batch": cache.get("info"), "runs": res, "pass": all(r["pass"] for r in res)}
    with open(OUT, "x") as f:
        json.dump(rec, f, indent=1, default=str)
    print("ALL PASS" if rec["pass"] else "SOME FAIL", flush=True)
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
