"""stageSI/si_diag.py -- Sinkhorn iteration-count diagnostic (user order 2026-12-06; no training, no source change).

Question: the router runs `_log_sinkhorn` with num_iters = 20 (an untuned default, no CLI flag). Is the plan converged at 20?

Subcommands
  plan   --ckpt_dir D --epoch E --batches F --out OUT.json            (CPU; CUDA_VISIBLE_DEVICES='')
         Builds the trainer's view-1 training forward (stageWD/wdiag.py helpers, fresh model copy per batch, no gradient)
         and one deployment (eval, caption-free) forward on the same fixed opt_train batch. Captures the keyword
         arguments of every router call (train: teacher = call 1, student = call 2; eval: deploy = call 1), then re-solves
         each captured call with num_iters in ITERS and compares with the REF solve.
  codes  --ckpt_dir D --iters 20,10,50,200 --out_dir O                 (GPU)
         The trainer's mid-eval (val query vs opt-train DB, RAW codes, extraction_siglip2.encode_split + evaluation_siglip2)
         with model.router.num_iters set to each value in turn; writes metrics + codes per value. The first value must be 20
         (control: equals the logged eval_* row of that epoch, checked by si_check.py).
Nothing writes into a run directory. Outputs refuse to overwrite.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.dirname(HERE)
WT = "/home/yschoi/gdna_textdiag"
for _p in (os.path.join(WT, "scripts"), WT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ITERS = (1, 2, 5, 10, 15, 20, 30, 50, 100, 200, 500, 1000)
REF = 2000


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(obj, path):
    if os.path.lexists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
    os.replace(path + ".tmp", path)


def finite(x, what):
    if not math.isfinite(float(x)):
        raise SystemExit(f"non-finite {what}: {x!r}")
    return float(x)


# ----------------------------------------------------------------------------------------------------------------- plan
def capture(model, fkw):
    import torch
    calls = []
    orig = model.router.forward

    def fwd(*a, **kw):
        assert not a, "router called positionally"
        calls.append({k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kw.items()})
        return orig(**kw)
    model.router.forward = fwd
    try:
        with torch.no_grad():
            model(**fkw)
    finally:
        del model.router.forward
    return calls


def solve(router, kw, n):
    import torch
    router.num_iters = int(n)
    with torch.no_grad():
        o = router(**kw)
    return {k: o[k].double() for k in ("routing_matrix", "routing_matrix_premask", "semantic_visual_tokens", "ot_cost")}


def compare(o, r, prev=None):
    import torch
    P, Pr = o["routing_matrix"], r["routing_matrix"]
    Q, Qr = o["routing_matrix_premask"], r["routing_matrix_premask"]
    has = Qr.sum(-1) > 0                                                     # [B, N] patches with mass in the reference
    l1_post_img = (P - Pr).abs().sum((1, 2)) / Pr.sum((1, 2)).clamp_min(1e-30)
    l1_pre_img = (Q - Qr).abs().sum((1, 2)) / Qr.sum((1, 2)).clamp_min(1e-30)
    m, mr = P > 0, Pr > 0
    set_changed = ((m != mr).any(-1) & has).double().sum() / has.double().sum()
    cell_dis = ((m != mr) & has.unsqueeze(-1)).double().sum() / (has.double().sum() * P.shape[-1])
    top1 = ((Q.argmax(-1) != Qr.argmax(-1)) & has).double().sum() / has.double().sum()
    tok = torch.nn.functional.cosine_similarity(o["semantic_visual_tokens"], r["semantic_visual_tokens"], dim=-1)   # [B, M]
    ot = (o["ot_cost"] - r["ot_cost"]).abs() / r["ot_cost"].abs().clamp_min(1e-30)
    res = {"rel_l1_post_mean": float(l1_post_img.mean()), "rel_l1_post_max": float(l1_post_img.max()),
           "rel_l1_pre_mean": float(l1_pre_img.mean()), "rel_l1_pre_max": float(l1_pre_img.max()),
           "mask_cell_disagree": float(cell_dis), "mask_set_changed_patch_frac": float(set_changed),
           "top1_changed_patch_frac": float(top1),
           "token_1mcos_mean": float((1 - tok).mean()), "token_1mcos_max": float((1 - tok).max()),
           "ot_rel_mean": float(ot.mean()), "ot_rel_max": float(ot.max()),
           "n_images": int(P.shape[0]), "n_patches_with_mass": int(has.sum())}
    if prev is not None:
        res["succ_rel_l1_pre_mean"] = float(((Q - prev["routing_matrix_premask"]).abs().sum((1, 2))
                                             / Q.sum((1, 2)).clamp_min(1e-30)).mean())
    for k, v in res.items():
        finite(v, k)
    return res


def cmd_plan(a):
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise SystemExit("plan is CPU only: CUDA_VISIBLE_DEVICES=''")
    import torch
    sys.path.insert(0, os.path.join(TD, "stageWD"))
    import wdiag as W                                                     # the 11-25 fidelity-checked trainer-forward helpers
    ckpt_dir = os.path.abspath(a.ckpt_dir)
    args = W.load_args(ckpt_dir)
    bat = json.load(open(a.batches))
    assert bat["dataset"] == W.ds_key(args)
    tr, _, _, _ = W.build_trainset(args)
    mpath = os.path.join(ckpt_dir, "model_state_dict.pth")
    pristine = W.pristine_model(args, mpath)
    assert int(pristine.router.num_iters) == 20, pristine.router.num_iters
    ids = [int(x) for x in a.batch_ids.split(",")] if a.batch_ids else list(range(len(bat["trainset_index_batches"])))
    roles = {"train": ("teacher", "student"), "eval": ("deploy",)}
    acc = {}
    eps_seen = set()
    for b in ids:
        rows = bat["trainset_index_batches"][b]
        W.assert_rows_opt(tr, rows, args)
        batch = W.collate(tr, rows)
        f1, _, _ = W.trainer_inputs(batch, pristine)
        model = copy.deepcopy(pristine)
        crit = W.LS.DNACodonHashLoss(args).to("cpu")
        W.prepare_epoch(model, crit, args, a.epoch)                     # train mode, the trainer's per-epoch setters
        torch.manual_seed(1000 + b)
        calls = {"train": capture(model, f1)}
        model = copy.deepcopy(pristine)                                  # fresh copy: no EMA update from the train forward
        W.prepare_epoch(model, W.LS.DNACodonHashLoss(args).to("cpu"), args, a.epoch)
        model.eval()
        fe = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                  cached_visual_tokens_raw=f1["cached_visual_tokens_raw"], cached_visual_global=f1["cached_visual_global"])
        calls["eval"] = capture(model, fe)
        for mode, rl in roles.items():
            if len(calls[mode]) != len(rl):
                raise SystemExit(f"{mode} forward made {len(calls[mode])} router calls, expected {len(rl)} ({rl})")
            for role, kw in zip(rl, calls[mode]):
                eps_seen.add((role, kw.get("epsilon_override")))
                router = model.router
                ref = solve(router, kw, REF)
                ref2 = solve(router, kw, REF // 2)
                d = acc.setdefault(role, {"ref_vs_half": [], "by_iters": {str(n): [] for n in ITERS}})
                d["ref_vs_half"].append(compare(ref2, ref))
                prev = None
                for n in ITERS:
                    o = solve(router, kw, n)
                    pm1 = solve(router, kw, n - 1) if n > 1 else None
                    d["by_iters"][str(n)].append(compare(o, ref, pm1))
                router.num_iters = 20
        print(f"batch {b} done", flush=True)

    def agg(lst):
        keys = lst[0].keys()
        out = {}
        for k in keys:
            vals = [x[k] for x in lst]
            if k.endswith("_max"):
                out[k] = max(vals)
            elif k.startswith("n_"):
                out[k] = int(sum(vals))
            else:
                out[k] = float(sum(v * x["n_images"] for v, x in zip(vals, lst)) / sum(x["n_images"] for x in lst))
        return out
    res = {"ckpt_dir": ckpt_dir, "epoch": a.epoch, "model_sha256": sha256(mpath), "tool_sha256": sha256(__file__),
           "wdiag_sha256": sha256(os.path.join(TD, "stageWD", "wdiag.py")), "batches_file": os.path.abspath(a.batches),
           "batch_ids": ids, "ref_iters": REF, "iters": list(ITERS),
           "epsilon_overrides_seen": sorted([[r, (None if e is None else float(e))] for r, e in eps_seen], key=str),
           "roles": {role: {"ref_vs_half": agg(d["ref_vs_half"]), "by_iters": {n: agg(v) for n, v in d["by_iters"].items()}}
                     for role, d in acc.items()},
           "note": "means are image-weighted over the batches; *_max are maxima over images; mask = post top-p support"}
    dump(res, a.out)
    print(json.dumps({r: {"20": res["roles"][r]["by_iters"]["20"]["rel_l1_pre_mean"],
                          "ref_vs_half": res["roles"][r]["ref_vs_half"]["rel_l1_pre_mean"]} for r in res["roles"]}))


# ---------------------------------------------------------------------------------------------------------------- codes
def cmd_codes(a):
    import numpy as np
    import torch
    import model_siglip2 as MS
    import dataloaders as DL
    import train_siglip2 as TR
    import extraction_siglip2 as EX
    from evaluation_siglip2 import evaluate_retrieval, evaluate_code_collapse, resolve_map_at_r
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    for _m in (MS, DL, TR, EX):
        assert _m.__file__.startswith(WT + "/"), _m.__file__
    iters = [int(x) for x in a.iters.split(",")]
    assert iters[0] == 20, "the first value must be the control 20"
    os.makedirs(a.out_dir, exist_ok=False)
    args = parse_args_txt(os.path.join(a.ckpt_dir, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = dev
    args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args)
    ckpt = os.path.join(a.ckpt_dir, "model_state_dict.pth")
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    bad = [k for k in res.missing_keys if "backbone." not in k]
    assert not bad and not res.unexpected_keys, (bad[:5], res.unexpected_keys[:5])
    resolved = apply_inference_epoch(model, ckpt, args)
    model.to(dev).eval()
    assert int(model.router.num_iters) == 20
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
        test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False, return_index=True,
        return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
        siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from torch.utils.data import Subset
    from val_split import carve_val_indices, get_train_labels
    opt_idx, val_idx, strat = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio),
                                                seed=int(getattr(args, "val_split_seed", 42)))
    mk = lambda idx: torch.utils.data.DataLoader(Subset(trainset, idx.tolist()), batch_size=args.batch_size,  # noqa: E731
                                                 shuffle=False, num_workers=0, drop_last=False)
    summary = {"ckpt_dir": os.path.abspath(a.ckpt_dir), "model_sha256": sha256(ckpt), "tool_sha256": sha256(__file__),
               "epoch": getattr(resolved, "epoch", None), "split": strat, "n_val": int(len(val_idx)), "n_db": int(len(opt_idx)),
               "device": dev, "by_iters": {}}
    for n in iters:
        model.router.num_iters = n
        ext = EX.encode_split(model, mk(val_idx), dev, split_name=f"val-n{n}")
        ext_db = EX.encode_split(model, mk(opt_idx), dev, split_name=f"db-n{n}")
        r = evaluate_retrieval(ext, ext_db, distance_mode=str(getattr(args, "dna_distance_mode", "base")),
                               precision_at_k_list=(1, 5, 10, 50, 100), remove_self_match=False,
                               map_at_r=resolve_map_at_r(args.dataset))
        c = evaluate_code_collapse(ext_db, codebook_size=int(getattr(args, "codebook_size", 32)))
        np.savez_compressed(os.path.join(a.out_dir, f"codes_n{n}.npz"), val_cb=ext["codebook_indices"], val_base=ext["base_indices"],
                            db_cb=ext_db["codebook_indices"], db_base=ext_db["base_indices"])
        summary["by_iters"][str(n)] = {"eval_mAP_at_R": finite(r["mAP_at_R"], "mAP_at_R"), "eval_mAP": finite(r["mAP"], "mAP"),
                                       "eval_unique_code_ratio": finite(c["unique_code_ratio"], "unique"),
                                       "eval_dead_code_ratio_mean": finite(np.mean(c["dead_code_ratio"]), "dead")}
        print(n, summary["by_iters"][str(n)], flush=True)
    model.router.num_iters = 20
    dump(summary, os.path.join(a.out_dir, "summary.json"))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan")
    p.add_argument("--ckpt_dir", required=True); p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--batches", required=True); p.add_argument("--out", required=True); p.add_argument("--batch_ids", default="")
    c = sp.add_parser("codes")
    c.add_argument("--ckpt_dir", required=True); c.add_argument("--iters", default="20,10,50,200"); c.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    {"plan": cmd_plan, "codes": cmd_codes}[a.cmd](a)


if __name__ == "__main__":
    main()
