"""MAQ extraction (PREREGISTRATION_MAQ.md section 2). ONE run checkpoint, validation queries only, CPU. Must run under the BIOG wrapper:
  CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 stageRA/postbio_score.py --mode BIOG -- stageMAQ/maq_extract.py \
      --result_dir <run>/epoch_ckpt/eXXX --sr_codes <attempt-2 npz> --out OUT.npz
Observation-only hooks (quantizer forward, codon-head pre/forward) record z, the STE tokens, indices, squared-L2 distances, every head's
input / kwargs / raw base indices. Offline, with the model's own codebooks and heads, every (query, local slot, codeword) gets the raw codon
of the head fed x = z_m + (C_mk - z_m) (the quantizer's STE arithmetic). Gates R1-R5 must all hold or nothing is written.
"""
import argparse
import hashlib
import json
import os
import sys

WT = "/home/yschoi/gdna_textdiag"
TD = os.path.join(WT, "result", "analysis", "textdiag_2026-10")
SR = os.path.join(TD, "stageSR")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def state_digest(model):
    import torch
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        if torch.is_tensor(v):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


PREFLIGHT_PROTOCOL = "maq-preflight-v1"


def check_parts(ms):
    """(v2, after run1 rc 10) the imported model module must be the 5-slot build (global + 4 local); refuse before any constructor."""
    tot, loc = int(getattr(ms, "NUM_SEMANTIC_PARTS", -1)), int(getattr(ms, "NUM_LOCAL_PARTS", -1))
    if (tot, loc) != (5, 4):
        raise RuntimeError(f"[maq] model module has NUM_SEMANTIC_PARTS={tot}, NUM_LOCAL_PARTS={loc}; need 5 / 4 "
                           f"(GDNA_NUM_SEMANTIC_PARTS=5 must be set before Python starts)")
    return {"num_semantic_parts": tot, "num_local_parts": loc}


def runtime_asserts(model):
    q = model.quantizer
    checks = {
        "disable_global_gate True": bool(getattr(model, "disable_global_gate", False)) is True,
        "codon_residual_gamma 0": float(getattr(model, "codon_residual_gamma", 1.0)) == 0.0,
        "codon_text_anchor False": bool(getattr(model, "codon_text_anchor", True)) is False,
        "codon_input_source not routed": str(getattr(model, "codon_input_source", "")) != "routed",
        "quantizer distance_mode euclidean": str(getattr(q, "distance_mode", "")) == "euclidean",
        "quantizer sphere_local False": bool(getattr(q, "sphere_local", True)) is False,
        "quantizer bypass False": bool(getattr(q, "bypass", True)) is False,
        "model in eval": model.training is False,
        "five codon heads": len(model.codon_heads) == 5,
    }
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise RuntimeError(f"[maq] runtime conditions not met: {bad}")
    return checks


class Recorder:
    def __init__(self, model):
        self.q_calls, self.h_pre, self.h_out = [], {m: [] for m in range(5)}, {m: [] for m in range(5)}
        self.handles = [model.quantizer.register_forward_hook(self._q)]
        for m, head in enumerate(model.codon_heads):
            self.handles.append(head.register_forward_pre_hook(self._pre(m), with_kwargs=True))
            self.handles.append(head.register_forward_hook(self._post(m)))

    def _q(self, mod, args, out):
        self.q_calls.append({"z": args[0].detach().clone(), "st": out["quantized_tokens"].detach().clone(),
                             "idx": out["codebook_indices"].detach().clone(), "dist": out["codebook_distances"].detach().clone()})

    def _pre(self, m):
        def f(mod, args, kwargs):
            self.h_pre[m].append({"x": args[0].detach().clone(), "residual_none": kwargs.get("residual") is None,
                                  "gamma": float(kwargs.get("gamma", 0.0)), "text_none": kwargs.get("text_chunks") is None})
        return f

    def _post(self, m):
        def f(mod, args, out):
            self.h_out[m].append(out["base_indices"].detach().clone())
        return f

    def remove(self):
        for h in self.handles:
            h.remove()


def codon_table(model, z, active):
    """T[b, m-1, k, 3] raw codon of head m fed z_m + (C_mk - z_m); -1 for inactive codewords. Also returns the STE input at each k."""
    import torch
    C = model.quantizer.get_effective_codebooks()                       # [5, K, D]
    B, M, D = z.shape
    K = C.shape[1]
    T = torch.full((B, 4, K, 3), -1, dtype=torch.int64)
    for m in range(1, 5):
        zm = z[:, m, :].unsqueeze(1)                                     # [B, 1, D]
        x = zm + (C[m].unsqueeze(0) - zm)                                # [B, K, D], same arithmetic as the STE
        o = model.codon_heads[m](x.reshape(B * K, D), residual=None, gamma=0.0, text_chunks=None)["base_indices"].reshape(B, K, 3)
        o = o.to(torch.int64)
        T[:, m - 1] = torch.where(active[m].view(1, K, 1), o, torch.full_like(o, -1))
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result_dir", required=True)
    ap.add_argument("--sr_codes", required=True, help="the attempt-2 SR npz of the same checkpoint (population + final codes)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config_pt", required=True, help="the config.pt the args.txt sign helper must select (manifest)")
    ap.add_argument("--config_sha", required=True)
    ap.add_argument("--preflight", action="store_true", help="(v2) build + load + runtime asserts + config binding only; reads no data, "
                    "writes OUT (.json) once")
    a = ap.parse_args()
    if a.preflight:
        assert a.out.endswith(".json") and not os.path.exists(a.out), "--preflight --out must be a new .json"
    else:
        assert a.out.endswith(".npz") and not os.path.exists(a.out), "--out must be a new .npz"
    sys.path.insert(0, WT)
    sys.path.insert(0, os.path.join(WT, "scripts"))
    sys.path.insert(0, SR)
    sys.path.insert(0, os.path.join(TD, "stageRA"))
    import numpy as np
    import torch
    import model_siglip2 as MS
    import dataloaders as DL
    import train_siglip2 as TR
    import extraction_siglip2 as EX
    import sr_codes as SC
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    from slot_aware_projection import batch_global_first
    from torch.utils.data import Subset
    from val_split import carve_val_indices, get_train_labels
    for mod in (MS, DL, TR, EX):
        assert mod.__file__.startswith(WT + "/"), mod.__file__
    parts = check_parts(MS)                                                # before any constructor
    wrapper = SC.verify_biog_wrapper(MS.SigLIP2SemanticOTModel.forward, MS.__file__)
    if torch.cuda.is_available():
        raise RuntimeError("[maq] CUDA is visible; run with CUDA_VISIBLE_DEVICES= (CPU is part of the contract)")
    dev = "cpu"
    ref = dict(np.load(a.sr_codes))
    side_ref = json.load(open(os.path.splitext(a.sr_codes)[0] + ".json"))
    ckpt = os.path.join(a.result_dir, "model_state_dict.pth")
    ck_sha = sha(ckpt)
    if ck_sha != side_ref["checkpoint_sha256"]:
        raise RuntimeError(f"[maq] checkpoint {ck_sha} != the SR codes' checkpoint {side_ref['checkpoint_sha256']}")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import maq_config_bind as CB
    cfg_bind = CB.check(a.result_dir, a.config_pt, a.config_sha)          # refuses before the parse below reads config.pt
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt"))
    assert args.hash_target_mode == "siglip_cos"
    args.device = dev
    args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args)
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    bad = [k for k in res.missing_keys if "backbone." not in k]
    assert not bad and not res.unexpected_keys, (bad[:5], res.unexpected_keys[:5])
    resolved = apply_inference_epoch(model, ckpt, args)
    model.to(dev).eval()
    rt = runtime_asserts(model)
    dig0 = state_digest(model)
    if a.preflight:
        rec = {"protocol": PREFLIGHT_PROTOCOL, "preflight": True, "result_dir": a.result_dir, "checkpoint_sha256": ck_sha,
               "sr_codes_sha256": sha(a.sr_codes), "num_semantic_parts": parts["num_semantic_parts"], "num_local_parts": parts["num_local_parts"],
               "runtime": rt, "config_pt": cfg_bind, "state_digest": dig0, "state_digest_after": state_digest(model), "wrapper": wrapper,
               "device": dev, "env": {k: os.environ.get(k) for k in ("GDNA_NUM_SEMANTIC_PARTS", "CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE",
                                                                      "TRANSFORMERS_OFFLINE", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "POSTBIO_DUMP")}}
        ok = rec["state_digest"] == rec["state_digest_after"]
        with open(a.out, "w") as f:
            json.dump({**rec, "pass": ok}, f, indent=1)
        print(json.dumps({"preflight": ok, "num_semantic_parts": rec["num_semantic_parts"]}))
        # rc: 1 on a failed record; on a passing record the BIOG wrapper ends with its own no-deployment-forward exit 3
        # (maq_preflight_check.py accepts exactly that, bound to this new identity record)
        sys.exit(0 if ok else 1)
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
        test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False,
        return_index=True, return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
        siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    opt_idx, val_idx, strat = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio),
                                                seed=int(getattr(args, "val_split_seed", 42)))
    if not np.array_equal(val_idx.astype(np.int64), ref["q_rows"]):
        raise RuntimeError("[maq] validation rows differ from the SR codes' q_rows")
    dl = torch.utils.data.DataLoader(Subset(trainset, val_idx.tolist()), batch_size=args.batch_size, shuffle=False,
                                     num_workers=0, drop_last=False)
    rec = Recorder(model)
    try:
        with torch.no_grad():
            q = EX.encode_split(model, dl, dev, split_name="maq-query")
            nb = len(rec.q_calls)
            assert nb == len(dl) and all(len(rec.h_pre[m]) == nb and len(rec.h_out[m]) == nb for m in range(5)), \
                (nb, len(dl), [len(rec.h_pre[m]) for m in range(5)])
            active = model.quantizer.get_effective_active_mask().cpu()
            gates = {"R1": True, "R2": True, "R3": True, "R3_ste": True, "R5": True}
            T_all, dist_all, idx_all, raw_all = [], [], [], []
            C = model.quantizer.get_effective_codebooks()
            for i, qc in enumerate(rec.q_calls):
                z, st, idx, dist = qc["z"], qc["st"], qc["idx"], qc["dist"]
                for m in range(5):
                    p = rec.h_pre[m][i]
                    gates["R1"] &= bool(torch.equal(p["x"], st[:, m, :]))
                    gates["R2"] &= p["residual_none"] and p["gamma"] == 0.0 and p["text_none"]
                T = codon_table(model, z, active)
                raw = torch.stack([rec.h_out[m][i].to(torch.int64) for m in range(5)], dim=1)        # [B, 5, 3]
                for m in range(1, 5):
                    got = T[torch.arange(z.shape[0]), m - 1, idx[:, m]]
                    gates["R3"] &= bool(torch.equal(got, raw[:, m]))
                    x0 = z[:, m, :] + (C[m][idx[:, m]] - z[:, m, :])
                    gates["R3_ste"] &= bool(torch.equal(x0, st[:, m, :]))
                order = torch.argsort(dist[:, 1:, :], dim=-1, stable=True)[..., 0]
                gates["R5"] &= bool(torch.equal(order, idx[:, 1:]))
                T_all.append(T.to(torch.int8))
                dist_all.append(dist[:, 1:, :].float())
                idx_all.append(idx[:, 1:].to(torch.int64))
                raw_all.append(raw.reshape(raw.shape[0], 15).to(torch.int8))
    finally:
        rec.remove()
    dig1 = state_digest(model)
    T_np = torch.cat(T_all).numpy()
    raw15 = torch.cat(raw_all).numpy()
    final = q["base_indices"].astype(np.int8)
    proj = batch_global_first(raw15)
    gates["R4_biog_of_raw_equals_wrapper_final"] = bool(np.array_equal(proj.astype(np.int8), final))
    gates["R4_final_equals_sr_attempt2_q_dna"] = bool(np.array_equal(final, ref["q_dna"].astype(np.int8)))
    gates["R4_paths_equal"] = bool(np.array_equal(np.asarray(q["image_paths"]), ref["q_paths"]))
    gates["state_unchanged"] = dig0 == dig1
    ok = all(gates.values())
    print(json.dumps({"gates": gates, "n_query": int(len(val_idx)), "batches": nb}))
    if not ok:
        print("[maq] a gate failed; nothing written", file=sys.stderr)
        sys.exit(1)
    np.savez(a.out, q_rows=val_idx.astype(np.int64), q_paths=np.asarray(q["image_paths"]), dist=torch.cat(dist_all).numpy(),
             idx=torch.cat(idx_all).numpy(), table=T_np, raw15=raw15, final15=final, global_raw=raw15[:, :3],
             active=active[1:].numpy())
    merged = int(sum(len(np.unique(T_np[:, m][T_np[:, m, :, 0] >= 0].reshape(-1, 3), axis=0)) for m in range(4)))
    side = {"result_dir": a.result_dir, "checkpoint_sha256": ck_sha, "epoch": getattr(resolved, "epoch", None), "dataset": args.dataset,
            "split": strat, "n_query": int(len(val_idx)), "sr_codes": os.path.abspath(a.sr_codes), "sr_codes_sha256": sha(a.sr_codes),
            "gates": gates, "runtime": rt, "config_pt": cfg_bind, "state_digest": [dig0, dig1], "wrapper": wrapper, "device": dev,
            "distinct_raw_codons_over_table_all_slots": merged, "npz_sha256": sha(a.out),
            "maq_extract_sha256": sha(os.path.abspath(__file__)), "imported_sources": SC.imported_sources()}
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(side, f, indent=1)
    print("[maq] written", a.out)


if __name__ == "__main__":
    main()
