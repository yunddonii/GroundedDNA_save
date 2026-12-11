"""T2C extraction (PREREGISTRATION_T2C.md sections 2, 3, 6). ONE manifest entry (base x dataset), BOTH the validation queries and the
opt_train gallery, CPU, no training. Must run under the BIOG wrapper:
  CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 stageRA/postbio_score.py --mode BIOG -- stageT2C/t2c_extract.py \
      --manifest stageT2C/t2c_manifest.json --manifest_sha SHA --entry CURRENT_coco --out OUT.npz
Observation-only hooks (stageMAQ Recorder: quantizer forward, codon-head pre/forward) record z, the STE tokens, indices, squared-L2
distances and every head's raw codon. Offline, with the model's own codebooks and heads (t2c_rules.batch_rules), every row gets the raw
15-nt code of the rules K1 / W / E / R0-R2 (local slots 1-4; slot 0 raw unchanged). The BIOG projection of the rule codes is done by
t2c_score.py; here the wrapper's final (BIOG of the real forward) must equal the SR attempt-2 q_dna / g_dna bitwise.
Gates (all must hold or nothing is written): manifest sha; checkpoint / SR codes / config.pt identities; 5-slot build; no CUDA; runtime
asserts (stageMAQ); rows / paths / labels = SR attempt-2 (both sides); one quantizer call and five head calls per batch; per batch the
head input = the recorded STE token, k1 = assigned index, K1 raw = hooked raw; linearity max |logits(mix) - (w1 l1 + w2 l2)| <= 1e-5;
wrapper final = SR q_dna / g_dna; state digest unchanged.
"""
import argparse
import hashlib
import json
import os
import sys

WT = "/home/yschoi/gdna_textdiag"
TD = os.path.join(WT, "result", "analysis", "textdiag_2026-10")
SR = os.path.join(TD, "stageSR")
MAQ = os.path.join(TD, "stageMAQ")
HERE = os.path.dirname(os.path.abspath(__file__))
LIN_TOL = 1e-5


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_entry(manifest, manifest_sha, entry):
    got = sha(manifest)
    if got != manifest_sha:
        raise RuntimeError(f"[t2c] manifest sha {got} != {manifest_sha}")
    m = json.load(open(manifest))
    if entry.startswith("_") or entry not in m:
        raise RuntimeError(f"[t2c] entry {entry!r} not in the manifest")
    return m[entry]


def run_split(model, loader, dev, EX, MX, R, e, side, rows, C, active, gates):
    import numpy as np
    import torch
    rec = MX.Recorder(model)
    raw_parts, info_parts, lin, lin32 = {}, {}, 0.0, 0.0
    try:
        with torch.no_grad():
            out = EX.encode_split(model, loader, dev, split_name=f"t2c-{side}")
        nb = len(rec.q_calls)
        gates[f"{side}_one_quantizer_and_five_head_calls_per_batch"] = (
            nb == len(loader) and all(len(rec.h_pre[m]) == nb and len(rec.h_out[m]) == nb for m in range(5)))
        if not gates[f"{side}_one_quantizer_and_five_head_calls_per_batch"]:
            raise RuntimeError(f"[t2c] {side}: hook call counts {nb} / {len(loader)}")
        start = 0
        for i, qc in enumerate(rec.q_calls):
            z, st, idx, dist = qc["z"], qc["st"], qc["idx"], qc["dist"]
            B = z.shape[0]
            for m in range(5):
                p = rec.h_pre[m][i]
                gates[f"{side}_head_input_equals_ste_token"] &= bool(torch.equal(p["x"], st[:, m, :]))
                gates[f"{side}_head_kwargs_plain"] &= p["residual_none"] and p["gamma"] == 0.0 and p["text_none"]
            hooked = torch.stack([rec.h_out[m][i].to(torch.int64) for m in range(5)], dim=1)       # [B, 5, 3]
            raw, info, g = R.batch_rules(model.codon_heads, C, active, z, st, idx, dist, hooked, rows[start:start + B],
                                         e["dataset"], e["base"], side)
            for k in ("k1_equals_assigned_index", "k1_raw_equals_hooked_raw", "ste_k1_equals_recorded_st"):
                gates[f"{side}_{k}"] &= g[k]
            lin = max(lin, g["linearity_max_abs"])
            lin32 = max(lin32, g["linearity_float32_max_abs_observed"])
            for r, v in raw.items():
                raw_parts.setdefault(r, []).append(v)
            for k, v in info.items():
                info_parts.setdefault(k, []).append(v)
            start += B
        gates[f"{side}_rows_covered"] = start == len(rows)
    finally:
        rec.remove()
    raw = {r: np.concatenate(v) for r, v in raw_parts.items()}
    info = {k: np.concatenate(v) for k, v in info_parts.items()}
    return out, raw, info, lin, lin32


def main():
    ap = argparse.ArgumentParser()
    for k in ("--manifest", "--manifest_sha", "--entry", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    assert a.out.endswith(".npz") and not os.path.exists(a.out), "--out must be a new .npz"
    e = load_entry(a.manifest, a.manifest_sha, a.entry)
    sys.path.insert(0, WT)
    sys.path.insert(0, os.path.join(WT, "scripts"))
    sys.path.insert(0, SR)
    sys.path.insert(0, os.path.join(TD, "stageRA"))
    sys.path.insert(0, MAQ)
    sys.path.insert(0, HERE)
    import numpy as np
    import torch
    import model_siglip2 as MS
    import dataloaders as DL
    import train_siglip2 as TR
    import extraction_siglip2 as EX
    import sr_codes as SC
    import maq_extract as MX
    import maq_config_bind as CB
    import t2c_rules as R
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    from torch.utils.data import Subset
    from val_split import carve_val_indices, get_train_labels
    for mod in (MS, DL, TR, EX):
        assert mod.__file__.startswith(WT + "/"), mod.__file__
    parts = MX.check_parts(MS)                                                 # before any constructor
    wrapper = SC.verify_biog_wrapper(MS.SigLIP2SemanticOTModel.forward, MS.__file__)
    if torch.cuda.is_available():
        raise RuntimeError("[t2c] CUDA is visible; run with CUDA_VISIBLE_DEVICES= (CPU is part of the contract)")
    dev = "cpu"
    if sha(e["sr_codes"]) != e["sr_codes_sha256"]:
        raise RuntimeError("[t2c] SR codes bytes differ from the manifest")
    ref = dict(np.load(e["sr_codes"]))
    side_ref = json.load(open(e["sr_codes_json"]))
    ckpt = os.path.join(e["result_dir"], "model_state_dict.pth")
    ck_sha = sha(ckpt)
    if not (ck_sha == e["checkpoint_sha256"] == side_ref["checkpoint_sha256"]):
        raise RuntimeError(f"[t2c] checkpoint {ck_sha} != manifest / SR sidecar")
    if os.path.realpath(side_ref["result_dir"]) != os.path.realpath(e["result_dir"]):
        raise RuntimeError("[t2c] SR sidecar result_dir differs from the manifest")
    cfg_bind = CB.check(e["result_dir"], e["config_pt"], e["config_pt_sha256"])   # refuses before the parse below reads config.pt
    args = parse_args_txt(os.path.join(e["result_dir"], "args.txt"))
    assert args.hash_target_mode == "siglip_cos"
    args.device = dev
    args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args)
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    bad = [k for k in res.missing_keys if "backbone." not in k]
    assert not bad and not res.unexpected_keys, (bad[:5], res.unexpected_keys[:5])
    resolved = apply_inference_epoch(model, ckpt, args)
    model.to(dev).eval()
    rt = MX.runtime_asserts(model)
    dig0 = MX.state_digest(model)
    trainset, _, _ = DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
        test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False,
        return_index=True, return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
        siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    opt_idx, val_idx, strat = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio),
                                                seed=int(getattr(args, "val_split_seed", 42)))
    gates = {"q_rows_equal_sr": bool(np.array_equal(val_idx.astype(np.int64), ref["q_rows"])),
             "g_rows_equal_sr": bool(np.array_equal(opt_idx.astype(np.int64), ref["g_rows"])),
             "query_gallery_disjoint": not (set(val_idx.tolist()) & set(opt_idx.tolist()))}
    if not all(gates.values()):
        raise RuntimeError(f"[t2c] population differs from the SR codes: {gates}")
    for s in ("q", "g"):
        for k in ("head_input_equals_ste_token", "head_kwargs_plain", "k1_equals_assigned_index", "k1_raw_equals_hooked_raw",
                  "ste_k1_equals_recorded_st"):
            gates[f"{s}_{k}"] = True
    mk = lambda idx: torch.utils.data.DataLoader(Subset(trainset, idx.tolist()), batch_size=args.batch_size,  # noqa: E731
                                                 shuffle=False, num_workers=0, drop_last=False)
    active = model.quantizer.get_effective_active_mask().cpu()
    C = model.quantizer.get_effective_codebooks().detach().cpu()
    outs, raws, infos, lin, lin32 = {}, {}, {}, 0.0, 0.0
    for s, idx in (("q", val_idx), ("g", opt_idx)):
        outs[s], raws[s], infos[s], l, l32 = run_split(model, mk(idx), dev, EX, MX, R, e, s, idx.astype(np.int64), C, active, gates)
        lin, lin32 = max(lin, l), max(lin32, l32)
    dig1 = MX.state_digest(model)
    gates["linearity_within_tol"] = lin <= LIN_TOL
    for s, k in (("q", "q"), ("g", "g")):
        fin = outs[s]["base_indices"].astype(np.int8)
        gates[f"{s}_wrapper_final_equals_sr_dna"] = bool(np.array_equal(fin, ref[f"{k}_dna"].astype(np.int8)))
        gates[f"{s}_paths_equal_sr"] = bool(np.array_equal(np.asarray(outs[s]["image_paths"]), ref[f"{k}_paths"]))
        gates[f"{s}_labels_equal_sr"] = bool(np.array_equal(outs[s]["multi_hot_labels"].astype(np.int8), ref[f"{k}_labels"].astype(np.int8)))
    gates["state_unchanged"] = dig0 == dig1
    ok = all(v is True for k, v in gates.items())
    print(json.dumps({"gates": gates, "linearity_max_abs": lin, "linearity_float32_max_abs_observed": lin32, "n_query": int(len(val_idx)), "n_gallery": int(len(opt_idx))}))
    if not ok:
        print("[t2c] a gate failed; nothing written", file=sys.stderr)
        sys.exit(1)
    save = {"q_rows": val_idx.astype(np.int64), "g_rows": opt_idx.astype(np.int64), "q_paths": ref["q_paths"], "g_paths": ref["g_paths"],
            "q_labels": ref["q_labels"].astype(np.int8), "g_labels": ref["g_labels"].astype(np.int8),
            "q_wrapper_final": outs["q"]["base_indices"].astype(np.int8), "g_wrapper_final": outs["g"]["base_indices"].astype(np.int8)}
    for s in ("q", "g"):
        for r in R.RULES:
            save[f"{s}_raw_{r}"] = raws[s][r]
        for k, v in infos[s].items():
            save[f"{s}_{k}"] = v
    np.savez(a.out, **save)
    side = {"entry": a.entry, "base": e["base"], "dataset": e["dataset"], "result_dir": e["result_dir"], "checkpoint_sha256": ck_sha,
            "epoch": getattr(resolved, "epoch", None), "split": strat, "n_query": int(len(val_idx)), "n_gallery": int(len(opt_idx)),
            "sr_codes": e["sr_codes"], "sr_codes_sha256": e["sr_codes_sha256"], "manifest_sha256": a.manifest_sha,
            "gates": gates, "linearity_max_abs": lin, "linearity_float32_max_abs_observed": lin32, "runtime": rt, "config_pt": cfg_bind, "state_digest": [dig0, dig1],
            "wrapper": wrapper, "device": dev, "num_parts": parts, "npz_sha256": sha(a.out), "rules": list(R.RULES),
            "t2c_extract_sha256": sha(os.path.abspath(__file__)), "t2c_rules_sha256": sha(R.__file__),
            "imported_sources": SC.imported_sources(),
            "env": {k: os.environ.get(k) for k in ("GDNA_NUM_SEMANTIC_PARTS", "CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE",
                                                   "TRANSFORMERS_OFFLINE", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "POSTBIO_DUMP")}}
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(side, f, indent=1)
    print("[t2c] written", a.out)


if __name__ == "__main__":
    main()
