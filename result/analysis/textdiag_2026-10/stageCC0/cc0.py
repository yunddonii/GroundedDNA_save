"""Stage CC0 (training-free, CPU, validation only): constrained decoding of the saved BU0 codeword IDs.
One checkpoint per call. Arms: RAW (saved codes), GF (frozen deployment projection of RAW), F1 (restricted argmax inside the frozen
per-slot sets F1_SETS.json), F2 (MAP-constrained DP over the 15 nt). Codeword IDs are the saved SI n=20 deployment IDs
(stageSI/out/codes_<ds>_s<seed>_<P|L>/codes_n20.npz, val query vs opt-train DB rows of the setting1 TRAIN split). No test access.
Gates (stop before any arm if one fails): model sha = SI summary; flags = top1 / G0 / shared head / quantized input / no residual /
no text anchor / no quant centering / no sphere / Gumbel off; rebuilt table (head.forward on each codeword) reproduces every saved raw
codon (k/N must be N/N per split); RAW mAP@R and unique from the same evaluator, population, R and tie rule equal the SI summary values
(|d| <= 1e-9); GF was_valid equals the CC0 validity check on RAW (N/N)."""
import argparse, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); WT = "/home/yschoi/gdna_textdiag"
for _p in (HERE, os.path.join(TD, "stageRA"), os.path.join(WT, "scripts"), WT):
    if _p not in sys.path: sys.path.insert(0, _p)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--si_dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import numpy as np, torch
    import cc0_core as C
    import model_siglip2 as MS, dataloaders as DL, train_siglip2 as TR
    from evaluation_siglip2 import evaluate_retrieval, evaluate_code_collapse, resolve_map_at_r
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    from val_split import carve_val_indices, get_train_labels
    from slot_aware_projection import gf_batch_project_to_valid
    for _m in (MS, DL, TR):
        assert _m.__file__.startswith(WT + "/"), _m.__file__
    assert not os.path.exists(a.out), a.out
    rep = {"si_dir": os.path.abspath(a.si_dir), "tool_sha256": sha(__file__), "core_sha256": sha(os.path.join(HERE, "cc0_core.py")),
           "sets_sha256": sha(os.path.join(HERE, "F1_SETS.json")), "gates": {}, "arms": {}}
    S = json.load(open(os.path.join(a.si_dir, "summary.json"))); si20 = S["by_iters"]["20"]
    ck = S["ckpt_dir"]; mp = os.path.join(ck, "model_state_dict.pth")
    rep["ckpt_dir"] = ck; rep["model_sha256"] = sha(mp)
    g = rep["gates"]; g["model_sha_equals_si"] = rep["model_sha256"] == S["model_sha256"]
    args = parse_args_txt(os.path.join(ck, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    want = {"codon_input_mix": "top1", "disable_global_gate": True, "codon_head_structure": "shared", "codon_input_source": "quantized",
            "codon_residual_gamma": 0.0, "codon_text_anchor": False, "quant_center_local": False, "use_gumbel_softmax": False,
            "codon_full_linear": False, "codon_chunk_layernorm": False, "codon_chunk_interleave": False, "codon_head_hidden_dim": 0,
            "codon_position_specific_head": False, "codon_position_residual_adapter": False, "num_codons_per_codebook": 3}
    got = {k: getattr(args, k, None) for k in want}
    g["flags"] = {k: [got[k], want[k], got[k] == want[k]] for k in want}
    model = MS.SigLIP2SemanticOTModel(args)
    res = model.load_state_dict(torch.load(mp, map_location="cpu", weights_only=False), strict=False)
    bad = [k for k in res.missing_keys if "backbone." not in k]
    assert not bad and not res.unexpected_keys, (bad[:5], res.unexpected_keys[:5])
    apply_inference_epoch(model, mp, args); model.eval()
    g["sphere_local_off"] = not bool(getattr(model.quantizer, "sphere_local", False))
    g["n_heads_5"] = len(model.codon_heads) == 5
    with torch.no_grad():
        cbk = model.quantizer.codebooks.detach().float()                     # [5, 64, D]
        tabs = []
        for m, head in enumerate(model.codon_heads):
            h = head(cbk[m], residual=None, gamma=0.0, text_chunks=None)
            tabs.append((h["logits"].numpy(), h["base_indices"].numpy()))
    lp = [C.logp_codon(t[0]) for t in tabs]
    raw_tab = [t[1][:, 0] * 16 + t[1][:, 1] * 4 + t[1][:, 2] for t in tabs]   # [64] codon id per codeword
    z = np.load(os.path.join(a.si_dir, "codes_n20.npz"))
    split = {}
    for sp in ("val", "db"):
        cb = z[f"{sp}_cb"]; base = z[f"{sp}_base"]; cod = C.bases_to_codons(base)
        rec = np.stack([raw_tab[m][cb[:, m]] for m in range(5)], 1)
        g[f"table_reproduces_saved_{sp}"] = [int((rec == cod).all(1).sum()), int(len(cb))]
        split[sp] = (cb, base, cod)
    flags_ok = all(v[2] for v in g["flags"].values())
    ok = g["model_sha_equals_si"] and flags_ok and g["sphere_local_off"] and g["n_heads_5"] and all(
        g[f"table_reproduces_saved_{sp}"][0] == g[f"table_reproduces_saved_{sp}"][1] for sp in ("val", "db"))
    if ok:
        trainset, _, _ = DL.load_dataset(
            args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
            test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False, return_index=True,
            return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
            siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
        Y = get_train_labels(trainset)
        opt_idx, val_idx, _ = carve_val_indices(Y, ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
        g["population"] = {"n_val": int(len(val_idx)), "n_db": int(len(opt_idx)), "si_n_val": S["n_val"], "si_n_db": S["n_db"]}
        ok = len(val_idx) == len(split["val"][0]) == S["n_val"] and len(opt_idx) == len(split["db"][0]) == S["n_db"]
        Yq, Yd = np.asarray(Y)[val_idx], np.asarray(Y)[opt_idx]
        key = "multi_hot_labels" if Yq.ndim == 2 else "labels"
        R = resolve_map_at_r(args.dataset); dm = str(getattr(args, "dna_distance_mode", "base"))
        def score(qb, db, dcb):
            r = evaluate_retrieval({"base_indices": qb, key: Yq}, {"base_indices": db, key: Yd}, distance_mode=dm,
                                   precision_at_k_list=(1, 5, 10, 50, 100), remove_self_match=False, map_at_r=R)
            c = evaluate_code_collapse({"base_indices": db, "codebook_indices": dcb}, codebook_size=int(getattr(args, "codebook_size", 32)))
            return float(r["mAP_at_R"]), float(r["mAP"]), float(c["unique_code_ratio"]), float(np.mean(c["dead_code_ratio"]))
    if ok:
        (vcb, vb, vcod), (dcb, db_, dcod) = split["val"], split["db"]
        raw = score(vb, db_, dcb)
        g["raw_reproduces_si"] = {"mAP_at_R": [raw[0], si20["eval_mAP_at_R"]], "unique": [raw[2], si20["eval_unique_code_ratio"]],
                                  "dead": [raw[3], si20["eval_dead_code_ratio_mean"]]}
        ok = abs(raw[0] - si20["eval_mAP_at_R"]) <= 1e-9 and abs(raw[2] - si20["eval_unique_code_ratio"]) <= 1e-9
        allb = np.concatenate([vb, db_]); gfr = gf_batch_project_to_valid(allb.copy(), gc_min_frac=0.40, gc_max_frac=0.60, max_run=3)
        g["validity_equals_gf_was_valid"] = [int((np.asarray(gfr["was_valid"], bool) == C.valid(allb)).sum()), int(len(allb))]
        ok = ok and gfr["n_failed"] == 0 and g["validity_equals_gf_was_valid"][0] == len(allb)
    rep["gates_pass"] = bool(ok)
    if ok:
        nv = len(vb); gfb = np.asarray(gfr["projected_codes"]).astype(np.int64)
        sets = json.load(open(os.path.join(HERE, "F1_SETS.json")))["sets"]
        f1_tab = [C.f1_table(lp[m], sets[m]) for m in range(5)]
        allcb = np.concatenate([vcb, dcb])
        f1 = C.codons_to_bases(np.stack([f1_tab[m][allcb[:, m]] for m in range(5)], 1))
        ucb, inv = np.unique(allcb, axis=0, return_inverse=True); inv = inv.reshape(-1)
        f2u = C.f2_decode([lp[m][ucb[:, m]] for m in range(5)]); f2 = C.codons_to_bases(f2u[inv])
        arms = {"RAW": allb, "GF": gfb, "F1": f1, "F2": f2}
        rawcod = C.bases_to_codons(allb)
        for name, B in arms.items():
            q, d = B[:nv], B[nv:]; s_ = score(q, d, dcb); cod = C.bases_to_codons(B)
            gf2 = gf_batch_project_to_valid(B.copy(), gc_min_frac=0.40, gc_max_frac=0.60, max_run=3)
            rep["arms"][name] = {
                "mAP_at_R": s_[0], "mAP": s_[1], "unique_db": s_[2], "dead_codeword_identity": s_[3],
                "valid": [int(C.valid(B).sum()), int(len(B))],
                "slot_codon_changed_vs_raw": [int((cod[:, m] != rawcod[:, m]).sum()) for m in range(5)],
                "nt_changed_vs_raw_mean": float((B != allb).sum(1).mean()), "n_images": int(len(B)),
                "gf_edits_on_this_arm": int((np.asarray(gf2["projected_codes"]) != B).any(1).sum()),
                "merges_db": C.merges(dcb, cod[nv:]), "collisions_db": C.collisions(d, Yd)}
    json.dump(rep, open(a.out, "w"), indent=1, allow_nan=False)
    print("gates_pass", rep["gates_pass"], {k: (v["mAP_at_R"], v["unique_db"], v["valid"]) for k, v in rep["arms"].items()})
    sys.exit(0 if rep["gates_pass"] else 2)


if __name__ == "__main__":
    main()
