"""Addendum COMP (2026-10-31): held-out composition test (primary x scene) on the global-first DNA with the unchanged codon-only dictionary rule.
Usage: comp_eval.py --result_dir E --caption_file C --slot2_field F --out OUT.json"""
import argparse, json, os, sys

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(TD, "stagePD")); sys.path.insert(0, HERE)
import numpy as np, torch                                    # noqa: E402
import codon_word_decoding as CWD                            # noqa: E402
from slot_aware_projection import batch_global_first          # noqa: E402
K_TOP = 5


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--caption_file", required=True)
    ap.add_argument("--slot2_field", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    CWD.AXES[1] = a.slot2_field; CWD.AXES[2] = "C_action"; MS, DL, HD = CWD.MS, CWD.DL, CWD.HD
    from dna_utils.runtime_state import apply_inference_epoch
    from slot_role_probe import parse_args_txt
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    ck = os.path.join(a.result_dir, "model_state_dict.pth"); model = MS.SigLIP2SemanticOTModel(args)
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(model, ck, args); model.eval()
    cache = args.siglip2_feature_cache_dir
    opt = set(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy"))); allr = set(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy")))
    tr, _, _ = DL.load_dataset(getattr(args, "dataset_dir", "dataset"), args.dataset, setting=getattr(args, "setting", "setting1"), train_transform=None,
                               test_transform=None, load_train=True, load_database=False, load_test=False, return_index=True,
                               qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    rows = np.asarray(tr._feat_cache_rows)
    scope = {}
    try:   # the trainer's own split, to state the training scope correctly
        sys.path.insert(0, "/home/yschoi/gdna_textdiag")
        from val_split import carve_val_indices, get_train_labels
        oi, _, _ = carve_val_indices(get_train_labels(tr), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
        trainer_rows = set(int(rows[i]) for i in np.asarray(oi).tolist())
        scope = {"trainer_opt_rows": len(trainer_rows), "decoder_fit_rows": len(opt), "identical": trainer_rows == opt}
    except Exception as e:      # noqa: BLE001
        scope = {"error": repr(e)}
    image_ids = json.load(open(os.path.join(cache, "image_ids.json"))); captions = {}
    for line in open(a.caption_file):
        r = json.loads(line); captions[str(r["image_id"])] = r.get("descriptions") or r.get("codebook_texts") or {}
    F = {}
    for name, rowset in (("train", opt), ("heldout", allr - opt)):
        idx = [i for i in range(len(tr)) if int(rows[i]) in rowset and str(image_ids[int(rows[i])]) in captions]
        cd = []
        with torch.no_grad():
            for s0 in range(0, len(idx), 64):
                b = [tr[i] for i in idx[s0:s0 + 64]]
                o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                          cached_visual_tokens_raw=torch.stack([x["cached_visual_tokens_raw"] for x in b]),
                          cached_visual_global=torch.stack([x["cached_visual_global"] for x in b]), cached_text_part_raw=None, cached_has_text=None)
                bi = batch_global_first(o["base_indices"].cpu().numpy().astype(np.int8)).reshape(-1, 5, 3).astype(np.int64)
                cd.append(bi[:, :, 0] * 16 + bi[:, :, 1] * 4 + bi[:, :, 2])
        F[name] = {"codon": np.concatenate(cd), "caps": [captions[str(image_ids[int(rows[i])])] for i in idx]}
    vocab = CWD.distinctive_vocab(F["train"]["caps"]); AXp, AXs = "C_primary_object", "C_scene_type"
    Yp = {k: CWD.multi_hot(F[k]["caps"], AXp, vocab[AXp]) for k in F}; Ys = {k: CWD.multi_hot(F[k]["caps"], AXs, vocab[AXs]) for k in F}
    co = Yp["train"].T @ Ys["train"]                                                        # [Vp, Vs] train co-occurrence
    def scores(slot, Y):
        p, sup = HD.build_dictionary(F["train"]["codon"][:, slot], Y["train"], 64, HD.DEFAULT_ALPHA)
        prior = (Y["train"].sum(0) + HD.DEFAULT_ALPHA) / (len(Y["train"]) + 2.0 * HD.DEFAULT_ALPHA)
        u = F["heldout"]["codon"][:, slot]; cov = sup[u] >= HD.DEFAULT_MIN_SUPPORT
        return np.where(cov[:, None], p[u], prior[None, :])
    Sp, Ss = scores(1, Yp), scores(4, Ys)                                                    # local slot 1 = primary, local slot 4 = scene
    topp = np.argsort(-Sp, axis=1, kind="stable")[:, :K_TOP]; tops = np.argsort(-Ss, axis=1, kind="stable")[:, :K_TOP]
    recs = []
    for i in range(len(F["heldout"]["caps"])):
        P = np.flatnonzero(Yp["heldout"][i]); S = np.flatnonzero(Ys["heldout"][i])
        if len(P) == 0 or len(S) == 0:
            cls = "none"
        else:
            c = co[np.ix_(P, S)]; cls = "U" if (c == 0).all() else ("S" if (c >= 5).all() else "mixed")
        recs.append({"cls": cls, "P": P.tolist(), "S": S.tolist(), "hit_p": [int(e in topp[i]) for e in P], "hit_s": [int(e in tops[i]) for e in S],
                     "r_p": int(any(e in topp[i] for e in P)), "r_s": int(any(e in tops[i] for e in S))})
    ap_p = HD.label_ranking_ap(Sp, Yp["heldout"]); ap_s = HD.label_ranking_ap(Ss, Ys["heldout"])
    for r, x, y in zip(recs, ap_p, ap_s):
        r["ap_p"] = None if np.isnan(x) else float(x); r["ap_s"] = None if np.isnan(y) else float(y)
    df_p = Yp["train"].sum(0).tolist(); df_s = Ys["train"].sum(0).tolist()
    json.dump({"result_dir": a.result_dir, "scope": scope, "vocab_p": vocab[AXp], "vocab_s": vocab[AXs], "df_p": df_p, "df_s": df_s,
               "n_unseen_pairs_vocab": int((co == 0).sum()), "records": recs}, open(a.out, "w"))
    cnt = {c: sum(r["cls"] == c for r in recs) for c in ("U", "S", "mixed", "none")}
    print("[comp]", a.out, "scope", scope, "classes", cnt, flush=True)


if __name__ == "__main__":
    main()
