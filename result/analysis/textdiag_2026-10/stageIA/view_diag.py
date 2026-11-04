"""Same-source view mismatch diagnostic (2026-11-03; directive_independent_attention_20261103.txt section 6). No training; deployment forward
(eval, caption-free). Run through ia_entry.py (--ia 0 for a CURRENT parent, --ia 1 for an IA run) so both use the same harness:
  ia_entry.py --ia 0|1 -- stageIA/view_diag.py --result_dir EPOCH_DIR --ids_json RCP.json --out OUT.json
Rows (rule fixed before any reading): opt_train half A of the RC-P split (ids hash-checked), the first 256 in stored order.
Views: clean, clean again (the same cached input re-run), aug0, aug1 (fixed cached augmentations built with different crop / flip / colour
jitter / grayscale). Per slot (0 = global, 1-4 = local) and view pair: pooled pre-VQ token cosine and norm ratio, codeword agreement, RAW codon
agreement, BIOG codon agreement; full 5-codeword tuple / RAW 15 nt / BIOG 15 nt / local-12 agreement; RAW -> BIOG agreements created and removed;
same-codeword-different-RAW-codon cases; VQ top1-top2 distance margin and codeword disagreement by margin tercile. Patch-index overlap between
different crops is not computed. The joint local-12 equality is a joint event over 4 codons, not a per-codon rate."""
import argparse, json, os, sys

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TD, "stageGD"))
import numpy as np, torch                                   # noqa: E402
import torch.nn.functional as F                             # noqa: E402
import global_dna as GD                                     # noqa: E402

VIEWS = {"clean": ("cached_visual_tokens_raw", "cached_visual_global"), "aug0": ("cached_visual_tokens_aug0", "cached_visual_global_aug0"),
         "aug1": ("cached_visual_tokens_aug1", "cached_visual_global_aug1")}


def run(model, smp, kt, kg):
    o = GD.fwd(model, torch.stack([x[kt] for x in smp]), torch.stack([x[kg] for x in smp]))
    raw = o["base_indices"].numpy().astype(np.int64); d = o["codebook_distances"].float()
    ds = d.sort(-1).values
    return {"tok": o["quantizer_input"].float(), "cw": o["codebook_indices"].numpy(), "raw": raw,
            "biog": GD.batch_global_first(raw.astype(np.int8)).astype(np.int64), "margin": (ds[..., 1] - ds[..., 0]).numpy()}


def pair(a, b):
    r = {"per_slot": []}
    for m in range(5):
        s = slice(3 * m, 3 * m + 3)
        cw = a["cw"][:, m] == b["cw"][:, m]; rw = (a["raw"][:, s] == b["raw"][:, s]).all(1); bg = (a["biog"][:, s] == b["biog"][:, s]).all(1)
        na, nb = a["tok"][:, m].norm(dim=-1), b["tok"][:, m].norm(dim=-1)
        r["per_slot"].append({"slot": m, "token_cos": float(F.cosine_similarity(a["tok"][:, m], b["tok"][:, m], dim=-1).mean()),
                              "token_norm_ratio_min_over_max": float((torch.minimum(na, nb) / torch.maximum(na, nb).clamp_min(1e-12)).mean()),
                              "codeword_agree": float(cw.mean()), "raw_codon_agree": float(rw.mean()), "biog_codon_agree": float(bg.mean()),
                              "raw_to_biog_created_disagreements": int((rw & ~bg).sum()), "raw_to_biog_removed_disagreements": int((~rw & bg).sum()),
                              "same_codeword_different_raw_codon": int((cw & ~rw).sum())})
    eq = lambda x, y: float((x == y).all(1).mean())
    r["tuple5_codeword_agree"] = eq(a["cw"], b["cw"]); r["local4_codeword_agree"] = eq(a["cw"][:, 1:], b["cw"][:, 1:])
    r["raw15_agree"] = eq(a["raw"], b["raw"]); r["biog15_agree"] = eq(a["biog"], b["biog"])
    r["raw_local12_agree"] = eq(a["raw"][:, 3:], b["raw"][:, 3:]); r["biog_local12_agree"] = eq(a["biog"][:, 3:], b["biog"][:, 3:])
    mn = np.minimum(a["margin"], b["margin"])                                            # [B, 5]
    r["codeword_disagree_by_min_margin_tercile"] = []
    for m in range(5):
        q = np.quantile(mn[:, m], [1 / 3, 2 / 3]); t = np.digitize(mn[:, m], q); dis = a["cw"][:, m] != b["cw"][:, m]
        r["codeword_disagree_by_min_margin_tercile"].append([float(dis[t == k].mean()) if (t == k).any() else None for k in range(3)])
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--ids_json", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    torch.set_grad_enabled(False)
    args, model, *_ = GD.build(a.result_dir, "cpu")
    trainset, opt, A_, B_, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    rows = rowsA[:256]; smp = [trainset[int(i)] for i in rows]
    V = {v: run(model, smp, *k) for v, k in VIEWS.items()}; V["clean_again"] = run(model, smp, *VIEWS["clean"])
    rep = {"result_dir": a.result_dir, "ids": ids, "rows_rule": "opt_train half A (RC-P), first 256 in stored order", "n_rows": len(rows),
           "repeat_same_input": {"token_max_abs_diff": float((V["clean"]["tok"] - V["clean_again"]["tok"]).abs().max()),
                                 "codeword_equal": bool((V["clean"]["cw"] == V["clean_again"]["cw"]).all()),
                                 "raw_equal": bool((V["clean"]["raw"] == V["clean_again"]["raw"]).all()),
                                 "biog_equal": bool((V["clean"]["biog"] == V["clean_again"]["biog"]).all())},
           "vq_margin_mean_per_slot": {v: [float(x) for x in V[v]["margin"].mean(0)] for v in VIEWS},
           "pairs": {f"{x}_vs_{y}": pair(V[x], V[y]) for x, y in (("aug0", "aug1"), ("clean", "aug0"), ("clean", "aug1"))}}
    json.dump(rep, open(a.out, "w"), indent=1)
    p = rep["pairs"]["aug0_vs_aug1"]
    print("[view_diag]", json.dumps({"repeat": rep["repeat_same_input"], "aug0_vs_aug1": {k: p[k] for k in p if k not in ("per_slot", "codeword_disagree_by_min_margin_tercile")},
                                     "per_slot_codeword_raw_biog": [(s["codeword_agree"], s["raw_codon_agree"], s["biog_codon_agree"]) for s in p["per_slot"]]}), flush=True)


if __name__ == "__main__":
    main()
