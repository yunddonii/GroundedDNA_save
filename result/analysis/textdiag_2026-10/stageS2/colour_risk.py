"""Colour-risk test of the S2 arms (rules: stageS2/PREREGISTRATION.md, amendment 3). CPU, deployed forward, no captions.

Rows: the run cache's held-out validation rows (train_all - opt_train) and, on Flickr25K, the evaluation-DB rows (rows
outside train_all), as in the A3 scoring. Pairs from the v3 primary-object phrases (the reference for every arm):
  colour-only pairs: share a colour/material modifier in front of the head noun, different head nouns;
  noun-only pairs:   same head noun, no shared modifier.
Per local slot and level (codeword, codon): lift = P(same code | pair type) / P(same code | all pairs).
Usage: colour_risk.py --captions V3_JSONL --out OUT.json RUN_DIR [RUN_DIR ...]
"""
import argparse, json, os, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(TD, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, TD); sys.path.insert(0, HERE)
os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
import model_siglip2 as MS                 # noqa: E402  (worktree modules before slot_role_probe)
import dna_utils.runtime_state as RS       # noqa: E402
for _m in (MS, RS):
    assert os.path.abspath(_m.__file__).startswith(ROOT + os.sep), (_m.__name__, _m.__file__)
from slot_role_probe import parse_args_txt  # noqa: E402
from validate_pilot import head_noun, front_modifiers  # noqa: E402


def lifts(codes, masks):
    """codes [n] ints; masks dict name -> [n,n] bool upper-triangular pair masks. Returns lift per mask vs all pairs."""
    same = codes[:, None] == codes[None, :]
    iu = np.triu(np.ones_like(same, dtype=bool), 1)
    base = same[iu].mean()
    return {k: (round(float(same[m & iu].mean() / max(base, 1e-9)), 4) if (m & iu).sum() else None) for k, m in masks.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--captions", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("runs", nargs="+"); a = ap.parse_args()
    cap = {}
    for l in open(a.captions):
        r = json.loads(l); cap[r["image_id"]] = (r.get("codebook_texts") or {}).get("C_primary_object", "")
    res = {"captions": a.captions, "runs": {}}
    for rd in a.runs:
        args = parse_args_txt(os.path.join(rd, "args.txt")); args.lambda_mec = 0.0; args.device = "cpu"
        ckpt = os.path.join(rd, "model_state_dict.pth")
        model = MS.SigLIP2SemanticOTModel(args).eval()
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
        RS.apply_inference_epoch(model, ckpt, args)
        c = args.siglip2_feature_cache_dir
        ids = json.load(open(os.path.join(c, "image_ids.json")))
        opt = set(np.load(os.path.join(c, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(c, "train_all_rows.npy")).tolist())
        rows = [r for r in range(len(ids)) if (r in allr and r not in opt) or (r not in allr)]
        rows = [r for r in rows if ids[r] in cap]
        vt = np.load(os.path.join(c, "visual_tokens.f16.npy"), mmap_mode="r"); vg = np.load(os.path.join(c, "visual_global.f16.npy"), mmap_mode="r")
        cw, cd = [], []
        with torch.no_grad():
            for s0 in range(0, len(rows), 50):
                rr = rows[s0:s0 + 50]
                o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                          cached_visual_tokens_raw=torch.from_numpy(np.asarray(vt[rr], np.float32)),
                          cached_visual_global=torch.from_numpy(np.asarray(vg[rr], np.float32)), cached_text_part_raw=None, cached_has_text=None)
                cw.append(o["codebook_indices"][:, 1:].numpy()); b = o["base_indices_per_codebook"][:, 1:].numpy()
                cd.append(b[:, :, 0] * 16 + b[:, :, 1] * 4 + b[:, :, 2])
        cw = np.concatenate(cw); cd = np.concatenate(cd); n = len(rows)
        heads = [head_noun(cap[ids[r]]) for r in rows]; mods = [front_modifiers(cap[ids[r]]) for r in rows]
        H = np.array([[bool(heads[i]) and heads[i] == heads[j] for j in range(n)] for i in range(n)])
        hasboth = np.array([[bool(heads[i]) and bool(heads[j]) for j in range(n)] for i in range(n)])
        Mx = np.array([[bool(mods[i] & mods[j]) for j in range(n)] for i in range(n)])
        masks = {"colour_only": Mx & ~H & hasboth, "noun_only": H & ~Mx}
        iu = np.triu(np.ones((n, n), bool), 1)
        out = {"rows": n, "pairs": {k: int((m & iu).sum()) for k, m in masks.items()}, "modifier_rate_primary": round(float(np.mean([bool(m) for m in mods])), 4)}
        for lvl, X in (("codeword", cw), ("codon", cd)):
            out[lvl] = {f"slot{k + 1}": lifts(X[:, k], masks) for k in range(X.shape[1])}
        name = os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]
        res["runs"][name] = out
        print(name, json.dumps({"rows": n, "pairs": out["pairs"], "slot1_codeword": out["codeword"]["slot1"], "slot1_codon": out["codon"]["slot1"]}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
