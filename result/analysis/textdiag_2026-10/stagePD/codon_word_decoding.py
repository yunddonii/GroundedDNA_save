"""Stage PD addendum N, plan step 2: codon -> caption-word decoding of the DEPLOYED codes (no text at test time).

For one checkpoint: deployment forward (no captions) over the training rows of the run's cache (opt_train_rows.npy) and the
held-out rows (train_all_rows - opt_train_rows, the A3 validation rows). Per S2 axis j, a distinctive vocabulary is built on the
TRAINING rows' axis-j captions (slot_role_probe.distinctive_vocab rule: words >= 3 letters, not stop words, document frequency
>= 20 and >= 2x that in every other axis, top 100). For every local slot m and axis j, a smoothed frequency dictionary
P(word | slot-m code) is fitted on the training rows and read on the held-out rows (scripts/heldout_codon_decoding.decode_slot,
alpha 1, min support 10): per-image AP of the word ranking against the image's actual axis-j words, averaged over images
(concept mAP). Output: the 4 x 4 matrix D[slot, axis] at the codon level (64 codons) and the codeword level (K codewords),
the same matrix with the held-out codes shuffled across images (floor), and per axis the own-slot advantage
D[j, j] - mean_{m != j} D[m, j]. Usage: codon_word_decoding.py --result_dir RUN_OR_EPOCH_DIR --caption_file CAPTIONS --out OUT.json
"""
import argparse, hashlib, json, os, re, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np, torch                                   # noqa: E402
import model_siglip2 as MS                                  # noqa: E402  worktree modules FIRST
import dataloaders as DL                                    # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch   # noqa: E402
import heldout_codon_decoding as HD                         # noqa: E402  (before slot_role_probe, which prepends the main tree)
from slot_role_probe import parse_args_txt                  # noqa: E402

for _m in (MS, DL, HD):
    assert _m.__file__.startswith(WT + "/"), _m.__file__

AXES = ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]
WORD = re.compile(r"[A-Za-z]+")


def distinctive_vocab(caps, top_k=100, min_df=20, ratio=2.0):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    from collections import Counter
    df = {ax: Counter() for ax in AXES}
    for c in caps:
        for ax in AXES:
            df[ax].update({w.lower() for w in WORD.findall(c.get(ax, "") or "") if len(w) >= 3 and w.lower() not in ENGLISH_STOP_WORDS})
    vocab = {}
    for ax in AXES:
        others = [df[o] for o in AXES if o != ax]
        keep = [(w, n) for w, n in df[ax].items() if n >= min_df and n >= ratio * max(o.get(w, 0) for o in others)]
        vocab[ax] = [w for w, _ in sorted(keep, key=lambda t: -t[1])[:top_k]]
    return vocab


def multi_hot(caps, ax, vocab):
    pos = {w: j for j, w in enumerate(vocab)}
    Y = np.zeros((len(caps), len(vocab)), dtype=np.int64)
    for r, c in enumerate(caps):
        for w in WORD.findall(c.get(ax, "") or ""):
            j = pos.get(w.lower())
            if j is not None:
                Y[r, j] = 1
    return Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result_dir", required=True); ap.add_argument("--caption_file", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--slot2_field", default="C_secondary_object", help="addendum P: C_condition (NUS) / C_other_things (COCO)")
    ap.add_argument("--slot3_field", default="C_activity_or_relation", help="stageV6 (2026-10-22): C_action for the axes_v6 captions")
    ap.add_argument("--alpha", type=float, default=HD.DEFAULT_ALPHA); ap.add_argument("--min_support", type=int, default=HD.DEFAULT_MIN_SUPPORT)
    ap.add_argument("--shuffle_seed", type=int, default=1234)
    a = ap.parse_args()
    AXES[1] = a.slot2_field          # in place (module list); default keeps the S2 secondary-object axis
    AXES[2] = a.slot3_field          # in place; default keeps the S2 activity axis
    os.environ.setdefault("GDNA_NUM_SEMANTIC_PARTS", "5")
    args = parse_args_txt(os.path.join(a.result_dir, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = dev; args.lambda_mec = 0.0
    ckpt = os.path.join(a.result_dir, "model_state_dict.pth")
    model = MS.SigLIP2SemanticOTModel(args)
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    assert all("backbone." in k for k in res.missing_keys), [k for k in res.missing_keys if "backbone." not in k][:5]
    apply_inference_epoch(model, ckpt, args)
    model.to(dev).eval()
    cache = args.siglip2_feature_cache_dir
    opt = set(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy")))
    allr = set(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy")))
    tr, _, _ = DL.load_dataset(getattr(args, "dataset_dir", "dataset"), args.dataset, setting=getattr(args, "setting", "setting1"),
                               train_transform=None, test_transform=None, load_train=True, load_database=False, load_test=False,
                               return_index=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    rows = np.asarray(tr._feat_cache_rows)
    image_ids = json.load(open(os.path.join(cache, "image_ids.json")))
    captions = {}
    for line in open(a.caption_file):
        r = json.loads(line); captions[str(r["image_id"])] = r.get("descriptions") or r.get("codebook_texts") or {}
    split = {}
    for name, rowset in (("train", opt), ("heldout", allr - opt)):
        idx = [i for i in range(len(tr)) if int(rows[i]) in rowset and str(image_ids[int(rows[i])]) in captions]
        split[name] = idx
    codes = {}
    with torch.no_grad():
        for name, idx in split.items():
            cw, cd = [], []
            for s0 in range(0, len(idx), 64):
                b = [tr[i] for i in idx[s0:s0 + 64]]
                vt = torch.stack([x["cached_visual_tokens_raw"] for x in b]).to(dev); vg = torch.stack([x["cached_visual_global"] for x in b]).to(dev)
                o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                          cached_visual_tokens_raw=vt, cached_visual_global=vg, cached_text_part_raw=None, cached_has_text=None)
                bi = o["base_indices_per_codebook"][:, 1:].cpu().long()
                cw.append(o["codebook_indices"][:, 1:].cpu().long()); cd.append(bi[:, :, 0] * 16 + bi[:, :, 1] * 4 + bi[:, :, 2])
            codes[name] = {"codeword": torch.cat(cw).numpy(), "codon": torch.cat(cd).numpy()}
    caps = {name: [captions[str(image_ids[int(rows[i])])] for i in idx] for name, idx in split.items()}
    vocab = distinctive_vocab(caps["train"])
    K = int(getattr(args, "codebook_size", 64))
    rng = np.random.default_rng(a.shuffle_seed)
    perm = rng.permutation(len(split["heldout"]))
    out = {"result_dir": a.result_dir, "dataset": args.dataset, "text_supervision_disabled": bool(getattr(args, "disable_text_supervision", False)),
           "text_slot_permutation": str(getattr(args, "text_slot_permutation", "") or ""), "n_train": len(split["train"]), "n_heldout": len(split["heldout"]),
           "caption_file": a.caption_file, "caption_sha256": hashlib.sha256(open(a.caption_file, "rb").read()).hexdigest(),
           "vocab_sizes": {ax: len(v) for ax, v in vocab.items()}, "vocab_head": {ax: v[:15] for ax, v in vocab.items()},
           "alpha": a.alpha, "min_support": a.min_support, "axes": AXES}
    for level, n_units in (("codon", 64), ("codeword", K)):
        D = np.full((4, 4), np.nan); Dsh = np.full((4, 4), np.nan); cov = np.full((4, 4), np.nan)
        for j, ax in enumerate(AXES):
            if not vocab[ax]:
                continue
            ytr = multi_hot(caps["train"], ax, vocab[ax]); yte = multi_hot(caps["heldout"], ax, vocab[ax])
            for m in range(4):
                utr = codes["train"][level][:, m]; ute = codes["heldout"][level][:, m]
                r = HD.decode_slot(utr, ytr, ute, yte, n_units, a.alpha, a.min_support)
                rs = HD.decode_slot(utr, ytr, ute[perm], yte, n_units, a.alpha, a.min_support)
                D[m, j] = r["concept_mAP"]; Dsh[m, j] = rs["concept_mAP"]; cov[m, j] = r["coverage"]
        adv = [float(D[j, j] - np.nanmean([D[m, j] for m in range(4) if m != j])) for j in range(4)]
        out[level] = {"D_slot_by_axis": D.round(5).tolist(), "D_shuffled": Dsh.round(5).tolist(), "coverage": cov.round(4).tolist(),
                      "own_slot": [float(D[j, j]) for j in range(4)], "own_slot_advantage": adv,
                      "best_slot_per_axis": [int(np.nanargmax(D[:, j])) for j in range(4)]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("dataset", "n_train", "n_heldout", "vocab_sizes")}))
    for level in ("codon", "codeword"):
        print(level, "own-slot", np.round(out[level]["own_slot"], 4).tolist(), "advantage", np.round(out[level]["own_slot_advantage"], 4).tolist(),
              "shuffled diag", np.round(np.diag(np.array(out[level]["D_shuffled"])), 4).tolist())


if __name__ == "__main__":
    main()
