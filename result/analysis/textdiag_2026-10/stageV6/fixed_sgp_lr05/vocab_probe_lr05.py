"""Label-only vocabulary probe (2026-11-05; PREREGISTRATION amendment r2). Imports the PINNED scorer's distinctive_vocab and rebuilds its training caption list the same way (same loader, same row split, same axis fields).
No model forward, no codes. Run with PYTHONHASHSEED set on this command only. Writes each axis's ordered-vocabulary and membership digests.
  vocab_probe_lr05.py --result_dir <e009 dir> --caption_file F --slot2 C_condition --slot3 C_action --out J"""
import argparse, hashlib, json, os, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stagePD"))
import numpy as np                                            # noqa: E402
import codon_word_decoding as C                               # noqa: E402  the pinned scorer module (main() is not run)

ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--caption_file", required=True); ap.add_argument("--slot2", required=True); ap.add_argument("--slot3", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
C.AXES[1] = a.slot2; C.AXES[2] = a.slot3
args = C.parse_args_txt(os.path.join(a.result_dir, "args.txt")); cache = args.siglip2_feature_cache_dir
opt = set(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy")))
tr, _, _ = C.DL.load_dataset(getattr(args, "dataset_dir", "dataset"), args.dataset, setting=getattr(args, "setting", "setting1"), train_transform=None, test_transform=None, load_train=True, load_database=False, load_test=False,
                             return_index=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
rows = np.asarray(tr._feat_cache_rows); image_ids = json.load(open(os.path.join(cache, "image_ids.json"))); captions = {}
for line in open(a.caption_file):
    r = json.loads(line); captions[str(r["image_id"])] = r.get("descriptions") or r.get("codebook_texts") or {}
idx = [i for i in range(len(tr)) if int(rows[i]) in opt and str(image_ids[int(rows[i])]) in captions]
vocab = C.distinctive_vocab([captions[str(image_ids[int(rows[i])])] for i in idx])
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
out = {"pythonhashseed": os.environ.get("PYTHONHASHSEED"), "n_train": len(idx), "axes": {ax: {"size": len(v), "order_sha256": sha("\n".join(v)), "membership_sha256": sha("\n".join(sorted(v))), "vocab": v} for ax, v in vocab.items()}}
json.dump(out, open(a.out, "w"), indent=1); print("[probe]", out["pythonhashseed"], {ax: (d["size"], d["order_sha256"][:8], d["membership_sha256"][:8]) for ax, d in out["axes"].items()})
