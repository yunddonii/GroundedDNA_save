"""(2026-11-30 item 1) independent check of the Flickr label-column identities used by the condition / scene / object groups:
for every column of setting1/train.txt (5,000 rows), the MIRFLICKR user tags (images/meta/tags/tags<id>.txt, written by the photo
owners, independent of our captions and of the labels) with the highest lift P(tag | column) / P(tag), tags with >= 25 rows in the
column. Output JSON: per column, the empirical name (sr_data.FLICKR_COLUMNS) and the top 6 tags (count in column, lift)."""
import json, os, re, sys
import numpy as np
sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR")
import sr_data as D  # noqa: E402
TAGS = "/home/yschoi/remote_data_ailab/Flickr25k/images/meta/tags"
paths, lab = D.train_split("flickr"); lab = lab.astype(bool)
tags = []
for p in paths:
    i = int(re.search(r"im(\d+)\.jpg", p).group(1))
    with open(os.path.join(TAGS, f"tags{i}.txt"), errors="ignore") as f:
        tags.append({t.strip().lower() for t in f if t.strip()})
vocab = {}
for s in tags:
    for t in s:
        vocab[t] = vocab.get(t, 0) + 1
V = [t for t, n in vocab.items() if n >= 25]; idx = {t: k for k, t in enumerate(V)}
M = np.zeros((len(paths), len(V)), bool)
for r, s in enumerate(tags):
    for t in s:
        if t in idx:
            M[r, idx[t]] = True
base = M.mean(0); out = {}
for c, name in enumerate(D.FLICKR_COLUMNS):
    rows = lab[:, c]; cnt = M[rows].sum(0); p = cnt / max(rows.sum(), 1); lift = p / np.maximum(base, 1e-9)
    ok = np.flatnonzero(cnt >= 25); top = ok[np.argsort(-lift[ok])][:6]
    out[f"{c:02d}_{name}"] = {"n_rows": int(rows.sum()), "top_tags": [(V[k], int(cnt[k]), round(float(lift[k]), 2)) for k in top]}
json.dump(out, open(sys.argv[1], "x"), indent=1)
for k, v in out.items():
    print(k, v["n_rows"], v["top_tags"])
