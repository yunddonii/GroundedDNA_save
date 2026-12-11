"""(2026-12-03, ROT official stage, part C) Stage CS caption embedding for a POPULATION. Copy of stageCS/cs_embed.py (diff
rot_embed_vs_cs_embed.diff) with three changes: (1) the rows are a rot_interp population (validation: the rows of a stored SR code file;
official: setting1 test.txt + database.txt, only with --released), in the order query rows then gallery rows; (2) captions come from
rot_interp.coco_captions_cov (sr_data.coco_captions without the all-rows-have-captions assertion): a row with 0 captions gets n_caps 0 and a
zero mean vector and is counted, and rot_interp cs removes such rows from both sides; (3) per-caption vectors are saved only for the rows of
Stage CS gate G3's 50 sampled pairs (g3_* keys), not for all captions. Evaluator, tokenizer settings, flat caption order, batch 256,
pooling, L2 and the float64 mean are cs_embed's. GPU 0 of CUDA_VISIBLE_DEVICES.
Usage: rot_embed.py --pop validation --ref SR_NPZ --out EMB.npz | --pop official --released --out EMB.npz   (refuses to overwrite)"""
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rot_interp as RI  # noqa: E402

SNAP = ("/home/yschoi/.cache/huggingface/hub/models--sentence-transformers--all-mpnet-base-v2/snapshots/"
        "e8c3b32edf5434bc2275fc9bab85f82640a19130")
SAFETENSORS_SHA = "78c0197b6159d92658e319bc1d72e4c73a9a03dd03815e70e555c5ef05615658"


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--pop", required=True, choices=("validation", "official")); ap.add_argument("--ref")
    ap.add_argument("--released", action="store_true"); ap.add_argument("--out", required=True); ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args(argv)
    assert a.out.endswith(".npz") and not os.path.exists(a.out) and not os.path.exists(a.out + ".json"), a.out
    t0 = time.time()
    if a.pop == "validation":
        RI.forbid_official_lists(); pop = RI.validation_population("coco", a.ref)
    else:
        pop = RI.official_population("coco", a.released)
    paths = pop.q_paths + pop.g_paths
    caps = RI.coco_captions_cov(paths)
    n_caps = np.array([len(caps[p]) for p in paths])
    flat, owner = [], []
    for i, p in enumerate(paths):
        for c in caps[p]:
            flat.append(c.strip()); owner.append(i)
    owner = np.array(owner, dtype=np.int64)
    assert RI.sha(os.path.join(SNAP, "model.safetensors")) == SAFETENSORS_SHA, "evaluator weights differ from Stage CS"
    import torch
    from transformers import AutoModel, AutoTokenizer
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tok = AutoTokenizer.from_pretrained(SNAP); mdl = AutoModel.from_pretrained(SNAP).eval().to("cuda:0")
    E = np.zeros((len(flat), mdl.config.hidden_size), np.float32)
    with torch.no_grad():
        for s in range(0, len(flat), a.batch):
            b = tok(flat[s:s + a.batch], padding=True, truncation=True, max_length=384, return_tensors="pt").to("cuda:0")
            h = mdl(**b).last_hidden_state.float()
            m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            E[s:s + a.batch] = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
    M = np.zeros((len(paths), E.shape[1]), np.float64)
    np.add.at(M, owner, E.astype(np.float64)); M[n_caps > 0] /= n_caps[n_caps > 0][:, None]
    pr = RI.g3_pairs(pop.nq, pop.ng); rows = np.unique(np.concatenate([pr[:, 0], pop.nq + pr[:, 1]]))
    sel = np.isin(owner, rows)
    with open(a.out, "xb") as f:
        np.savez(f, paths=np.array(paths), n_caps=n_caps, mean_emb=M.astype(np.float32), g3_rows=rows, g3_caption_emb=E[sel], g3_owner=owner[sel])
    side = {"out": a.out, "sha256": RI.sha(a.out), "population": pop.record(), "snapshot": SNAP, "safetensors_sha256": SAFETENSORS_SHA,
            "pooling": "mean over attention mask, then L2 per caption", "max_length": 384, "dtype": "fp32", "device": "cuda:0", "batch": a.batch,
            "n_images": len(paths), "n_captions": int(len(flat)), "rows_0_captions": int((n_caps == 0).sum()),
            "n_caps_hist": {int(k): int(v) for k, v in zip(*np.unique(n_caps, return_counts=True))},
            "caption_files": {f: RI.sha(os.path.join(RI.D.CAPTION_DIR, f)) for f in ("captions_train2014.json", "captions_val2014.json")},
            "seconds": round(time.time() - t0, 1)}
    with open(a.out + ".json", "x") as f:
        json.dump(side, f, indent=1)
    print(json.dumps(side)); return 0


if __name__ == "__main__":
    sys.exit(main())
