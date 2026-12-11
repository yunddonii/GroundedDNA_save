"""Router analysis figure (2026-10-22): per-slot routing weight maps w_m on 14 x 14 patches for held-out COCO images (seed 42, N44),
caption routing (T), deployment student (D) and text-OFF (OFF D), next to the image with the primary (red) / other-object (cyan) GT contours.
Usage: make_fig.py --out fig_coco_s42.png [--k 6]"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f"; ROOT = "/home/yschoi/GroundedDNA/dataset/MSCOCO"
SLOTS = ["1 primary", "2 other obj", "3 action", "4 scene"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=6); a = ap.parse_args()
    on = np.load(os.path.join(HERE, "maps/coco_on_s42.npz")); off = np.load(os.path.join(HERE, "maps/coco_off_s42.npz"))
    assert (on["rows"] == off["rows"]).all()
    T = np.load(os.path.join(HERE, "coco_targets_v6c1f.npz")); pos = {int(r): j for j, r in enumerate(T["rows"])}
    ids = json.load(open(os.path.join(CACHE, "image_ids.json")))
    caps = {}
    for line in open(os.path.join(CACHE, "captions_axes_v6r3a.jsonl")):
        r = json.loads(line); caps[r["image_id"]] = r["codebook_texts"]
    pick = [i for i, r in enumerate(on["rows"]) if np.isfinite(T["primary"][pos[int(r)]]).all() and np.isfinite(T["other"][pos[int(r)]]).all()][:a.k]
    modes = [("T", on["T_w"]), ("D", on["D_w"]), ("OFF", off["D_w"])]
    fig, ax = plt.subplots(len(pick), 1 + 4 * len(modes), figsize=(1.6 * (1 + 4 * len(modes)), 1.75 * len(pick)))
    for r_i, i in enumerate(pick):
        row = int(on["rows"][i]); im = Image.open(os.path.join(ROOT, ids[row])).convert("RGB").resize((224, 224))
        ax[r_i, 0].imshow(im)
        for name, col in (("primary", "red"), ("other", "cyan")):
            cv = T[name][pos[row]].reshape(14, 14)
            ax[r_i, 0].contour(np.kron(cv, np.ones((16, 16))), levels=[0.5], colors=col, linewidths=1.2)
        c = caps.get(ids[row], {})
        ax[r_i, 0].set_title(f"{c.get('C_primary_object', '')[:22]} | {c.get('C_other_object', '')[:14]}", fontsize=6)
        for mi, (mn, W) in enumerate(modes):
            w = W[i].astype(np.float32)                       # [196, 4]
            for m in range(4):
                axx = ax[r_i, 1 + 4 * mi + m]
                axx.imshow(im, alpha=0.35); axx.imshow(np.kron((w[:, m] * 196).reshape(14, 14), np.ones((16, 16))), cmap="magma", alpha=0.75, vmin=0, vmax=4)
                if r_i == 0:
                    axx.set_title(f"{mn} s{SLOTS[m]}", fontsize=6)
    for x in ax.ravel():
        x.set_xticks([]); x.set_yticks([])
    plt.tight_layout(); plt.savefig(os.path.join(HERE, a.out), dpi=110); print("wrote", a.out)


if __name__ == "__main__":
    main()
