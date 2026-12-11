"""FGR grid: for each condition, every model's top-K (same tie permutation as the scorer) with the per-item AND judgement as the
border (green yes / red no / grey unknown); image loading and borders reuse stageVIZ/make_figs.py (no reimplementation). Display
is a centre crop; judgements must be made on the full image. Usage: render_detail_grid.py --manifest M --annotations A --ds coco --out DIR"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stageVIZ"))
import fgr_core as C  # noqa: E402
import make_figs as F  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--annotations", required=True)
    ap.add_argument("--ds", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    man = json.load(open(a.manifest)); spec, codes, _ = C.load_inputs(man); K = int(spec["K"]); seed = int(spec["tie_policy"]["seed"])
    ann = C.validate_annotations([json.loads(l) for l in open(a.annotations) if l.strip()], spec["conditions"], spec.get("truth_mode", "visual_detail"))
    col = {"yes": "#1a9850", "no": "#d73027", "unknown": "#999999"}
    for cid, cond in spec["conditions"].items():
        names = list(man["models"]); fig, axs = plt.subplots(len(names), K + 1, figsize=((K + 1) * 1.5, len(names) * 1.9))
        axs = np.atleast_2d(axs)
        for r, name in enumerate(names):
            z = np.load(man["models"][name]["codes"]); q = [F.rel(x) for x in z["q_paths"]]; g = [F.rel(x) for x in z["g_paths"]]
            qi = q.index(cond["query_image"]); order, dist = C.hamming_rank(z["q_dna"][qi], z["g_dna"], C.tie_permutation(len(g), seed))
            axs[r, 0].imshow(F.img(a.ds, z["q_paths"][qi])); axs[r, 0].set_ylabel(name, fontsize=7); F.border(axs[r, 0], "#2166ac")
            for c, gi in enumerate(order[:K]):
                v = C.item_judgement(ann.get(cid, {}), g[gi], cond); ax = axs[r, c + 1]; ax.imshow(F.img(a.ds, z["g_paths"][gi])); F.border(ax, col[v], 4)
                ax.set_title(f"d={dist[gi]} {v}", fontsize=6)
            for ax in axs[r]:
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{cid}: " + " AND ".join(x["id"] for x in cond["atoms"]) + " (display crop; judged on full images)", fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f"{cid}.png"), dpi=100); plt.close(fig)
