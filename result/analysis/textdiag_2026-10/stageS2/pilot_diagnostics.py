"""POST-HOC diagnostics of the S2 pilot (NOT the pre-registered gates; written 2026-10-09 after validate_pilot.py failed
gates 3, 4, 6, 7). Two instrument questions:
  (a) gates 3 and 7 used the A3 v2 noun rule, which drops nouns of <= 3 letters (dog, bus, sun, sky) and nouns ending in
      -ing/-ed (building); recomputed with a plain noun-phrase head rule (validate_pilot.head_noun);
  (b) gate 6 compares raw CLIP cosines of SHORT phrases (new) with LONG sentences (old); short phrases share a large common
      component, so raw cosines are higher for any pair. Reported: within-image cross-axis cosine minus cross-image
      cross-axis cosine ("image excess"), raw and after a partial whitening fitted on each caption set's own local phrases.
Usage: pilot_diagnostics.py --dataset DS --pilot JSONL --out OUT.json
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, TD); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(TD, "stageS0"))
from a3_v2 import elements  # noqa: E402
from validate_pilot import OLD, LOCAL, OLD_LOCAL, NOUN_AX, head_noun, whitener  # noqa: E402


def stats(T, rng):
    """T [n,4,D] unit vectors: within-image cross-axis, cross-image cross-axis, cross-image same-axis cosine."""
    n = len(T); pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    within = float(np.mean([(T[:, i] * T[:, j]).sum(-1).mean() for i, j in pairs]))
    a = rng.integers(0, n, 20000); b = rng.integers(0, n, 20000); k = a != b; a, b = a[k], b[k]
    cross_x = float(np.mean([(T[a, i] * T[b, j]).sum(-1).mean() for i, j in pairs]))
    cross_s = float(np.mean([(T[a, m] * T[b, m]).sum(-1).mean() for m in range(4)]))
    return {"within_image_cross_axis": round(within, 4), "cross_image_cross_axis": round(cross_x, 4),
            "cross_image_same_axis": round(cross_s, 4), "image_excess": round(within - cross_x, 4)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--pilot", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.pilot)]; C = [r["codebook_texts"] for r in rows]; n = len(C)
    old = {}
    for l in open(OLD[a.dataset]):
        r = json.loads(l); old[r["image_id"]] = r.get("codebook_texts") or r.get("descriptions")
    res = {"dataset": a.dataset, "note": "post-hoc diagnostics, not the pre-registered gates"}
    hn = [bool(head_noun(c.get(ax, ""))) for c in C for ax in NOUN_AX]
    res["gate3_head_noun_with_plain_rule"] = round(float(np.mean(hn)), 4)
    import dense_clip as DC
    bb = DC.load_backbone("cpu")
    newT = DC.text_features(bb, [c.get(ax, "") for c in C for ax in LOCAL], "cpu").numpy().astype(np.float64).reshape(n, 4, -1)
    oc = [old[r["image_id"]] for r in rows if r["image_id"] in old]
    oldT = DC.text_features(bb, [c.get(ax, "") for c in oc for ax in OLD_LOCAL], "cpu").numpy().astype(np.float64).reshape(len(oc), 4, -1)
    out = {}
    for name, T in (("new", newT), ("old_PSA_colour", oldT)):
        wf = whitener(T.reshape(-1, T.shape[-1]))
        Tw = wf(T.reshape(-1, T.shape[-1])).reshape(T.shape); Tw /= np.linalg.norm(Tw, axis=-1, keepdims=True)
        out[name] = {"raw": stats(T, np.random.default_rng(1234)), "self_whitened": stats(Tw, np.random.default_rng(1234))}
    res["gate6_distinctness_diagnostic"] = out
    # gate 7 with the plain head-noun rule, in raw and self-whitened space
    g7 = {}
    for space in ("raw", "self_whitened"):
        if space == "raw":
            X3 = newT
        else:
            wf = whitener(newT.reshape(-1, newT.shape[-1])); X3 = wf(newT.reshape(-1, newT.shape[-1])).reshape(newT.shape)
        tot_n = tot_c = m = 0
        for k, ax in enumerate(LOCAL):
            if ax not in NOUN_AX:
                continue
            X = X3[:, k] / np.linalg.norm(X3[:, k], axis=1, keepdims=True); S = X @ X.T; np.fill_diagonal(S, -np.inf); nn = S.argmax(1)
            txt = [c.get(ax, "") for c in C]; col = [elements(t, "colour") for t in txt]; hd = [head_noun(t) for t in txt]
            idx = [i for i in range(n) if col[i]]
            tot_n += sum(bool(hd[i]) and hd[i] == hd[nn[i]] for i in idx); tot_c += sum(bool(col[i] & col[nn[i]]) for i in idx); m += len(idx)
        g7[space] = {"phrases": m, "nn_same_head_noun": tot_n, "nn_shares_modifier": tot_c, "ratio": round(tot_n / tot_c, 3) if tot_c else None}
    res["gate7_with_plain_head_rule"] = g7
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
