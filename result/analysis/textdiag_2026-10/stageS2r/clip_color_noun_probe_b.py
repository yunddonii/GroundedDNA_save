"""S2 re-review, follow-up to clip_color_noun_probe.py: is the colour dominance of short phrases a shared offset or
genuine? (1) centre on the phrase set's own mean; (2) partial whitening (gamma .25) fitted on the phrase set itself;
(3) the template "a photo of a {phrase}." in raw space; (4) longer phrases that add one content word after the noun
("{colour} {noun} near a {context}"). Usage: clip_color_noun_probe_b.py --out probe_b.json
"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stageS0"))
import dense_clip as DC  # noqa: E402
from clip_color_noun_probe import COLORS, OBJ, SCENE, stats  # noqa: E402

CONTEXT = ["tree", "house", "car", "fence", "table", "window", "road", "wall", "river", "bench"]


def pw(X, gamma=0.25, eps=1e-5):
    mu = X.mean(0); Xc = X - mu; C = Xc.T @ Xc / len(X); S, U = np.linalg.eigh(C)
    W = U @ np.diag((np.clip(S, 0, None) + eps) ** (-gamma)) @ U.T
    return Xc @ W


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    bb = DC.load_backbone("cpu"); res = {}
    keys = [(c, n) for c in COLORS for n in OBJ]
    bare = [f"{c} {n}" for c, n in keys]
    tmpl = [f"a photo of a {c} {n}." for c, n in keys]
    rng = np.random.default_rng(0)
    longp = [f"{c} {n} near a {CONTEXT[rng.integers(len(CONTEXT))]}" for c, n in keys]
    for name, texts in (("bare", bare), ("template", tmpl), ("with_context_word", longp)):
        T = DC.text_features(bb, texts, "cpu").numpy().astype(np.float64)
        for space, X in (("raw", T), ("centred_on_phrase_mean", T - T.mean(0)), ("whitened_on_phrases_g025", pw(T))):
            E = {k: X[i] for i, k in enumerate(keys)}
            res[f"{name}/{space}"] = stats(E, COLORS, OBJ)
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res.items():
        print(f"{k:45s} nn same noun {v['nn_share_same_noun']:.3f}  nn same colour {v['nn_share_same_attr']:.3f}  "
              f"cos same-noun {v['cos_same_noun_other_attr']:.3f}  cos same-colour {v['cos_same_attr_other_noun']:.3f}")


if __name__ == "__main__":
    main()
