"""SR contract v2 sections 3-4: per-image element sets of the TRAIN split, relevance, judged masks, graded gain.

Every axis is a bool multi-hot matrix [N_train, V] over the train.txt row order, with its vocabulary. Observed = >= 1
element. Masks depend on annotations only (never on codes or rankings).
Axes:
  coco   : O (80 categories), O-p (O without person; sensitivity of O, not an independent axis),
           A (action words, consensus >= 2 captions), L (place words, consensus >= 2), A1 / L1 (>= 1 caption, sensitivity)
  nus    : object, scene (label groups); ambiguous (report only)
  flickr : object, scene, ambiguous -- every Flickr axis is PROVISIONAL (no column-name source; not used for decisions)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sr_data as D  # noqa: E402
import sr_text as T  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GRADED_AXES = {"coco": ["O", "A", "L"], "nus": ["object", "scene"], "flickr": ["object", "scene"]}
PROVISIONAL = {"flickr"}


def _read_lines(path):
    with open(path) as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def load_lexicons(lex_dir=HERE):
    act = set(_read_lines(os.path.join(lex_dir, "lexicon_action.txt")))
    place = _read_lines(os.path.join(lex_dir, "lexicon_place.txt"))
    uni = {p for p in place if " " not in p}
    bi = {p for p in place if " " in p}
    return act, uni, bi


def _to_matrix(sets, vocab):
    pos = {v: i for i, v in enumerate(vocab)}
    M = np.zeros((len(sets), len(vocab)), dtype=bool)
    for i, s in enumerate(sets):
        for e in s:
            M[i, pos[e]] = True
    return M


def caption_axes(paths, lex_dir=HERE, k=T.CONSENSUS):
    """A and L element sets (consensus >= k captions) for the given COCO train paths."""
    act, uni, bi = load_lexicons(lex_dir)
    caps = D.coco_captions(paths)
    A, L = [], []
    for p in paths:
        per_a, per_l = [], []
        for c in caps[p]:
            tk = T.tokens(c)
            per_a.append(T.match_action(tk, act))
            per_l.append(T.match_place(tk, uni, bi))
        A.append(T.consensus(per_a, k))
        L.append(T.consensus(per_l, k))
    return A, L, sorted(act), sorted(uni | bi)


def build_axes(ds, lex_dir=HERE, with_captions=True):
    """dict axis -> {"M": bool [N, V], "vocab": [...], "provisional": bool}; plus "_paths" (train.txt order)."""
    paths, lab = D.train_split(ds)
    assert not (set(paths) & D.official_paths(ds)), "train split overlaps official rows"
    axes = {}
    if ds == "coco":
        names = D.coco_category_names_alphabetical()
        assert lab.shape[1] == 80
        axes["O"] = {"M": lab.astype(bool), "vocab": names, "provisional": False}
        keep = [i for i, n in enumerate(names) if n != "person"]
        axes["O-p"] = {"M": lab[:, keep].astype(bool), "vocab": [names[i] for i in keep], "provisional": False,
                       "note": "sensitivity of O, not an independent axis"}
        if with_captions:
            A, L, av, lv = caption_axes(paths, lex_dir, k=2)
            A1, L1, _, _ = caption_axes(paths, lex_dir, k=1)
            axes["A"] = {"M": _to_matrix(A, av), "vocab": av, "provisional": False,
                         "note": "action-word sharing, not a relation-tuple test"}
            axes["L"] = {"M": _to_matrix(L, lv), "vocab": lv, "provisional": False}
            axes["A1"] = {"M": _to_matrix(A1, av), "vocab": av, "provisional": False, "note": ">=1 caption sensitivity"}
            axes["L1"] = {"M": _to_matrix(L1, lv), "vocab": lv, "provisional": False, "note": ">=1 caption sensitivity"}
    else:
        cols = D.NUS_COLUMNS if ds == "nus" else D.FLICKR_COLUMNS
        assert lab.shape[1] == len(cols), (ds, lab.shape, len(cols))
        prov = ds in PROVISIONAL
        for g, members in D.GROUPS[ds].items():
            idx = [cols.index(m) for m in members]
            axes[g] = {"M": lab[:, idx].astype(bool), "vocab": members, "provisional": prov}
        grouped = sorted(sum(D.GROUPS[ds].values(), []))
        assert grouped == sorted(cols), "label groups do not partition the columns"
    axes["_paths"] = paths
    axes["_labels"] = lab
    return axes


def observed(ax):
    return ax["M"].any(1)


def share_judged(ax, q, g):
    """(share, judged) bool [len(q), len(g)] for one axis; judged = both observed; share = judged & >= 1 common element."""
    M = ax["M"].astype(np.float32)
    obs = observed(ax)
    judged = obs[q][:, None] & obs[g][None, :]
    share = ((M[q] @ M[g].T) > 0) & judged
    return share, judged


def jaccard(ax, q, g):
    M = ax["M"].astype(np.float32)
    inter = M[q] @ M[g].T
    union = M[q].sum(1, keepdims=True) + M[g].sum(1, keepdims=True).T - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def graded_gain(axes, names, q, g):
    """Mean Jaccard over axes observed on both sides ('mean similarity of the observed axes'); judged = >= 1 such axis.
    Returns (gain float [q, g] with 0 where not judged, judged bool, n_observed_axes int [q, g])."""
    num = np.zeros((len(q), len(g)), dtype=np.float64)
    cnt = np.zeros((len(q), len(g)), dtype=np.int16)
    for n in names:
        ax = axes[n]
        obs = observed(ax)
        both = obs[q][:, None] & obs[g][None, :]
        num += np.where(both, jaccard(ax, q, g), 0.0)
        cnt += both
    judged = cnt > 0
    gain = np.where(judged, num / np.maximum(cnt, 1), 0.0)
    return gain, judged, cnt


def coverage(ax, rows):
    obs = observed(ax)[rows]
    return {"coverage": float(obs.mean()), "elements_per_row_mean": float(ax["M"][rows].sum(1).mean()),
            "elements_per_observed_row_mean": (float(ax["M"][rows][obs].sum(1).mean()) if obs.any() else None)}
