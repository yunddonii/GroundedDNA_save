"""Stage V7 U2 semantic supplement (2026-11-13; PREREGISTRATION_U2_SUPP.md): pure functions shared by near_supp.py, dec_supp.py,
summarize_u2_supp.py and synth/u2_supp_synth.py. No model, data or file access here.

S1 known_and_share(sets, max_df, need): from one axis' per-row element sets (in row order, as a3_v2.main computes them) -> the df-filtered
   sets, the known-row mask (>= need elements after the filter; 'unknown is not negative') and the pair-share matrix a3_v2 builds
   (|E_i & E_j| >= need, i < j). The caller checks that this share equals the scorer's own lexical rule.
S2 r2_decoder(utr, ytr, ute, yte, n_units): decoder fitted on opt_train KNOWN images only (>= 1 vocabulary word on the axis): per codon
   the word with the highest training precision (first index on ties), that precision as confidence, support = known training images with
   the codon; read on held-out KNOWN images: covered = support >= MIN_SUPPORT and confidence >= theta; coverage = covered / known;
   precision = share of covered images whose decoded word is in their own word set (None when nothing is covered).
S3 helpers for the three-state verdict."""
from collections import Counter

import numpy as np

MIN_SUPPORT = 5
THETAS = (0.3, 0.5, 0.7)
PRIMARY_THETA = 0.5
MIN_COUNT = 50          # harm items: reference count below this -> untestable; precision: either arm's covered images below this -> untestable


def known_and_share(sets, max_df, need):
    import torch
    N = len(sets)
    df = Counter(w for s in sets for w in s)
    ok = {w for w, c in df.items() if c / N <= max_df}
    El = [set(s) & ok for s in sets]
    known = torch.tensor([len(e) >= need for e in El], dtype=torch.bool)
    vocab = sorted(ok); pos = {w: i for i, w in enumerate(vocab)}
    X = torch.zeros(N, max(1, len(vocab)))
    for i, e in enumerate(El):
        for w in e:
            X[i, pos[w]] = 1.0
    share = ((X @ X.t()) >= need) & torch.triu(torch.ones(N, N, dtype=torch.bool), diagonal=1)
    return El, known, share


def r2_decoder(utr, ytr, ute, yte, n_units, thetas=THETAS, min_support=MIN_SUPPORT):
    utr = np.asarray(utr).astype(np.int64); ute = np.asarray(ute).astype(np.int64)
    ytr = np.asarray(ytr) > 0; yte = np.asarray(yte) > 0
    known_tr = ytr.any(1); known_te = yte.any(1)
    sup = np.bincount(utr[known_tr], minlength=n_units)
    pos = np.zeros((n_units, ytr.shape[1]))
    np.add.at(pos, utr[known_tr], ytr[known_tr].astype(np.float64))
    prec = pos / np.maximum(sup, 1)[:, None]
    word = prec.argmax(1); conf = prec[np.arange(n_units), word]
    hit = yte[np.arange(len(ute)), word[ute]]
    n_known = int(known_te.sum()); out = {"n_known_heldout": n_known, "n_known_train": int(known_tr.sum()), "by_theta": {}}
    for th in thetas:
        cov = known_te & (sup[ute] >= min_support) & (conf[ute] >= th)
        n = int(cov.sum())
        out["by_theta"][f"{th:.1f}"] = {"covered": n, "coverage": (n / n_known) if n_known else None,
                                       "precision": float(hit[cov].mean()) if n else None, "hits": int(hit[cov].sum())}
    return out


def ratio_state(arm_rate, ref_rate, ref_count, tol=1.10):
    """Harm item: ratio arm / reference applied only when the reference count >= MIN_COUNT. Returns (ratio or None, 'ok'|'FAIL'|'untestable')."""
    if ref_count < MIN_COUNT or not ref_rate:
        return None, "untestable"
    r = arm_rate / ref_rate
    return r, ("FAIL" if r > tol else "ok")


def precision_state(arm, ref, tol=.02):
    """Decoder precision at the primary theta: compared only when both arms cover >= MIN_COUNT held-out images."""
    if arm["precision"] is None or ref["precision"] is None or arm["covered"] < MIN_COUNT or ref["covered"] < MIN_COUNT:
        return None, "untestable"
    d = arm["precision"] - ref["precision"]
    return d, ("FAIL" if d < -tol else "ok")


def combine(states):
    """Three-state verdict: any FAIL -> FAIL; else any untestable -> NOT ESTABLISHED; else PASS."""
    states = list(states)
    return "FAIL" if "FAIL" in states else "NOT ESTABLISHED" if "untestable" in states else "PASS"
