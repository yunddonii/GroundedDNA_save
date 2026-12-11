"""Stage CC0 pure functions (numpy only): codon tables, F1 restricted argmax, F2 MAP-constrained DP, validity, metrics.
Codon index c = 16*b0 + 4*b1 + b2, bases A0 C1 G2 T3. Rules: GC count in [GC_LO, GC_HI] over 15 nt, homopolymer run <= MAX_RUN."""
import itertools
import numpy as np

GC_LO, GC_HI, MAX_RUN, NSLOT = 6, 9, 3, 5
COD = np.array(list(itertools.product(range(4), repeat=3)))           # [64, 3]
ISGC = np.array([0, 1, 1, 0])
GCC = ISGC[COD].sum(1)                                                 # [64]


def logp_codon(logits):
    """logits [K, 3, 4] (float) -> joint log-prob table [K, 64] = sum_l log_softmax(logits[:, l])[c_l] in float64."""
    x = np.asarray(logits, dtype=np.float64)
    ls = x - np.logaddexp.reduce(x, axis=-1, keepdims=True)
    return ls[:, 0, COD[:, 0]] + ls[:, 1, COD[:, 1]] + ls[:, 2, COD[:, 2]]


def f1_table(lp, allowed):
    """Restricted argmax per codeword. lp [K, 64]; allowed: list of codon ids. Ties -> smallest codon id (np.argmax = first)."""
    mask = np.full(64, -np.inf); mask[np.asarray(allowed, int)] = 0.0
    return np.argmax(lp + mask[None, :], axis=1)


def codons_to_bases(cod):
    """cod [N, 5] codon ids -> bases [N, 15]."""
    return COD[cod].reshape(cod.shape[0], -1)


def bases_to_codons(b):
    b3 = np.asarray(b).reshape(-1, NSLOT, 3)
    return b3[:, :, 0] * 16 + b3[:, :, 1] * 4 + b3[:, :, 2]


def max_run(b):
    b = np.asarray(b); best = np.ones(len(b), int); cur = np.ones(len(b), int)
    for i in range(1, b.shape[1]):
        cur = np.where(b[:, i] == b[:, i - 1], cur + 1, 1); best = np.maximum(best, cur)
    return best


def valid(b):
    gc = ISGC[np.asarray(b)].sum(1)
    return (gc >= GC_LO) & (gc <= GC_HI) & (max_run(b) <= MAX_RUN)


# ---- F2: MAP-constrained decoding over the 15-nt string ------------------------------------------------------------
# state = (gc so far in 0..GC_HI, last base lb in 0..4 (4 = start), run length r in 0..3); s = lb*4 + r (20 states)
def _transitions():
    T = np.full((20, 64), -1, int)
    for lb in range(5):
        for r in range(4):
            for c in range(64):
                l, rr, ok = lb, r, True
                for b in COD[c]:
                    rr = rr + 1 if b == l else 1; l = b
                    if rr > MAX_RUN: ok = False
                if ok: T[lb * 4 + r, c] = l * 4 + rr
    return T
TRANS = _transitions()
S0 = 4 * 4 + 0


def f2_decode(lps):
    """lps: list of NSLOT arrays [N, 64] (per-image codon log-probs). Returns codon ids [N, NSLOT]: the legal sequence with the
    largest sum of log-probs; ties -> lexicographically smallest codon-id sequence (forward greedy with exact recomputation)."""
    N = lps[0].shape[0]; G = GC_HI + 1; NEG = -np.inf
    V = [None] * (NSLOT + 1)
    fin = np.full((N, G, 20), NEG); fin[:, GC_LO:GC_HI + 1, :] = 0.0
    V[NSLOT] = fin
    gidx = np.arange(G)
    def cand_all(m, gc, s):                                  # gc [N], s [N] -> [N, 64]
        out = np.full((N, 64), NEG)
        for c in range(64):
            ng = gc + GCC[c]; ns = TRANS[s, c]
            ok = (ns >= 0) & (ng <= GC_HI)
            v = np.full(N, NEG)
            v[ok] = lps[m][ok, c] + V[m + 1][np.nonzero(ok)[0], ng[ok], ns[ok]]
            out[:, c] = v
        return out
    for m in range(NSLOT - 1, -1, -1):
        Vm = np.full((N, G, 20), NEG)
        for s in range(20):
            for c in range(64):
                ns = TRANS[s, c]
                if ns < 0: continue
                ng = gidx + GCC[c]; okg = ng <= GC_HI
                val = np.full((N, G), NEG)
                val[:, okg] = lps[m][:, c:c + 1] + V[m + 1][:, ng[okg], ns]
                Vm[:, :, s] = np.maximum(Vm[:, :, s], val)
        V[m] = Vm
    gc = np.zeros(N, int); s = np.full(N, S0); out = np.zeros((N, NSLOT), int)
    for m in range(NSLOT):
        cand = cand_all(m, gc, s)
        c = np.argmax(cand, axis=1)
        assert np.isfinite(cand[np.arange(N), c]).all(), "no legal sequence"
        out[:, m] = c; gc = gc + GCC[c]; s = TRANS[s, c]
    return out


def collisions(codes, Y):
    """codes [N, 15] DB codes; Y [N, C] multi-hot (0/1). Pairs i<j. Returns counts with explicit denominators."""
    Y = (np.asarray(Y) > 0).astype(np.float32); lab = Y.sum(1) > 0
    n = len(codes); nl = int(lab.sum())
    share_all = 0
    Yl = Y[lab]
    for i in range(0, nl, 2048):
        S = Yl[i:i + 2048] @ Yl.T
        share_all += int((S > 0).sum())
    share_all = (share_all - nl) // 2                                   # remove diagonal, unordered
    lab_pairs = nl * (nl - 1) // 2
    disj_all = lab_pairs - share_all
    _, inv, cnt = np.unique(np.asarray(codes), axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    coll = share = disj = miss = 0
    for gidx in np.nonzero(cnt >= 2)[0]:
        idx = np.nonzero(inv == gidx)[0]; k = len(idx); coll += k * (k - 1) // 2
        L = lab[idx]; Yi = Y[idx]; S = Yi @ Yi.T
        iu = np.triu_indices(k, 1)
        both = L[iu[0]] & L[iu[1]]
        miss += int((~both).sum()); sh = (S[iu] > 0) & both
        share += int(sh.sum()); disj += int((both & ~sh).sum())
    return {"n_db": n, "n_labelled": nl, "pairs_labelled": lab_pairs, "pairs_label_disjoint": disj_all,
            "pairs_label_sharing": share_all, "code_collision_pairs": coll, "collisions_label_sharing": share,
            "collisions_label_disjoint": disj, "collisions_label_missing": miss,
            "bad_over_disjoint_pairs": (disj / disj_all) if disj_all else None,
            "bad_over_code_collisions": (disj / coll) if coll else None}


def merges(cb, cod):
    """cb [N, 5] codeword ids, cod [N, 5] codon ids (DB). Per slot: used codewords, distinct codons, excess, max codewords per
    codon (over the modal codon of each codeword), codewords whose codon varies across images, images off the modal codon."""
    out = []
    for m in range(NSLOT):
        ks = np.unique(cb[:, m]); modal = {}; vary = 0; off = 0
        for k in ks:
            cs, ct = np.unique(cod[cb[:, m] == k, m], return_counts=True)
            modal[int(k)] = int(cs[np.argmax(ct)]); vary += int(len(cs) > 1); off += int(ct.sum() - ct.max())
        mc = np.array(list(modal.values())); _, per = np.unique(mc, return_counts=True)
        out.append({"used_codewords": int(len(ks)), "distinct_codons_modal": int(len(per)), "excess": int(len(ks) - len(per)),
                    "max_codewords_per_codon": int(per.max()), "codewords_with_varying_codon": vary,
                    "images_off_modal_codon": off, "n_images": int(len(cb))})
    return out
