"""(2026-12-03, ROT official stage, part C) SR and caption-similarity (CS) scores on an arbitrary query / gallery POPULATION, with the
validation definitions unchanged. New file; it imports the reviewed scorers and calls their functions:
  stageSR  sr_score.per_query_binary / summarise / canon_path / check_internal, sr_axes.share_judged / graded_gain / coverage / _to_matrix /
           load_lexicons, sr_text (tokens, match_action, match_place, consensus), sr_data (columns, groups, coco_key, read_split_file,
           train_split, category names), sr_metrics (hamming, tie_ndcg_at_k, chance_ndcg_at_k, _ratio)
  stageCS  cs_score.s_at_k / hamming
  tcsr     tcsr_table.pair_metrics (E1 / U1 / precision / lift from the pair block)
  stageRA  slot_aware_projection.gf_batch_project_to_valid (the frozen GF 15-nt projection, sha a490b42f...)
What changes is only the population and how the work is cut:
  population  'validation' = the stored SR code file's q_rows / g_rows of setting1 train.txt (the SR attempt-2 / roscore population);
              'official'   = setting1 test.txt rows (query) and database.txt rows (gallery), read ONLY with --released (the runner's
                             interpretability phase, after the supervision release). Annotation table = query rows then gallery rows.
  codes       every input goes through ONE adapter: canonical paths must equal the population's paths in order, labels must equal the
              annotation labels row by row, then the GF projection (failures refused). Validation inputs are already final GF codes, so
              the adapter must return them unchanged (checked). A refused input is recorded as status 'unavailable' with its reason and
              the other models are still scored (no reordering, no replacement); the interp gate requires RO_P and RO_L scored.
  A layer     chunks of queries x the whole gallery; inside a chunk the exact sr_score per-query calls (same functions, same arguments).
  pairs       own-slot pair block (S, E, J, TP) counted by grouping rows by (slot codon, element pattern); the [nq, ng] equal / share /
              judged matrices are never built. Equal to sr_metrics.pair_metrics (tests: numpy brute force).
  CS          s(q, g) = m_q . m_g (mean caption vectors, Stage CS), tie-aware s@k by cs_score.s_at_k on query chunks; s_rand = mean of s
              over the gallery. Rows with 0 captions are removed from BOTH sides for every model (counts reported).
Usage:
  rot_interp.py sr --ds coco|nus|flickr --pop validation --ref SR_NPZ --model NAME=SR_NPZ [...] --out OUT.json
  rot_interp.py sr --ds ... --pop official --released --model NAME=CODE_DIR [...] --out OUT.json     (CODE_DIR/extract_{query,db}.npz)
  rot_interp.py cs --pop validation --ref SR_NPZ --emb EMB.npz --model NAME=SR_NPZ [...] --out OUT.json
  rot_interp.py cs --pop official --released --emb EMB.npz --model NAME=CODE_DIR [...] --out OUT.json
Outputs are created exclusively; per-query arrays go to OUT_perquery.npz."""
import argparse, hashlib, json, os, sys, time
sys.dont_write_bytecode = True
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
SRD, CSD, RAD, TCD = (os.path.join(TD, x) for x in ("stageSR", "stageCS", "stageRA", "stageSR/tcsr"))
for _p in (TCD, CSD, RAD, SRD):
    sys.path.insert(0, _p)
import sr_data as D          # noqa: E402
import sr_axes as AX         # noqa: E402
import sr_text as TX         # noqa: E402
import sr_metrics as SM      # noqa: E402
import sr_score as S         # noqa: E402
import cs_score as CSS       # noqa: E402
import tcsr_table as TT      # noqa: E402
from slot_aware_projection import gf_batch_project_to_valid, GLOBAL_FIRST_POLICY  # noqa: E402

A_AXES = {"coco": ["O", "O-p", "A", "L"], "nus": ["object", "scene", "ambiguous"], "flickr": ["object", "scene", "ambiguous"]}
STATUS = {"coco": {"O": "valid", "A": "valid", "L": "valid", "O-p": "sensitivity of O (not an independent axis)"},
          "nus": {"object": "valid", "scene": "valid", "ambiguous": "report only"},
          "flickr": {"object": "not established (provisional)", "scene": "not established (provisional)",
                     "ambiguous": "not established (provisional)"}}
OWN = {"coco": [(1, "O"), (3, "A"), (4, "L")], "nus": [(1, "object"), (4, "scene")], "flickr": [(1, "object"), (4, "scene")]}
NDCG_KS = S.NDCG_KS
CS_KS = (10, 50, 100)
L_NT, SLOTS = 15, 5


class PopulationError(ValueError):
    pass


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ population
class Pop:
    def __init__(self, ds, kind, q_paths, q_lab, g_paths, g_lab, source):
        self.ds, self.kind, self.source = ds, kind, source
        self.q_paths, self.g_paths = list(q_paths), list(g_paths)
        self.q_lab, self.g_lab = np.asarray(q_lab, np.int8), np.asarray(g_lab, np.int8)
        for side in ("q", "g"):
            p = getattr(self, side + "_paths")
            if len(set(p)) != len(p):
                raise PopulationError(f"{kind}: duplicate {side} paths")
            if len(p) != len(getattr(self, side + "_lab")):
                raise PopulationError(f"{kind}: {side} paths / labels differ in length")
        if set(self.q_paths) & set(self.g_paths):
            raise PopulationError(f"{kind}: {len(set(self.q_paths) & set(self.g_paths))} query rows appear in the gallery")
        self.nq, self.ng = len(self.q_paths), len(self.g_paths)

    def record(self):
        return {"dataset": self.ds, "kind": self.kind, "n_query": self.nq, "n_gallery": self.ng, "source": self.source}


def validation_population(ds, ref_npz):
    """The stored SR code file's rows of setting1 train.txt (sr_score.check_internal: rows <-> paths, no duplicates, disjoint)."""
    paths, lab = D.train_split(ds)
    z = dict(np.load(ref_npz))
    q, g = S.check_internal(z, paths, D.DS_ROOT[ds], "population reference")
    if not (np.array_equal(q, z["q_rows"]) and np.array_equal(g, z["g_rows"])):
        raise PopulationError("reference rows disagree with their paths")
    return Pop(ds, "validation", [paths[i] for i in q], lab[q], [paths[i] for i in g], lab[g],
               {"annotation": os.path.join(D.SETTING1[ds], "train.txt"), "rows_from": ref_npz, "rows_from_sha256": sha(ref_npz)})


def official_population(ds, released):
    """setting1 test.txt (query) and database.txt (gallery): paths and labels. Refused unless --released (the runner's released phase)."""
    if not released:
        raise PermissionError("official population refused: pass --released only inside the released official stage")
    qp, ql = D.read_split_file(os.path.join(D.SETTING1[ds], "test.txt"))
    gp, gl = D.read_split_file(os.path.join(D.SETTING1[ds], "database.txt"))
    return Pop(ds, "official", qp, ql, gp, gl, {"query": os.path.join(D.SETTING1[ds], "test.txt"),
                                                "gallery": os.path.join(D.SETTING1[ds], "database.txt")})


def forbid_official_lists():
    """Validation runs and positive controls: any open() of a setting1 test.txt / database.txt raises (installed by main for
    --pop validation, and by the positive-control harness)."""
    import builtins
    real = builtins.open
    if getattr(real, "_rot_guard", False):
        return
    roots = {os.path.realpath(v) for v in D.SETTING1.values()}

    def guarded(file, *a, **k):
        if isinstance(file, (str, bytes, os.PathLike)):
            p = os.path.realpath(os.fsdecode(file))
            if os.path.dirname(p) in roots and os.path.basename(p) in ("test.txt", "database.txt"):
                raise PermissionError(f"official list {p} opened in a validation run")
        return real(file, *a, **k)
    guarded._rot_guard = True
    builtins.open = guarded


# ------------------------------------------------------------------------------------------------ codes (one adapter)
def gf_project(raw, what):
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[1] != L_NT or raw.min() < 0 or raw.max() > 3:
        raise PopulationError(f"{what}: codes are not [N, 15] in 0..3 ({raw.shape})")
    r = gf_batch_project_to_valid(raw, gc_min_frac=0.40, gc_max_frac=0.60, max_run=3, progress=False)
    if r["n_failed"] != 0 or r["compliance_rate"] != 1.0 or r["projected_codes"].shape != raw.shape:
        raise PopulationError(f"{what}: GF projection failed ({r['n_failed']} rows, compliance {r['compliance_rate']})")
    return r["projected_codes"].astype(np.int8), {"rows_changed": int((r["edit_distances"] > 0).sum()),
                                                  "mean_edit": float(r["edit_distances"].mean()), "policy": r["projection_policy"]}


def adapt(pop, side, paths, labels, codes, what):
    """paths (absolute or relative) -> canonical form must equal the population's, in order; labels must equal row by row; GF codes."""
    want_p = pop.q_paths if side == "q" else pop.g_paths
    want_l = pop.q_lab if side == "q" else pop.g_lab
    got = S.canonical_paths(paths, D.DS_ROOT[pop.ds])
    if got != want_p:
        if sorted(got) == sorted(want_p):
            raise PopulationError(f"{what} {side}: same items in a different order")
        raise PopulationError(f"{what} {side}: paths differ from the population")
    lab = np.asarray(labels)
    if lab.shape != want_l.shape or not np.array_equal(lab.astype(np.int64), want_l.astype(np.int64)):
        raise PopulationError(f"{what} {side}: labels differ from the annotation rows")
    return gf_project(codes, f"{what} {side}")


def load_codes(pop, spec, what):
    """official: CODE_DIR with extract_query.npz / extract_db.npz (raw base_indices); validation: a stored SR npz (final GF codes,
    which the projection must leave unchanged)."""
    out = {"input": spec}
    if os.path.isdir(spec):
        for side, f in (("q", "extract_query.npz"), ("g", "extract_db.npz")):
            p = os.path.join(spec, f); z = np.load(p)
            out[side + "_dna"], out[side + "_gf"] = adapt(pop, side, z["image_paths"], z["multi_hot_labels"], z["base_indices"], what)
            out[side + "_sha256"] = sha(p)
    else:
        z = np.load(spec); out["sha256"] = sha(spec)
        for side in ("q", "g"):
            dna, rec = adapt(pop, side, z[side + "_paths"], z[side + "_labels"], z[side + "_dna"], what)
            if not np.array_equal(dna, np.asarray(z[side + "_dna"]).astype(np.int8)):
                raise PopulationError(f"{what} {side}: a stored final GF code changed under the GF projection")
            out[side + "_dna"], out[side + "_gf"] = dna, rec
    return out


# ------------------------------------------------------------------------------------------------ axes
def coco_captions_cov(paths):
    """sr_data.coco_captions with ONE difference: an image without captions is returned with an empty list (counted by the caller)
    instead of failing. Same key (sr_data.coco_key: split + image id from the COCO 2014 file name), same two caption files."""
    want = {D.coco_key(p): p for p in paths}
    if len(want) != len(paths):
        raise PopulationError("two rows map to the same COCO image")
    out = {p: [] for p in paths}
    for split in ("train2014", "val2014"):
        with open(os.path.join(D.CAPTION_DIR, f"captions_{split}.json")) as f:
            d = json.load(f)
        for a in d["annotations"]:
            k = (split, int(a["image_id"]))
            if k in want:
                out[want[k]].append(a["caption"])
        del d
    return out


def caption_sets(paths, caps, lex_dir=SRD):
    """sr_axes.caption_axes for k = 2 (A, L) and k = 1 (A1, L1) from one pass over the captions (identical per-caption matching)."""
    act, uni, bi = AX.load_lexicons(lex_dir)
    res = {"A": [], "L": [], "A1": [], "L1": []}
    for p in paths:
        per_a, per_l = [], []
        for c in caps[p]:
            tk = TX.tokens(c)
            per_a.append(TX.match_action(tk, act)); per_l.append(TX.match_place(tk, uni, bi))
        res["A"].append(TX.consensus(per_a, 2)); res["L"].append(TX.consensus(per_l, 2))
        res["A1"].append(TX.consensus(per_a, 1)); res["L1"].append(TX.consensus(per_l, 1))
    return res, sorted(act), sorted(uni | bi)


def build_axes(pop, lex_dir=SRD):
    """sr_axes.build_axes on the population table (query rows, then gallery rows). Returns (axes, coverage record)."""
    paths = pop.q_paths + pop.g_paths
    lab = np.concatenate([pop.q_lab, pop.g_lab])
    axes, cov = {}, {}
    if pop.ds == "coco":
        names = D.coco_category_names_alphabetical()
        if lab.shape[1] != 80:
            raise PopulationError(f"COCO labels have {lab.shape[1]} columns")
        axes["O"] = {"M": lab.astype(bool), "vocab": names, "provisional": False}
        keep = [i for i, n in enumerate(names) if n != "person"]
        axes["O-p"] = {"M": lab[:, keep].astype(bool), "vocab": [names[i] for i in keep], "provisional": False}
        caps = coco_captions_cov(paths)
        sets, av, lv = caption_sets(paths, caps, lex_dir)
        for n, voc in (("A", av), ("L", lv), ("A1", av), ("L1", lv)):
            axes[n] = {"M": AX._to_matrix(sets[n], voc), "vocab": voc, "provisional": False}
        nc = np.array([len(caps[p]) for p in paths])
        for side, sl in (("query", slice(0, pop.nq)), ("gallery", slice(pop.nq, None))):
            c = nc[sl]
            cov[side] = {"rows": int(len(c)), "rows_0_captions": int((c == 0).sum()), "rows_lt5_captions": int((c < 5).sum()),
                         "caption_count_hist": {int(k): int(v) for k, v in zip(*np.unique(c, return_counts=True))},
                         **{f"rows_without_{n}": int((~axes[n]["M"][sl].any(1)).sum()) for n in ("O", "O-p", "A", "L", "A1", "L1")}}
    else:
        cols = D.NUS_COLUMNS if pop.ds == "nus" else D.FLICKR_COLUMNS
        if lab.shape[1] != len(cols):
            raise PopulationError(f"{pop.ds} labels have {lab.shape[1]} columns, expected {len(cols)}")
        for g, members in D.GROUPS[pop.ds].items():
            axes[g] = {"M": lab[:, [cols.index(m) for m in members]].astype(bool), "vocab": members, "provisional": pop.ds in AX.PROVISIONAL}
        for side, sl in (("query", slice(0, pop.nq)), ("gallery", slice(pop.nq, None))):
            cov[side] = {"rows": int(lab[sl].shape[0]), "rows_without_any_label": int((lab[sl].sum(1) == 0).sum()),
                         **{f"rows_without_{g}": int((~axes[g]["M"][sl].any(1)).sum()) for g in D.GROUPS[pop.ds]}}
    axes["_paths"], axes["_labels"] = paths, lab
    return axes, cov


# ------------------------------------------------------------------------------------------------ SR A layer + graded (chunked)
def a_layer(ds, axes, nq, q_dna, g_dna, chunk=64):
    """sr_score.score_model's A layer and graded block, per query chunk, with sr_score's own per-query calls."""
    ng = len(axes["_paths"]) - nq
    gi = np.arange(nq, nq + ng)
    names = A_AXES[ds]; gnames = AX.GRADED_AXES[ds]
    perq = {n: None for n in names}; jsum = {n: 0 for n in names}; noj = {n: 0 for n in names}
    nd = {k: [] for k in NDCG_KS}; ndc = {k: [] for k in NDCG_KS}; gjsum = 0; hist = {}
    for s in range(0, nq, chunk):
        qc = np.arange(s, min(s + chunk, nq))
        d = SM.hamming(q_dna[s:s + len(qc)], g_dna)
        for n in names:
            share, judged = AX.share_judged(axes[n], qc, gi)
            pq = S.per_query_binary(d, share, judged)
            perq[n] = pq if perq[n] is None else {k: perq[n][k] + v for k, v in pq.items()}
            jsum[n] += int(judged.sum()); noj[n] += int((judged.sum(1) == 0).sum())
        gain, gj, cnt = AX.graded_gain(axes, gnames, qc, gi)
        for i in range(len(qc)):
            for k in NDCG_KS:
                nd[k].append(SM.tie_ndcg_at_k(d[i], gain[i], gj[i], K=k)[0])
                ndc[k].append(SM.chance_ndcg_at_k(gain[i], gj[i], K=k)[0])
        gjsum += int(gj.sum())
        for c, v in zip(*np.unique(cnt, return_counts=True)):
            hist[int(c)] = hist.get(int(c), 0) + int(v)
    out = {"A": {}, "coverage": {}}; store = {}
    for n in names:
        out["coverage"][n] = AX.coverage(axes[n], np.arange(nq))
        out["coverage"][n]["judged_exclusion_rate_mean"] = float(1.0 - jsum[n] / (nq * ng))
        out["coverage"][n]["queries_without_judged_gallery"] = int(noj[n])
        out["A"][n] = S.summarise(perq[n]); out["A"][n]["provisional"] = bool(axes[n].get("provisional", False))
        out["A"][n]["status"] = STATUS[ds][n]
        store[f"A/{n}/ap"] = perq[n]["ap"]
    out["A"]["graded"] = {**{f"ndcg{k}": SM.macro(nd[k])[0] for k in NDCG_KS}, **{f"ndcg{k}_n": SM.macro(nd[k])[1] for k in NDCG_KS},
                          **{f"ndcg{k}_chance": SM.macro(ndc[k])[0] for k in NDCG_KS}, "axes": gnames,
                          "name": "mean similarity of the observed axes", "judged_exclusion_rate_mean": float(1.0 - gjsum / (nq * ng)),
                          "observed_axis_count_distribution": dict(sorted(hist.items())),
                          "status": "not established (provisional)" if ds in AX.PROVISIONAL else "valid"}
    for k in NDCG_KS:
        store[f"A/graded/ndcg{k}"] = nd[k]
    return out, store


# ------------------------------------------------------------------------------------------------ own-slot pairs (grouped by code)
def shared_pairs(Mq, Mg, kq, kg, block=2048):
    """#{(q, g): kq[q] == kg[g] and M_q . M_g > 0}, counted over unique (key, element pattern) rows with multiplicities."""
    Mq, Mg = np.asarray(Mq, bool), np.asarray(Mg, bool)
    oq, og = Mq.any(1), Mg.any(1)
    kq, kg = np.asarray(kq)[oq], np.asarray(kg)[og]
    Mq, Mg = Mq[oq], Mg[og]
    total = 0
    for c in np.intersect1d(np.unique(kq), np.unique(kg)):
        Uq, wq = np.unique(Mq[kq == c], axis=0, return_counts=True)
        Ug, wg = np.unique(Mg[kg == c], axis=0, return_counts=True)
        Gt = Ug.astype(np.float32).T; wg = wg.astype(np.int64)
        for s in range(0, len(Uq), block):
            hit = (Uq[s:s + block].astype(np.float32) @ Gt) > 0
            total += int(hit.astype(np.int64) @ wg @ wq[s:s + block].astype(np.int64))
    return total


def pair_block(Mq, Mg, cq, cg):
    """sr_metrics.pair_metrics(equal = (cq == cg), share, judged) without the [nq, ng] matrices."""
    Mq, Mg, cq, cg = np.asarray(Mq, bool), np.asarray(Mg, bool), np.asarray(cq), np.asarray(cg)
    oq, og = Mq.any(1), Mg.any(1)
    J = int(oq.sum()) * int(og.sum())
    Sh = shared_pairs(Mq, Mg, np.zeros(len(Mq), np.int64), np.zeros(len(Mg), np.int64))
    E = sum(int((oq & (cq == c)).sum()) * int((og & (cg == c)).sum()) for c in np.intersect1d(np.unique(cq), np.unique(cg)))
    TP = shared_pairs(Mq, Mg, cq, cg)
    recall, sup_r = SM._ratio(TP, Sh)
    precision, sup_p = SM._ratio(TP, E)
    base, sup_b = SM._ratio(Sh, J)
    lift = (precision / base) if (precision is not None and base not in (None, 0.0)) else None
    blk = {"recall": recall, "recall_support": sup_r, "precision": precision, "precision_support": sup_p,
           "base_rate": base, "base_support": sup_b, "lift": lift}
    return blk, {"S": Sh, "E": E, "J": J, "TP": TP}


def own_slot_pairs(ds, axes, nq, q_dna, g_dna):
    out = {}
    for m, n in OWN[ds]:
        cq, cg = S.codon_id(q_dna.reshape(-1, SLOTS, 3)[:, m]), S.codon_id(g_dna.reshape(-1, SLOTS, 3)[:, m])
        blk, cnt = pair_block(axes[n]["M"][:nq], axes[n]["M"][nq:], cq, cg)
        pm = TT.pair_metrics(blk)                                   # tcsr definitions; its integer recovery must give the exact counts
        if pm["counts"] != {**cnt, "FP": cnt["E"] - cnt["TP"]}:
            raise RuntimeError(f"tcsr pair_metrics recovered {pm['counts']} != exact {cnt}")
        out[f"slot{m}/{n}"] = {**blk, "E1": pm["E1"], "U1": pm["U1"], "precision_tcsr": pm["precision"], "lift_tcsr": pm["lift"],
                               "counts": pm["counts"], "status": STATUS[ds][n]}
    return out


# ------------------------------------------------------------------------------------------------ CS (COCO)
def cs_model(emb_M, keep_q, keep_g, q_dna, g_dna, chunk=256, oracle=False):
    """Stage CS rows on the kept rows: s = m_q . m_g; tie-aware s@k (cs_score.s_at_k) per query chunk; s_rand = mean s over the gallery."""
    Mq, Mg = emb_M[0][keep_q], emb_M[1][keep_g]
    qd, gd = (None, None) if oracle else (q_dna[keep_q], g_dna[keep_g])
    per = {k: [] for k in CS_KS}; sr = []; d0 = []; d10 = []
    for s in range(0, len(Mq), chunk):
        Sx = Mq[s:s + chunk] @ Mg.T
        Dx = -Sx if oracle else CSS.hamming(qd[s:s + chunk], gd)
        for k in CS_KS:
            per[k].append(CSS.s_at_k(Dx, Sx, k))
        sr.append(Sx.mean(1))
        if not oracle:
            d0.append((Dx == 0).sum(1)); d10.append(np.partition(Dx, 9, axis=1)[:, 9])
    per = {k: np.concatenate(v) for k, v in per.items()}; sr = np.concatenate(sr)
    r = {**{f"s@{k}": float(per[k].mean()) for k in CS_KS}, "s@10-s_rand": float((per[10] - sr).mean()), "s_rand": float(sr.mean()),
         "n_query": int(len(Mq)), "n_gallery": int(len(Mg))}
    if not oracle:
        d0, d10 = np.concatenate(d0), np.concatenate(d10)
        r["tie"] = {"share_q_ge10_at_d0": float((d0 >= 10).mean()), "median_d0_group": float(np.median(d0)), "mean_d0_group": float(d0.mean()),
                    "median_d_rank10": float(np.median(d10)), "distinct_gallery_codes_rate": float(len(np.unique(gd, axis=0)) / len(gd))}
    return r, per[10], sr


def keep_rows(n_caps, nq):
    """CS coverage rule: a row (query or gallery) with 0 captions is removed for every model."""
    n_caps = np.asarray(n_caps)
    return n_caps[:nq] >= 1, n_caps[nq:] >= 1


def g3_pairs(nq, ng):
    """cs_score's G3 sample: 50 (query, gallery) pairs from default_rng(3), drawn as cs_score draws them (i in nq, then j in ng)."""
    rng = np.random.default_rng(3)
    return np.array([(int(rng.integers(nq)), int(rng.integers(ng))) for _ in range(50)], dtype=np.int64)


def g3_check(emb, nq, ng):
    """Stage CS gate G3: for the 50 pairs, m_q . m_g equals the explicit mean of the pairwise caption cosines (<= 1e-5). Works on the
    Stage CS file (every caption vector) and on rot_embed files (caption vectors of the sampled rows only, g3_* keys)."""
    M = emb["mean_emb"].astype(np.float64)
    if "g3_caption_emb" in emb.files:
        ce, own = emb["g3_caption_emb"].astype(np.float64), emb["g3_owner"]
    else:
        ce, own = emb["caption_emb"].astype(np.float64), emb["owner"]
    err, n = 0.0, 0
    for i, j in g3_pairs(nq, ng):
        a, b = ce[own == i], ce[own == nq + j]
        if len(a) and len(b):
            err = max(err, abs((a @ b.T).mean() - M[i] @ M[nq + j])); n += 1
    return {"pairs": n, "max_err": err, "pass": bool(n >= 1 and err <= 1e-5)}


# ------------------------------------------------------------------------------------------------ CLI
def population_of(a):
    return official_population(a.ds, a.released) if a.pop == "official" else validation_population(a.ds, a.ref)


def tool_shas():
    fs = [os.path.abspath(__file__), S.__file__, AX.__file__, SM.__file__, D.__file__, TX.__file__, CSS.__file__, TT.__file__,
          os.path.join(RAD, "slot_aware_projection.py"), os.path.join(SRD, "lexicon_action.txt"), os.path.join(SRD, "lexicon_place.txt")]
    return {os.path.realpath(f): sha(f) for f in fs}


def cmd_sr(a):
    t0 = time.time(); pop = population_of(a)
    axes, cov = build_axes(pop)
    rec = {"mode": "sr", "population": pop.record(), "coverage_rows": cov, "tools": tool_shas(), "gf_policy": GLOBAL_FIRST_POLICY,
           "axis_status": STATUS[a.ds], "own_slot": [f"slot{m}/{n}" for m, n in OWN[a.ds]], "models": {}}
    store = {}
    for nm, spec in (x.split("=", 1) for x in a.model):
        try:
            c = load_codes(pop, spec, nm)
        except (PopulationError, OSError, KeyError) as ex:   # an input that does not match the population is UNAVAILABLE (recorded, no workaround)
            rec["models"][nm] = {"status": "unavailable", "reason": f"{type(ex).__name__}: {ex}"[:500], "codes": {"input": spec}}; continue
        r, st = a_layer(a.ds, axes, pop.nq, c["q_dna"], c["g_dna"], a.chunk)
        r["pairs"] = own_slot_pairs(a.ds, axes, pop.nq, c["q_dna"], c["g_dna"])
        r["codes"] = {k: v for k, v in c.items() if not k.endswith("_dna")}; r["status"] = "scored"
        rec["models"][nm] = r
        store.update({f"{nm}::{k}": np.asarray([np.nan if x is None else x for x in v], np.float64) for k, v in st.items()})
        print(f"[rot_interp sr] {a.ds} {nm} done {time.time() - t0:.0f}s", flush=True)
    rec["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "x") as f:
        json.dump(rec, f, indent=1)
    with open(os.path.splitext(a.out)[0] + "_perquery.npz", "xb") as f:
        np.savez(f, **store)
    return 0


def cmd_cs(a):
    t0 = time.time(); a.ds = "coco"; pop = population_of(a)
    emb = np.load(a.emb)
    if list(emb["paths"]) != pop.q_paths + pop.g_paths:
        raise PopulationError("embedding rows differ from the population (query paths + gallery paths, in order)")
    keep_q, keep_g = keep_rows(emb["n_caps"], pop.nq)
    M = emb["mean_emb"].astype(np.float64); EM = (M[:pop.nq], M[pop.nq:])
    rec = {"mode": "cs", "population": pop.record(), "emb": {"path": a.emb, "sha256": sha(a.emb)}, "tools": tool_shas(),
           "coverage": {"query_rows_0_captions": int((~keep_q).sum()), "gallery_rows_0_captions": int((~keep_g).sum()),
                        "rule": "rows with 0 captions are removed from both sides for every model"},
           "G3": g3_check(emb, pop.nq, pop.ng), "models": {}}
    excl = ((~keep_q).sum() + (~keep_g).sum()) / (pop.nq + pop.ng)
    rec["coverage"]["excluded_share"] = float(excl)
    rec["established"] = bool(rec["G3"]["pass"] and excl <= 0.01)    # > 1 % rows without captions -> CS reported as not established
    store = {}
    for nm, spec in (x.split("=", 1) for x in a.model):
        try:
            c = load_codes(pop, spec, nm)
        except (PopulationError, OSError, KeyError) as ex:
            rec["models"][nm] = {"status": "unavailable", "reason": f"{type(ex).__name__}: {ex}"[:500], "codes": {"input": spec}}; continue
        r, p10, sr = cs_model(EM, keep_q, keep_g, c["q_dna"], c["g_dna"], a.chunk)
        r["codes"] = {"input": spec}; r["status"] = "scored"; rec["models"][nm] = r; store[f"{nm}::s@10"] = p10; store["s_rand"] = sr
        print(f"[rot_interp cs] {nm} done {time.time() - t0:.0f}s", flush=True)
    if a.oracle:
        rec["oracle"] = cs_model(EM, keep_q, keep_g, None, None, a.chunk, oracle=True)[0]
    rec["seconds"] = round(time.time() - t0, 1)
    with open(a.out, "x") as f:
        json.dump(rec, f, indent=1)
    with open(os.path.splitext(a.out)[0] + "_perquery.npz", "xb") as f:
        np.savez(f, **store)
    return 0 if rec["G3"]["pass"] else 2                              # a G3 failure is a tool failure (rc 2); coverage is reported


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sr", "cs")); ap.add_argument("--ds", choices=("coco", "nus", "flickr"))
    ap.add_argument("--pop", required=True, choices=("validation", "official")); ap.add_argument("--ref")
    ap.add_argument("--released", action="store_true"); ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--emb"); ap.add_argument("--out", required=True); ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--oracle", action="store_true")
    a = ap.parse_args(argv)
    if a.pop == "validation" and not a.ref:
        ap.error("--pop validation needs --ref")
    if a.mode == "sr" and not a.ds:
        ap.error("sr needs --ds")
    if a.pop == "validation":
        forbid_official_lists()
    return cmd_sr(a) if a.mode == "sr" else cmd_cs(a)


if __name__ == "__main__":
    sys.exit(main())
