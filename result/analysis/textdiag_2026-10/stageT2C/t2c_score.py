"""T2C scoring (PREREGISTRATION_T2C.md sections 4 and 6). CPU, no model. One manifest entry: reads the t2c_extract npz / json, the SR
attempt-2 codes (population, final K1 codes) and the stored SR attempt-2 score json; projects every rule's raw codes with BIOG global-first
(stageMAQ.maq_score.project_all -> slot_aware_projection.batch_global_first) on both sides; scores every rule.

Metrics per rule (validation queries x opt_train gallery):
  A layer  axis AP@R (R 5000, tie-aware, sr_score.per_query_binary on the whole 15-nt nucleotide Hamming distance).
  label    mAP@R, two DIFFERENT metrics: 'legacy' = evaluation_siglip2._ap_at_r on a stable sort in gallery order (sum of precision at the
           relevant hits inside the top R / number of relevant items FOUND inside the top R; 0 when none) and 'tie' = expected numerator over
           every ordering inside each distance tie / min(total relevant, R), queries with no relevant item excluded. Relevance = Jaccard > 0.
  B layer  own-slot AP@R (slot codon Hamming) and own - mean(other three local slots) advantage, per query.
  pairs    own slot, exact (same codon) and near (own-slot 3-nt Hamming <= 1): E1 = P(hit | share), U1 = P(hit | judged & not share),
           precision = P(share | hit); per-query counts pooled; bootstrap resamples queries.
Comparisons W - K1, E - K1, W - R (R = mean of the three draws): paired query bootstrap 1,000, seed 0, uncorrected.
Gates (any False -> exit 1, the record still written with pass False and no metric blocks): manifest / extract / SR identities; extract
gates all True; population and order (sr_score.check_same_population) and query + gallery labels; BIOG(K1 raw) = SR q_dna / g_dna = the
wrapper final; K1 A-layer AP, K1 own / other slot B AP and K1 exact pair counts = the stored SR attempt-2 score json; K1 legacy mAP@R = the
V4 stored value (<= 1e-9); every source imported by the extraction and by this process is pinned in PINS_T2C.txt with the same sha.
Usage: t2c_score.py --manifest M --manifest_sha SHA --entry E --extract X.npz --pins PINS_T2C.txt --out OUT.json [--workers 8]
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
SR = os.path.join(TD, "stageSR")
MAQ = os.path.join(TD, "stageMAQ")
HERE = os.path.dirname(os.path.abspath(__file__))
OWN = {"coco": {"O": 1, "O-p": 1, "A": 3, "L": 4}, "nus": {"object": 1, "scene": 4}, "flickr": {"object": 1, "scene": 4}}
N_BOOT, BOOT_SEED = 1000, 0
LEGACY_TOL = 1e-9
AP_TOL = 1e-12
COMPARISONS = (("W", "K1"), ("E", "K1"), ("W", "R"))
PAIR_KEYS = ("tp", "hu", "sh", "un", "j")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pair_counts(hit, share, judged):
    """Per-query counts (bool [Nq, Ng] inputs): tp hit&share, hu hit&judged&~share, sh share, un judged&~share, j judged."""
    hit, share, judged = (np.asarray(x, dtype=bool) for x in (hit, share, judged))
    share = share & judged
    return {"tp": (hit & share).sum(1), "hu": (hit & judged & ~share).sum(1), "sh": share.sum(1),
            "un": (judged & ~share).sum(1), "j": judged.sum(1)}


def stats_from(c):
    E = c["tp"] / c["sh"] if c["sh"] > 0 else None
    U = c["hu"] / c["un"] if c["un"] > 0 else None
    h = c["tp"] + c["hu"]
    P = c["tp"] / h if h > 0 else None
    return {"E1": E, "U1": U, "precision": P}


def sums(per, ix=None):
    return {k: float(per[k].sum() if ix is None else per[k][ix].sum()) for k in PAIR_KEYS}


def mean_counts(pers):
    return {k: np.mean([p[k] for p in pers], axis=0) for k in PAIR_KEYS}


def boot_pair_delta(pa, pb, boot_idx):
    """pa / pb per-query count dicts on the same queries -> {stat: diff, lo, hi, n_boot_valid} for (stats(pa) - stats(pb))."""
    sa, sb = stats_from(sums(pa)), stats_from(sums(pb))
    ba = {k: pa[k][boot_idx].sum(1) for k in PAIR_KEYS}
    bb = {k: pb[k][boot_idx].sum(1) for k in PAIR_KEYS}
    out = {}
    for st in ("E1", "U1", "precision"):
        vals = []
        for b in range(boot_idx.shape[0]):
            xa = stats_from({k: ba[k][b] for k in PAIR_KEYS})[st]
            xb = stats_from({k: bb[k][b] for k in PAIR_KEYS})[st]
            if xa is not None and xb is not None:
                vals.append(xa - xb)
        v = np.asarray(vals)
        d0 = (sa[st] - sb[st]) if (sa[st] is not None and sb[st] is not None) else None
        out[st] = {"diff": d0, "lo": float(np.quantile(v, .025)) if len(v) else None,
                   "hi": float(np.quantile(v, .975)) if len(v) else None, "n_boot_valid": int(len(v))}
    return out


def label_map(SM, dist, q_lab, g_lab, R):
    rel = SM.legacy_label_relevance(q_lab, g_lab)
    leg = [SM.legacy_ap_at_r(dist[i], rel[i], R) for i in range(dist.shape[0])]
    tie = [SM.tie_ap_at_r(dist[i], rel[i], None, R=R)[0] for i in range(dist.shape[0])]
    tv = [x for x in tie if x is not None]
    return {"legacy_mAP_at_R": float(np.mean(leg)), "tie_mAP_at_R": float(np.mean(tv)) if tv else None, "tie_n_query": len(tv),
            "R": R, "n_query": int(dist.shape[0])}, leg, tie


def pooled_perq(lists):
    """Per-query mean over draws; None where any draw is None."""
    return [None if any(l[i] is None for l in lists) else float(np.mean([l[i] for l in lists])) for i in range(len(lists[0]))]


def adv_perq(own, other):
    return [None if (a is None or b is None) else a - b for a, b in zip(own, other)]


def score_rule(SM, SS, ds, names, masks, qf, gf, q_lab, g_lab):
    """qf / gf final codes [N, 15] -> (summary, per-query store, pair counts {axis: {"exact", "near"}})."""
    d_full = SM.hamming(qf, gf)
    A, perq = {}, {}
    for n in names:
        share, judged = masks[n]
        pq = SS.per_query_binary(d_full, share, judged)
        A[n] = {"ap": SM.macro(pq["ap"])[0], "ap_n": SM.macro(pq["ap"])[1]}
        perq[f"A/{n}"] = pq["ap"]
    lab, leg, tie = label_map(SM, d_full, q_lab, g_lab, SS.R_CUT)
    qs, gs = qf.reshape(-1, 5, 3), gf.reshape(-1, 5, 3)
    B, pairs, slot_ap = {}, {}, {}
    for ax, m in OWN[ds].items():
        share, judged = masks[ax]
        aps = {}
        for k in range(1, 5):
            aps[k] = SS.per_query_binary(SM.hamming(qs[:, k, :], gs[:, k, :]), share, judged)["ap"]
            slot_ap[f"slot{k}/{ax}"] = SM.macro(aps[k])[0]
        other = [None if any(aps[k][i] is None for k in range(1, 5) if k != m) else
                 float(np.mean([aps[k][i] for k in range(1, 5) if k != m])) for i in range(len(aps[m]))]
        adv = adv_perq(aps[m], other)
        B[ax] = {"own_slot": m, "own_ap": SM.macro(aps[m])[0], "other_ap": SM.macro(other)[0], "advantage": SM.macro(adv)[0]}
        perq[f"B/{ax}/own"], perq[f"B/{ax}/adv"] = aps[m], adv
        hd = SM.hamming(qs[:, m, :], gs[:, m, :])
        pairs[ax] = {"exact": pair_counts(hd == 0, share, judged), "near": pair_counts(hd <= 1, share, judged)}
    summary = {"A": A, "label": lab, "B": B, "slot_ap": slot_ap,
               "pairs": {ax: {v: {**stats_from(sums(pc[v])), "counts": {k: int(x) for k, x in sums(pc[v]).items()}}
                              for v in ("exact", "near")} for ax, pc in pairs.items()},
               "gallery_unique_ratio": float(len({tuple(r) for r in np.asarray(gf).tolist()}) / len(gf))}
    perq["label/legacy"], perq["label/tie"] = leg, tie
    return summary, perq, pairs


def mechanism(R, ex, finals):
    out = {}
    for s in ("q", "g"):
        k1 = ex[f"{s}_raw_K1"].reshape(-1, 5, 3)[:, 1:]
        c1, c2, w1 = ex[f"{s}_c1"], ex[f"{s}_c2"], ex[f"{s}_w1"]
        rec = {}
        for r in ("W", "E"):
            mix = ex[f"{s}_raw_{r}"].reshape(-1, 5, 3)[:, 1:]
            ch = (mix != k1).any(-1)                                            # [N, 4]
            btw = np.stack([R.between(mix[:, j], c1[:, j], c2[:, j]) for j in range(4)], axis=1)
            rec[r] = {"changed_fraction_per_slot": ch.mean(0).tolist(),
                      "between_fraction_of_changed_per_slot": [float(btw[:, j][ch[:, j]].mean()) if ch[:, j].any() else None for j in range(4)]}
        bins = R.w1_bin(w1)
        mixW = ex[f"{s}_raw_W"].reshape(-1, 5, 3)[:, 1:]
        chW = (mixW != k1).any(-1)
        rec["W_changed_by_w1_bin"] = {f"[{R.W1_BIN_EDGES[b]:.1f},{R.W1_BIN_EDGES[b + 1]:.1f}{']' if b == len(R.W1_BIN_EDGES) - 2 else ')'}":
                                      {"n": int((bins == b).sum()), "changed": float(chW[bins == b].mean()) if (bins == b).any() else None}
                                      for b in range(len(R.W1_BIN_EDGES) - 1)}
        rec["mean_w1_per_slot"] = w1.mean(0).tolist()
        rec["biog_changed_row_fraction"] = {r: float((finals[s][r] != ex[f"{s}_raw_{r}"]).any(1).mean()) for r in R.RULES}
        out[s] = rec
    return out


def pins_map(path):
    rec = {}
    for line in open(path):
        if line.strip():
            h, p = line.rstrip("\n").split("  ", 1)
            rec[os.path.realpath(os.path.join(os.path.dirname(path), p)) if not os.path.isabs(p) else os.path.realpath(p)] = h
    return rec


def unpinned(imported, pins):
    return sorted(p for p, h in imported.items() if pins.get(os.path.realpath(p)) != h)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--manifest", "--manifest_sha", "--entry", "--extract", "--pins", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[t2c-score] {a.out} exists; refusing")
        return 2
    sys.path.insert(0, SR)
    sys.path.insert(0, MAQ)
    sys.path.insert(0, HERE)
    import sr_axes as AX
    import sr_data as D
    import sr_metrics as SM
    import sr_score as SS
    import sr_codes as SC
    import maq_score as MQ
    import t2c_rules as R
    sys.path.insert(0, os.path.join(TD, "stageRA"))
    import slot_aware_projection  # noqa: F401  (imported here so the projection closure is traced and pin-checked)
    gates = {}
    gates["manifest sha"] = sha(a.manifest) == a.manifest_sha
    if a.entry.startswith("_"):
        raise SystemExit("[t2c-score] not an entry name")
    e = json.load(open(a.manifest))[a.entry]
    ds, model_name = e["dataset"], e["stored_model"]
    side = json.load(open(os.path.splitext(a.extract)[0] + ".json"))
    gates["extract gates all True"] = bool(side.get("gates")) and all(v is True for v in side["gates"].values())
    gates["extract entry / checkpoint / SR codes / manifest = this entry"] = (
        side.get("entry") == a.entry and side.get("checkpoint_sha256") == e["checkpoint_sha256"]
        and side.get("sr_codes_sha256") == e["sr_codes_sha256"] and side.get("manifest_sha256") == a.manifest_sha)
    gates["extract npz sha = sidecar"] = sha(a.extract) == side.get("npz_sha256")
    gates["SR codes sha"] = sha(e["sr_codes"]) == e["sr_codes_sha256"]
    gates["stored score sha"] = sha(e["sr_score"]) == e["sr_score_sha256"]
    pins = pins_map(a.pins)
    up_x = unpinned(side.get("imported_sources", {}), pins)
    gates["extraction imported sources all pinned with the same sha"] = bool(side.get("imported_sources")) and not up_x
    own_imports = SC.imported_sources()                                    # every module this scorer imports is imported above
    up_s = unpinned(own_imports, pins)
    gates["scorer imported sources all pinned with the same sha"] = not up_s
    out = {"entry": a.entry, "base": e["base"], "dataset": ds, "stored_model": model_name, "gates": gates, "pass": False,
           "stage_reached": "identities", "unpinned_imports": {"extraction": up_x, "scorer": up_s},
           "rules": list(R.RULES), "own_axes": OWN[ds], "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED, "unit": "query row"},
           "ap_definitions": {"legacy": "stable sort in gallery order; sum of precision at relevant hits in top R / relevant FOUND in top R; 0 if none",
                              "tie": "expected numerator over tie orderings / min(total relevant, R); queries with no relevant item excluded"},
           "rules_by_name": None, "comparisons": None, "mechanism": None,
           "t2c_score_sha256": sha(os.path.abspath(__file__)), "imported_sources": own_imports,
           "descriptive": "exploratory what-if on top-1-trained checkpoints; uncorrected intervals; not an adoption gate"}

    def finish():
        ok = all(v is True for v in gates.values())
        out["pass"] = ok
        out["gates"] = gates
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1, default=lambda o: None if o is None else float(o))
        print(json.dumps({"entry": a.entry, "pass": ok, "stage_reached": out["stage_reached"],
                          "failed": [k for k, v in gates.items() if v is not True]}))
        return 0 if ok else 1

    ex, ref = dict(np.load(a.extract)), dict(np.load(e["sr_codes"]))
    out["inputs"] = {"extract": [os.path.abspath(a.extract), sha(a.extract)], "sr_codes": [e["sr_codes"], e["sr_codes_sha256"]],
                     "sr_score": [e["sr_score"], e["sr_score_sha256"]], "manifest": [os.path.abspath(a.manifest), a.manifest_sha]}
    stored = json.load(open(e["sr_score"]))["models"][model_name]
    axes = AX.build_axes(ds)
    root = D.DS_ROOT[ds]
    pop = {k: ex[k] for k in SS.POP_KEYS}
    SS.check_same_population({"sr_attempt2": ref, "t2c": pop}, axes["_paths"], root)      # raises on any population / order difference
    gates["population and order = SR attempt-2"] = True
    q, g = SS.check_internal(ref, axes["_paths"], root)
    out["n_query"], out["n_gallery"] = int(len(q)), int(len(g))
    gates["query labels = annotation"] = bool(np.array_equal(ex["q_labels"].astype(np.int8), axes["_labels"][q]))
    gates["gallery labels = annotation"] = bool(np.array_equal(ex["g_labels"].astype(np.int8), axes["_labels"][g]))
    # BIOG of every rule, both sides
    packed = {s: {r: MQ.pack(ex[f"{s}_raw_{r}"].astype(np.int64)) for r in R.RULES} for s in ("q", "g")}
    allp = np.concatenate([v for d in packed.values() for v in d.values()])
    u, pu = MQ.project_all(allp, a.workers)
    finals = {s: {r: MQ.unpack(pu[np.searchsorted(u, packed[s][r])]).astype(np.int8) for r in R.RULES} for s in ("q", "g")}
    for s in ("q", "g"):
        gates[f"{s} BIOG(K1 raw) = SR {s}_dna"] = bool(np.array_equal(finals[s]["K1"], ref[f"{s}_dna"].astype(np.int8)))
        gates[f"{s} BIOG(K1 raw) = wrapper final"] = bool(np.array_equal(finals[s]["K1"], ex[f"{s}_wrapper_final"].astype(np.int8)))
    if not all(v is True for v in gates.values()):
        return finish()
    out["stage_reached"] = "K1"
    names = [n for n in axes if not n.startswith("_")]
    masks = {n: AX.share_judged(axes[n], q, g) for n in names}
    res, perq, pcs = {}, {}, {}
    res["K1"], perq["K1"], pcs["K1"] = score_rule(SM, SS, ds, names, masks, finals["q"]["K1"], finals["g"]["K1"], ex["q_labels"], ex["g_labels"])
    k1 = res["K1"]
    for n in names:
        gates[f"K1 A {n} AP = stored"] = abs(k1["A"][n]["ap"] - stored["A"][n]["ap"]) <= AP_TOL
    for key, v in k1["slot_ap"].items():
        gates[f"K1 B {key} AP = stored"] = abs(v - stored["B"][key]["ap"]) <= AP_TOL
    for ax, m in OWN[ds].items():
        c = k1["pairs"][ax]["exact"]["counts"]
        sp = stored["pairs"][f"slot{m}/{ax}"]
        gates[f"K1 exact pair counts slot{m}/{ax} = stored"] = (
            c["sh"] == sp["recall_support"] and c["tp"] + c["hu"] == sp["precision_support"] and c["j"] == sp["base_support"]
            and c["tp"] == int(round(sp["recall"] * sp["recall_support"])))
    gates["K1 legacy mAP@R = V4 stored"] = abs(k1["label"]["legacy_mAP_at_R"] - e["legacy_mAP_at_R"]) <= LEGACY_TOL
    if not all(v is True for v in gates.values()):
        return finish()
    out["stage_reached"] = "all rules"
    for r in R.RULES[1:]:
        res[r], perq[r], pcs[r] = score_rule(SM, SS, ds, names, masks, finals["q"][r], finals["g"][r], ex["q_labels"], ex["g_labels"])
    # R pooled (mean of the three draws)
    perq["R"] = {k: pooled_perq([perq[d][k] for d in R.RANDOM_RULES]) for k in perq["K1"]}
    pcs["R"] = {ax: {v: mean_counts([pcs[d][ax][v] for d in R.RANDOM_RULES]) for v in ("exact", "near")} for ax in OWN[ds]}
    Nq = len(q)
    boot_idx = np.random.default_rng(BOOT_SEED).integers(0, Nq, size=(N_BOOT, Nq))
    comp = {}
    for x, y in COMPARISONS:
        c = {"A": {n: SM.paired_bootstrap(perq[x][f"A/{n}"], perq[y][f"A/{n}"], n_boot=N_BOOT, seed=BOOT_SEED) for n in names},
             "label_legacy_point_diff": (res[x]["label"]["legacy_mAP_at_R"] -
                                         (res[y]["label"]["legacy_mAP_at_R"] if y != "R" else
                                          float(np.mean([res[d]["label"]["legacy_mAP_at_R"] for d in R.RANDOM_RULES])))),
             "label_legacy": SM.paired_bootstrap(perq[x]["label/legacy"], perq[y]["label/legacy"], n_boot=N_BOOT, seed=BOOT_SEED),
             "label_tie": SM.paired_bootstrap(perq[x]["label/tie"], perq[y]["label/tie"], n_boot=N_BOOT, seed=BOOT_SEED),
             "B_own": {ax: SM.paired_bootstrap(perq[x][f"B/{ax}/own"], perq[y][f"B/{ax}/own"], n_boot=N_BOOT, seed=BOOT_SEED) for ax in OWN[ds]},
             "B_advantage": {ax: SM.paired_bootstrap(perq[x][f"B/{ax}/adv"], perq[y][f"B/{ax}/adv"], n_boot=N_BOOT, seed=BOOT_SEED)
                             for ax in OWN[ds]},
             "pairs": {ax: {v: boot_pair_delta(pcs[x][ax][v], pcs[y][ax][v], boot_idx) for v in ("exact", "near")} for ax in OWN[ds]}}
        comp[f"{x}-{y}"] = c
    out["rules_by_name"], out["comparisons"], out["mechanism"] = res, comp, mechanism(R, ex, finals)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
