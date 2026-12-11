"""NF scorer (NUS-WIDE / Flickr25k, seed 42): our final-BIOG DNA codes and the NF baseline extractions, scored in DNA space
on the same SR population (validation queries / opt_train gallery). Closes the SRB-DNA supervision gaps (2026-11-29 reviews):
cross-input population/order check (sr_score.check_same_population) and query + gallery label alignment for EVERY input;
expected sha256 for every input (ours from their sidecars, baselines from the extraction sidecars linked to the manifest);
an independent-implementation cross-check of every legacy mAP@R; dependency PIN + import trace in the output.

Baseline codes (from stored native bits, z >= 0 -> 1): bits = native 30-bit bit Hamming (labelled CONTROL column only);
pack = consecutive bit pairs -> 15 bases, nucleotide Hamming (paper Phase-4 rule); packbio = pack +
dna_utils.batch_project_to_valid (dp_base_hamming_v1, GC .40-.60, max run 3), nucleotide Hamming. Ours = stored final BIOG
(global-first tie-break among minimum-edit projections). Constraint-matched, not an identical projection policy.

Metrics: A layer (srb_score.a_layer: axis AP@R R 5000 tie-aware, P@10/100, nDCG) and whole-code label mAP@R in two DIFFERENT
definitions -- legacy (stable gallery-order sort; sum of precision at relevant hits in top R / relevant items FOUND in top R;
0 when none) and tie-aware (expected numerator over tie orderings / min(total judged relevant, R); queries without relevant
items excluded). Not the same metric with two tie rules.

Gates (any failure -> exit 3, only a .FAILED.json is written):
  G1 our legacy mAP@R == stored record (<= 1e-9)        G2 every input sha256 == its expected identity
  G3 check_same_population over all inputs              G4 q_labels and g_labels == annotation labels, every input
  G5 packbio output 100 % valid                         G6 pack != bits for >= 1 baseline (mode switch effective)
  G7 legacy mAP@R == independent implementation (<= 1e-9): evaluation_siglip2.evaluate_retrieval (base) for DNA codes,
     baseline.base_model.evaluate_retrieval_model (signed bit Hamming) for bits
  G8 population size == expected (nus 1050 / 9450, flickr 500 / 4500, coco control 1000 / 9000)
  G9 the scored baseline rows are exactly the manifest's listed rows (same_as_estar / NA rows never scored, no extra files)
  GC (coco = control only) every value of CURRENT / CPD / TC and cibhash E* / final (bits, pack, packbio) equals
     SRB_DNA_s42.json exactly and bits A-layer AP equals SRB_s42.json exactly -> exit 4 on any difference
Usage: nf_score.py --dataset nus|flickr|coco --manifest M.json --manifest_sha256 H --extract_dir DIR --out OUT.json
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nf_common as N  # noqa: E402
C, D, SC = N.C, N.D, N.SC
import srb_score as SB  # noqa: E402
import sr_axes as AX  # noqa: E402
import sr_metrics as SM  # noqa: E402

REPO = "/home/yschoi/gdna_textdiag"
if REPO not in sys.path:
    sys.path.append(REPO)               # dna_utils (bio projection) and evaluation_siglip2
R_CUT = 5000
TOL = 1e-9


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def load_checked(path, expected, what):
    raw = C.read_checked(path, expected, what)
    return dict(np.load(io.BytesIO(raw)))


def import_from(modname, root, rel):
    """Import modname with root first on sys.path (and restore it); the loaded file must be root/rel, never a shadow."""
    import importlib
    m = sys.modules.get(modname)
    if m is None:
        sys.path.insert(0, root)
        try:
            m = importlib.import_module(modname)
        finally:
            sys.path.remove(root)
    if os.path.realpath(m.__file__) != os.path.realpath(os.path.join(root, rel)):
        raise C.SRBError(f"{modname} imported from {m.__file__}, expected {os.path.join(root, rel)}")
    return m


def label_map(dist, q_lab, g_lab):
    rel = SM.legacy_label_relevance(q_lab, g_lab)
    leg = [SM.legacy_ap_at_r(dist[i], rel[i], R_CUT) for i in range(dist.shape[0])]
    tie = [SM.tie_ap_at_r(dist[i], rel[i], None, R=R_CUT)[0] for i in range(dist.shape[0])]
    tv = [x for x in tie if x is not None]
    return {"legacy_mAP_at_R": float(np.mean(leg)), "tie_mAP_at_R": float(np.mean(tv)) if tv else None,
            "tie_n_query": len(tv), "R": R_CUT, "n_query": int(dist.shape[0])}


def cross_dna(qc, gc, q_lab, g_lab):
    """Independent implementation for DNA codes: the reported-mAP evaluator (torch base Hamming, its own AP@R)."""
    evaluate_retrieval = import_from("evaluation_siglip2", REPO, "evaluation_siglip2.py").evaluate_retrieval
    r = evaluate_retrieval({"base_indices": np.asarray(qc, np.int64), "multi_hot_labels": np.asarray(q_lab)},
                           {"base_indices": np.asarray(gc, np.int64), "multi_hot_labels": np.asarray(g_lab)},
                           distance_mode="base", precision_at_k_list=(10,), map_at_r=R_CUT)
    return float(r["mAP_at_R"])


def cross_bits(qb, gb, q_lab, g_lab):
    """Independent implementation for native bits: baseline.base_model signed bit Hamming (paper baseline evaluator)."""
    evaluate_retrieval_model = import_from("baseline.base_model", C.GD, "baseline/base_model.py").evaluate_retrieval_model
    pm = lambda b: (2 * np.asarray(b, np.int8) - 1).astype(np.int8)   # noqa: E731
    r = evaluate_retrieval_model({"B": pm(qb)}, {"B": pm(gb)}, np.asarray(q_lab), np.asarray(g_lab),
                                 precision_at_k_list=(10,), map_at_r=R_CUT)
    return float(r["mAP_at_R"])


def score_code(ds, axes, z, qc, gc, q, g, kind, cross):
    dist = SM.hamming(qc, gc)
    a, _ = SB.a_layer(ds, axes, q, g, dist)
    lab = label_map(dist, z["q_labels"], z["g_labels"])
    out = {"code": kind, "width": int(qc.shape[1]), "distance_levels_occupied": int(np.unique(dist).size),
           "A": {k: {kk: a["A"][k][kk] for kk in ("ap", "ap_n", "p10", "p100") if kk in a["A"][k]}
                 for k in a["A"] if k != "graded"},
           "graded": {k: a["A"]["graded"][k] for k in ("ndcg10", "ndcg100", "ndcg1000")},
           "label": lab, "gallery_unique_code_ratio": float(len({tuple(r) for r in np.asarray(gc).tolist()}) / gc.shape[0])}
    if cross is not None:
        out["label"]["independent_legacy_mAP_at_R"] = cross(qc, gc, z["q_labels"], z["g_labels"])
    return out


def check_labels(name, z, axes, q, g):
    bad = []
    for side, rows in (("q", q), ("g", g)):
        if not np.array_equal(np.asarray(z[f"{side}_labels"]).astype(np.int8), axes["_labels"][rows]):
            bad.append(f"{name}: {side}_labels misaligned with the annotation labels")
    return bad


def score_dataset(ds, axes, ours, baselines, root=None, cross=True, expected_size=None):
    """ours: {name: (z, stored_legacy)}; baselines: {name: z}. Returns (result, problems). Pure on its inputs."""
    from dna_utils.bio_constraints import batch_project_to_valid, is_valid_batch
    root = root or D.DS_ROOT[ds]
    problems = []
    named = {**{n: v[0] for n, v in ours.items()}, **baselines}
    try:
        SC.check_same_population(named, axes["_paths"], root)                       # G3
    except Exception as e:  # noqa: BLE001
        problems.append(f"G3 population: {e}")
        return {}, problems
    res = {}
    n_pack_diff = 0
    for n, (z, stored) in ours.items():
        q, g = SC.check_internal(z, axes["_paths"], root, n)
        problems += [f"G4 {p}" for p in check_labels(n, z, axes, q, g)]
        if expected_size is not None and (len(q), len(g)) != tuple(expected_size):
            problems.append(f"G8 {n}: population {len(q)}/{len(g)} != {expected_size}")
        kind, qc, gc = SB.code_kind(z, n)
        if kind != "dna":
            problems.append(f"{n}: not a final-DNA code file")
            continue
        r = score_code(ds, axes, z, qc, gc, q, g, "final BIOG DNA", cross_dna if cross else None)
        if abs(r["label"]["legacy_mAP_at_R"] - stored) > TOL:                         # G1
            problems.append(f"G1 {n}: legacy {r['label']['legacy_mAP_at_R']!r} != stored {stored!r}")
        if cross and abs(r["label"]["legacy_mAP_at_R"] - r["label"]["independent_legacy_mAP_at_R"]) > TOL:   # G7
            problems.append(f"G7 {n}: legacy != independent implementation")
        res[n] = r
    for n, z in baselines.items():
        q, g = SC.check_internal(z, axes["_paths"], root, n)
        problems += [f"G4 {p}" for p in check_labels(n, z, axes, q, g)]
        kind, qb, gb = SB.code_kind(z, n)
        if kind != "bits":
            problems.append(f"{n}: not a native-bit code file")
            continue
        rb = score_code(ds, axes, z, qb, gb, q, g, "bits (control)", None)
        if cross:
            rb["label"]["independent_legacy_mAP_at_R"] = cross_bits(qb, gb, z["q_labels"], z["g_labels"])
        qp, gp = N.pack(qb), N.pack(gb)
        rp = score_code(ds, axes, z, qp, gp, q, g, "pack", cross_dna if cross else None)
        if any(rp["A"][k]["ap"] != rb["A"][k]["ap"] for k in rb["A"]):
            n_pack_diff += 1
        pq, pg = batch_project_to_valid(qp, progress=False), batch_project_to_valid(gp, progress=False)
        qv, gv = pq["projected_codes"].astype(np.int8), pg["projected_codes"].astype(np.int8)
        if not (is_valid_batch(qv).all() and is_valid_batch(gv).all()):                 # G5
            problems.append(f"G5 {n}: packbio output not 100 % valid")
        rv = score_code(ds, axes, z, qv, gv, q, g, "packbio", cross_dna if cross else None)
        if cross:
            for mode, r in (("bits", rb), ("pack", rp), ("packbio", rv)):               # G7
                if abs(r["label"]["legacy_mAP_at_R"] - r["label"]["independent_legacy_mAP_at_R"]) > TOL:
                    problems.append(f"G7 {n}/{mode}: legacy != independent implementation")
        res[n] = {"bits": rb, "pack": rp, "packbio": rv,
                  "projection": {"q_valid_before": float(pq["was_valid"].mean()), "g_valid_before": float(pg["was_valid"].mean()),
                                 "q_mean_edits": pq["mean_edit_distance"], "g_mean_edits": pg["mean_edit_distance"]}}
    if baselines and n_pack_diff == 0:                                                   # G6
        problems.append("G6 pack equals bits for every baseline (mode switch not effective)")
    return res, problems


def ranks(res, ours, key):
    rows = [(n, res[n]["label"][key]) for n in ours if n in res]
    rows += [(n, res[n]["packbio"]["label"][key]) for n in res if n not in ours]
    rows = [r for r in rows if r[1] is not None]
    return [{"rank": i + 1, "row": n, "value": v} for i, (n, v) in enumerate(sorted(rows, key=lambda t: -t[1]))]


def collect_inputs(man, ds, extract_dir):
    """G2 (identities) + G9 (exact listed row set) for the inputs of one dataset (coco = control)."""
    control = ds == "coco"
    problems, inputs = [], {}
    if control:
        own_recs = man["control"]["ours"]
        listed = {r: (e["method"], e["role"], e) for r, e in man["control"]["rows"].items()}
        feat_sha = man["control"]["substitute_features"]["sha256"]
        tmpl_sha = man["control"]["template_sha256"]
    else:
        dsm = man["datasets"][ds]
        own_recs = dsm["ours"]
        listed = {f"{k}_{r}": (k, r, m[r]) for k, m in dsm["methods"].items() for r in ("estar", "final")
                  if m[r].get("status") == "listed"}
        feat_sha = dsm["substitute_features"]["sha256"]
        tmpl_sha = dsm["template"]["sha256"]
        if len(listed) != dsm["expected_counts"]["listed"]:
            problems.append(f"G9 listed rows {len(listed)} != expected {dsm['expected_counts']['listed']}")
    ours = {}
    for n, rec in own_recs.items():
        ours[n] = (load_checked(rec["path"], rec["sha256"], n), float(rec["stored_legacy_mAP_at_R"]))   # G2
        inputs[n] = {"path": rec["path"], "sha256": rec["sha256"]}
    xdir = os.path.join(extract_dir, ds)
    present = sorted(f[:-4] for f in os.listdir(xdir) if f.endswith(".npz"))
    if present != sorted(listed):                                                         # G9
        problems.append(f"G9 extraction files {present} != listed rows {sorted(listed)}")
    baselines = {}
    for name, (method, role, e) in sorted(listed.items()):
        npz = os.path.join(xdir, f"{name}.npz")
        side = C.load_json(os.path.splitext(npz)[0] + ".json")
        for k, want in (("dataset", ds), ("method", method), ("role", role), ("epoch", e["epoch"]),
                        ("checkpoint_sha256", e["sha256"]), ("features_sha256", feat_sha), ("template_sha256", tmpl_sha)):
            if side.get(k) != want:
                problems.append(f"G2 {name}: sidecar {k} {side.get(k)!r} != {want!r}")
        if not (side.get("state_digest") or {}).get("equal"):
            problems.append(f"G2 {name}: extraction state digest not recorded as unchanged")
        if control and not (side.get("control_compare") or {}).get("pass"):
            problems.append(f"GC {name}: extraction control compare did not pass")
        baselines[name] = load_checked(npz, side.get("npz_sha256"), name)            # G2 (bytes = sidecar record)
        inputs[name] = {"path": npz, "sha256": side.get("npz_sha256"), "checkpoint_sha256": e["sha256"]}
    return control, ours, baselines, inputs, problems


def control_value_problems(res, man):
    """GC: the re-scored COCO control must reproduce the audited SRB-DNA (and SRB native-bit) values exactly."""
    ev = man["control"]["expected_values"]
    dna = json.loads(C.read_checked(ev["srb_dna"]["path"], ev["srb_dna"]["sha256"], "SRB_DNA_s42.json"))["models"]
    srb = json.loads(C.read_checked(ev["srb_bits"]["path"], ev["srb_bits"]["sha256"], "SRB_s42.json"))["models"]
    probs = []

    def same(tag, a, b):
        if a != b:
            probs.append(f"GC {tag}: {a!r} != expected {b!r}")

    def cmp_code(tag, got, exp):
        for ax, v in exp["A"].items():
            for k in ("ap", "ap_n", "p10", "p100"):
                if k in v:
                    same(f"{tag} A/{ax}/{k}", got["A"].get(ax, {}).get(k), v[k])
        for k in ("ndcg10", "ndcg100", "ndcg1000"):
            same(f"{tag} graded/{k}", got["graded"].get(k), exp["graded"][k])
        for k in ("legacy_mAP_at_R", "tie_mAP_at_R", "tie_n_query"):
            same(f"{tag} label/{k}", got["label"].get(k), exp["label"][k])
        same(f"{tag} unique", got["gallery_unique_code_ratio"], exp["gallery_unique_code_ratio"])
    for n in man["control"]["ours"]:
        if n not in res:
            probs.append(f"GC {n}: not scored")
            continue
        cmp_code(n, res[n], dna[n])
    for row in man["control"]["rows"]:
        if row not in res:
            probs.append(f"GC {row}: not scored")
            continue
        for mode in ("bits", "pack", "packbio"):
            cmp_code(f"{row}/{mode}", res[row][mode], dna[row][mode])
        for k, v in dna[row]["projection"].items():
            same(f"{row}/projection/{k}", res[row]["projection"].get(k), v)
        for ax, v in srb[row]["A"].items():
            if ax != "graded":
                same(f"{row}/bits vs SRB_s42 A/{ax}/ap", res[row]["bits"]["A"].get(ax, {}).get("ap"), v["ap"])
    return probs


def module_pin():
    return N.import_trace()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=N.ALL_DS)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--manifest_sha256", required=True)
    ap.add_argument("--extract_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    if os.path.exists(a.out) or os.path.exists(a.out + ".FAILED.json"):
        raise C.SRBError(f"{a.out} exists; nothing is overwritten")
    deps = C.production_modules()
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    import dna_utils.bio_constraints  # noqa: F401  (pinned below with every other imported source)
    man = json.loads(C.read_checked(a.manifest, a.manifest_sha256, "manifest"))
    axes = AX.build_axes(a.dataset)
    control, ours, baselines, inputs, problems = collect_inputs(man, a.dataset, a.extract_dir)
    dsm = None if control else man["datasets"][a.dataset]
    pin_start = module_pin()
    res, p2 = score_dataset(a.dataset, axes, ours, baselines, expected_size=N.POP_SIZE[a.dataset])
    problems += p2
    if control and res:
        problems += control_value_problems(res, man)
    pin_end = module_pin()
    if pin_start != {k: v for k, v in pin_end.items() if k in pin_start}:
        problems.append("PIN: an imported source changed during scoring")
    sub = man["control"]["substitute_features"] if control else dsm["substitute_features"]
    data_index = {p: C.sha(p) for p in (sub["image_ids"], sub["meta"], sub["opt_train_rows"], sub["train_all_rows"],
                                        os.path.join(D.SETTING1[a.dataset], "train.txt"))}
    out = {"label": N.LABEL, "dataset": a.dataset, "provisional": a.dataset in AX.PROVISIONAL,
           "gates": "G1-G9 (see module docstring)", "controls_problems": problems, "pass": not problems,
           "inputs": inputs, "models": res,
           "ranks": {"legacy_mAP_at_R": ranks(res, ours, "legacy_mAP_at_R"), "tie_mAP_at_R": ranks(res, ours, "tie_mAP_at_R")},
           "metric_definitions": __doc__.split("Metrics:")[1].split("Gates")[0].strip(),
           "dependencies_production": deps, "import_trace_pin": pin_end, "data_index_sha256": data_index,
           "manifest": {"path": a.manifest, "sha256": a.manifest_sha256}, "seconds": round(time.time() - t0, 1)}
    out["control"] = control
    if problems:
        print("[nf-score] GATE FAILURES:\n  " + "\n  ".join(problems[:40]), flush=True)
        json.dump(out, open(a.out + ".FAILED.json", "w"), indent=1, default=str)
        return 4 if control else 3
    json.dump(out, open(a.out + ".tmp", "w"), indent=1, default=str)
    os.replace(a.out + ".tmp", a.out)
    print(f"[nf-score] {a.dataset}: wrote {a.out} ({out['seconds']} s), gates pass", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
