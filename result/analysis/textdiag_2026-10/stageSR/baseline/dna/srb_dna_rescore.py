"""SRB-DNA (2026-11-29, user correction): rescore the 15 SRB COCO-s42 baseline code files in DNA space, on the same SR
population (validation queries 1000 / opt_train gallery 9000), next to our s42 final-DNA codes. Re-scoring of existing
arrays only: no model, no checkpoint, no forward.

Baseline code conversions (from the stored native bits q_bits / g_bits, z >= 0 -> 1):
  bits     native 30-bit bit Hamming                         = the 11-26 SRB table (positive control, must match exactly)
  pack     consecutive bit pairs -> 15 bases (00,01,10,11 -> 0,1,2,3; baseline/base_model.signed_bits_to_base_indices),
           nucleotide Hamming                                = the paper Phase-4 baseline protocol
  packbio  pack, then dna_utils.batch_project_to_valid (dp_base_hamming_v1, GC .40-.60, max run 3 = our constraints),
           nucleotide Hamming                                = the same constrained-DNA space as our final BIOG codes
Ours: q_dna / g_dna (final BIOG 15-nt), nucleotide Hamming.

Metrics per code: A layer of the SR contract (srb_score.a_layer: axis AP@R R 5000 tie-aware, P@10/100, nDCG) and the
whole-code label retrieval mAP@R: 'legacy' = evaluation_siglip2._ap_at_r on a stable sort (the headline mAP@R; reproduces
the stored mid-eval values) and 'tie' = tie-aware AP@R with all gallery items judged (insensitive to gallery order).
Controls (any failure -> exit 3, nothing final written): bits == SRB_s42.json A-layer AP for every baseline and axis;
CURRENT_s42 A layer == SRB_s42.json; legacy mAP@R of CURRENT / CPD / TC s42 == their stored records (<= 1e-9);
pack differs from bits for at least one baseline; packbio output is 100 % valid DNA.
Usage: srb_dna_rescore.py --out OUT.json
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(HERE)                      # stageSR/baseline
SR_DIR = os.path.dirname(BASE_DIR)                    # stageSR
TD = os.path.dirname(SR_DIR)                          # textdiag_2026-10
REPO = "/home/yschoi/gdna_textdiag"
for p in (BASE_DIR, SR_DIR, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)
import srb_score as SB  # noqa: E402
import sr_axes as AX  # noqa: E402
import sr_metrics as SM  # noqa: E402
from dna_utils.bio_constraints import batch_project_to_valid, is_valid_batch  # noqa: E402

SRB_JSON = os.path.join(BASE_DIR, "out_s42", "score", "SRB_s42.json")
OURS = {
    "CURRENT_s42": (os.path.join(SR_DIR, "out", "codes_attempt2_20261125", "CURRENT_coco_s42.npz"), 0.6260096562198882),
    "CPD_s42": (os.path.join(SR_DIR, "out", "codes_attempt2_20261125", "CPD_coco_s42.npz"), 0.6170924794051378),
    "TC_s42_e044": (os.path.join(TD, "stageTCX", "score", "out", "codes", "coco", "e044", "TC_coco_s42.npz"), 0.6126406110087396),
}
R_CUT = 5000
AXES_REPORT = ("O", "O-p", "A", "L")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pack(bits01):
    b = np.asarray(bits01).astype(np.int8)
    assert b.ndim == 2 and b.shape[1] == 30 and np.isin(b, (0, 1)).all()
    p = b.reshape(b.shape[0], 15, 2)
    return (2 * p[..., 0] + p[..., 1]).astype(np.int8)


def label_map(dist, q_lab, g_lab):
    rel = SM.legacy_label_relevance(q_lab, g_lab)
    leg = [SM.legacy_ap_at_r(dist[i], rel[i], R_CUT) for i in range(dist.shape[0])]
    tie = [SM.tie_ap_at_r(dist[i], rel[i], None, R=R_CUT)[0] for i in range(dist.shape[0])]
    tie_v = [x for x in tie if x is not None]
    return {"legacy_mAP_at_R": float(np.mean(leg)), "tie_mAP_at_R": float(np.mean(tie_v)), "tie_n_query": len(tie_v),
            "R": R_CUT, "n_query": int(dist.shape[0])}


def score(name, kind, z, qc, gc, axes):
    q, g = SB.SC.check_internal(z, axes["_paths"], SB.D.DS_ROOT["coco"], name)
    if not np.array_equal(np.asarray(z["q_labels"]).astype(np.int8), axes["_labels"][q]):
        raise SystemExit(f"{name}: query labels misaligned")
    dist = SM.hamming(qc, gc)
    a, _ = SB.a_layer("coco", axes, q, g, dist)
    uniq = len({tuple(r) for r in np.asarray(gc).tolist()}) / gc.shape[0]
    return {"code": kind, "width": int(qc.shape[1]), "levels": int(dist.max()) + 1,
            "A": {k: {kk: a["A"][k][kk] for kk in ("ap", "ap_n", "p10", "p100") if kk in a["A"][k]} for k in a["A"] if k != "graded"},
            "graded": {k: a["A"]["graded"][k] for k in ("ndcg10", "ndcg100", "ndcg1000")},
            "label": label_map(dist, z["q_labels"], z["g_labels"]), "gallery_unique_code_ratio": float(uniq)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; nothing is overwritten")
    t0 = time.time()
    srb = json.load(open(SRB_JSON))
    axes = AX.build_axes("coco")
    res, problems, inputs = {}, [], {}
    # ours
    for n, (p, stored) in OURS.items():
        z = dict(np.load(p))
        inputs[n] = {"path": p, "sha256": sha(p)}
        kind, qc, gc = SB.code_kind(z, n)
        assert kind == "dna"
        r = score(n, "final BIOG DNA", z, qc, gc, axes)
        if abs(r["label"]["legacy_mAP_at_R"] - stored) > 1e-9:
            problems.append(f"{n}: legacy mAP@R {r['label']['legacy_mAP_at_R']!r} != stored {stored!r}")
        res[n] = r
    for k in AXES_REPORT:
        if res["CURRENT_s42"]["A"][k]["ap"] != srb["models"]["CURRENT_s42"]["A"][k]["ap"]:
            problems.append(f"CURRENT_s42 A/{k} != SRB_s42.json")
    # baselines
    proj = {}
    n_pack_diff = 0
    for n, rec in srb["inputs"].items():
        if n == "CURRENT_s42":
            continue
        p = rec["path"]
        if sha(p) != rec["sha256"]:
            problems.append(f"{n}: input sha differs from SRB_s42.json")
            continue
        inputs[n] = {"path": p, "sha256": rec["sha256"]}
        z = dict(np.load(p))
        kind, qb, gb = SB.code_kind(z, n)
        assert kind == "bits"
        rb = score(n, "bits", z, qb, gb, axes)
        for k in AXES_REPORT:
            if rb["A"][k]["ap"] != srb["models"][n]["A"][k]["ap"]:
                problems.append(f"{n} bits A/{k} {rb['A'][k]['ap']!r} != SRB {srb['models'][n]['A'][k]['ap']!r}")
        qp, gp = pack(qb), pack(gb)
        rp = score(n, "pack", z, qp, gp, axes)
        if any(rp["A"][k]["ap"] != rb["A"][k]["ap"] for k in AXES_REPORT):
            n_pack_diff += 1
        pq = batch_project_to_valid(qp, progress=False)
        pg = batch_project_to_valid(gp, progress=False)
        qv, gv = pq["projected_codes"].astype(np.int8), pg["projected_codes"].astype(np.int8)
        if not (is_valid_batch(qv).all() and is_valid_batch(gv).all()):
            problems.append(f"{n}: packbio output not 100 % valid")
        proj[n] = {"q_valid_before": float(pq["was_valid"].mean()), "g_valid_before": float(pg["was_valid"].mean()),
                   "q_mean_edits": pq["mean_edit_distance"], "g_mean_edits": pg["mean_edit_distance"]}
        rv = score(n, "packbio", z, qv, gv, axes)
        res[n] = {"bits": rb, "pack": rp, "packbio": rv, "projection": proj[n]}
        print(f"[srb-dna] {n}: label legacy bits {rb['label']['legacy_mAP_at_R']:.4f} pack {rp['label']['legacy_mAP_at_R']:.4f} "
              f"packbio {rv['label']['legacy_mAP_at_R']:.4f}", flush=True)
    if n_pack_diff == 0:
        problems.append("pack equals bits for every baseline (mode switch not effective)")
    out = {"label": "SRB-DNA COCO s42 rescoring (validation queries 1000 / opt_train gallery 9000); exploratory, point values",
           "controls_problems": problems, "pass": not problems, "inputs": inputs, "models": res,
           "tool_sha256": {"srb_dna_rescore": sha(os.path.abspath(__file__)), "srb_score": sha(SB.__file__),
                           "sr_metrics": sha(SM.__file__), "sr_axes": sha(AX.__file__)},
           "seconds": round(time.time() - t0, 1)}
    if problems:
        print("[srb-dna] CONTROL FAILURES:\n  " + "\n  ".join(problems), flush=True)
        json.dump(out, open(a.out + ".FAILED.json", "w"), indent=1)
        return 3
    tmp = a.out + ".tmp"
    json.dump(out, open(tmp, "w"), indent=1)
    os.replace(tmp, a.out)
    print(f"[srb-dna] wrote {a.out} ({out['seconds']} s), controls pass", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
