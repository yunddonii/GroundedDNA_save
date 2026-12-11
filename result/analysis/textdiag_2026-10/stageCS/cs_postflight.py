"""Stage CS postflight (supervision audit_CS_scoring_source + groundeddna-70): checks on the COMPLETED v1 run without re-scoring.
(a) G6 value as stored; (b) stored embeddings finite, caption unit norm, image mean norm > 0; (c) baseline QUERY-side GF projection
n_failed / compliance (v1 recorded only the gallery side because both calls wrote the same key); (d) ours: code shape 15 / alphabet
0..3, baselines bits 0/1; (e) OFF checkpoints and args diff vs CURRENT / CPD (seed 42..44). Usage: cs_postflight.py OUT.json"""
import hashlib, json, os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageRA")); sys.path.insert(0, os.path.join(TD, "stageCS"))
from slot_aware_projection import gf_batch_project_to_valid  # noqa: E402
import cs_score as C  # noqa: E402  (v1 module: constants and pack only)
RES = "/home/yschoi/GroundedDNA/result"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def args(p):
    out = {}
    for line in open(os.path.join(p, "args.txt")):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        k = line.split("-")[0]; v = line[len(k):].lstrip("-")
        out[k] = v
    return out


def main(out):
    assert not os.path.exists(out)
    v1 = json.load(open(f"{TD}/stageCS/out/CS_RESULTS_20261202.json")); E = np.load(f"{TD}/stageCS/out/caption_emb_mpnet.npz")
    ce = E["caption_emb"].astype(np.float64); M = E["mean_emb"].astype(np.float64)
    rec = {"v1_json_sha256": sha(f"{TD}/stageCS/out/CS_RESULTS_20261202.json"), "v1_script_sha256_recorded": v1["script_sha256"],
           "v1_script_on_disk_sha256": sha(f"{TD}/stageCS/cs_score.py"),
           "a_G6_stored": v1["gates"]["G6"],
           "b_embeddings": {"finite": bool(np.isfinite(ce).all() and np.isfinite(M).all()), "caption_norm_maxdev": float(np.abs(np.linalg.norm(ce, axis=1) - 1).max()),
                            "image_mean_norm_min": float(np.linalg.norm(M, axis=1).min())}}
    c, d = {}, {}
    for b in C.BASELINES:
        z = np.load(f"{C.BL}/{b}_estar.npz")
        d[b] = {"bits_01": bool(set(np.unique(z["q_bits"])) <= {0, 1} and set(np.unique(z["g_bits"])) <= {0, 1}), "shape30": z["q_bits"].shape[1] == 30 and z["g_bits"].shape[1] == 30}
        r = gf_batch_project_to_valid(C.pack(z["q_bits"]), progress=False); c[b + "_q"] = {"n_failed": int(r["n_failed"]), "compliance": float(r["compliance_rate"])}
    rec["c_query_side_gf"] = c
    for s in C.SEEDS:
        for nm, p in (("CURRENT", f"{C.A2}/CURRENT_coco_s{s}.npz"), ("CPD", f"{C.TCX}/BASE_coco_s{s}.npz"), ("OFF", f"{C.A2}/OFF_coco_s{s}.npz")):
            z = np.load(p); d[f"{nm}_s{s}"] = {"shape15": z["q_dna"].shape[1] == 15 and z["g_dna"].shape[1] == 15,
                                               "alphabet_0_3": bool((set(np.unique(z["q_dna"])) | set(np.unique(z["g_dna"]))) <= {0, 1, 2, 3})}
    rec["d_inputs"] = d
    skip = {"date", "save_log_path", "save_model_state_path", "save_result_path", "tag"}
    off = {}
    for s in C.SEEDS:
        cur = args(f"{RES}/261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s{s}+bs+64+e+60+proj_lr+0.001")
        o_dir = f"{RES}/261101+mscoco_setting1_td1_coco_S2cK64G0OFFW15_N44_s{s}+bs+64+e+60+proj_lr+0.001"; o = args(o_dir)
        diff = {k: [cur.get(k), o.get(k)] for k in sorted(set(cur) | set(o)) if k not in skip and cur.get(k) != o.get(k)}
        off[f"s{s}"] = {"off_run_dir": o_dir, "off_e044_dir_exists": os.path.isdir(o_dir + "/epoch_ckpt/e044"), "args_diff_CURRENT_vs_OFF": diff}
    rec["e_off_provenance"] = off
    rec["e_labels"] = {"CURRENT-OFF": "text-ON system vs the stored text-OFF control; args differ in text supervision and its dependent student-router / distillation terms and also in axis_center and caption-cache / whitening paths -> not a pure text-only effect",
                       "CPD-OFF": "system-control comparison (CPD additionally sets routing_plan_detach_pool); not a text-only effect"}
    rec["all_pass"] = bool(rec["a_G6_stored"] and rec["b_embeddings"]["finite"] and rec["b_embeddings"]["caption_norm_maxdev"] <= 1e-4 and rec["b_embeddings"]["image_mean_norm_min"] > 0
                           and all(v["n_failed"] == 0 and v["compliance"] == 1.0 for v in c.values()) and all(all(v.values()) for v in d.values())
                           and rec["v1_script_sha256_recorded"] == rec["v1_script_on_disk_sha256"])
    json.dump(rec, open(out, "x"), indent=1); print(json.dumps({k: v for k, v in rec.items() if k != "e_off_provenance"}, indent=1)[:3000])
    for s, v in off.items():
        print(s, json.dumps(v["args_diff_CURRENT_vs_OFF"])[:1500])


if __name__ == "__main__":
    main(sys.argv[1])
