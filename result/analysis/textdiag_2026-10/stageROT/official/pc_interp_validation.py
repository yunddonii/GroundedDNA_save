"""(2026-12-03, ROT official stage) Positive control of the NEW population wiring (rot_interp.py) on the VALIDATION population only.
No official row is read. Pass rules fixed before the run:
  SR  rot_interp sr --pop validation on the roscore CPD+RO e059 code (stageRO/score/out/codes/<ds>/e059/CPDXBRO_<ds>_s42.npz) must
      reproduce the stored roscore sr_score record (out/score/CPDXB/<ds>/e059/<ds>_CPDXBRO_vs_CPDXB_s42.json, model CPDXBRO_s42):
      every A-layer field of the scored axes, the graded block and the coverage block EXACTLY (float equality; integers equal), and the
      own-slot pair blocks EXACTLY (supports and rates); per-query AP arrays equal the stored _perquery.npz (NaN-aware, exact).
      Also: the axes built by rot_interp.build_axes on these rows equal sr_axes.build_axes rows (every axis matrix, exact).
  CS  rot_interp cs --pop validation with the stored Stage CS embedding (stageCS/out/caption_emb_mpnet.npz) on CURRENT attempt-2
      s42 / s43 / s44 (stageSR/out/codes_attempt2_20261125/CURRENT_coco_s<seed>.npz) must reproduce CS_RESULTS_20261202.json rows
      CURRENT_s<seed>: s@10, s@50, s@100, s@10 - s_rand within 1e-12 (chunk 256) and exactly with chunk 1000 (= cs_score's single matmul);
      the oracle row within 1e-12; G3 pass.
Usage: pc_interp_validation.py sr|cs|axes|embed OUT_DIR   (each writes OUT_DIR/pc_<mode>_validation.json, exclusive)"""
import json, os, subprocess, sys
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rot_interp as RI  # noqa: E402
TD = RI.TD; PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
ROC = os.path.join(TD, "stageRO/score/out/codes"); ROS = os.path.join(TD, "stageRO/score/out/score/CPDXB")
A2 = os.path.join(TD, "stageSR/out/codes_attempt2_20261125"); EMB = os.path.join(TD, "stageCS/out/caption_emb_mpnet.npz")
CSR = os.path.join(TD, "stageCS/out/CS_RESULTS_20261202.json")
ENV = {**os.environ, "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "GDNA_NUM_SEMANTIC_PARTS": "5", "PYTHONDONTWRITEBYTECODE": "1"}
ENV.pop("PYTHONPATH", None)


def run(args, timeout=3600):
    r = subprocess.run([PY, "-I", os.path.join(HERE, "rot_interp.py")] + args, env=ENV, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout[-2000:] + r.stderr[-2000:]


def eq(a, b, tol=0.0):
    """exact (tol 0) or abs tolerance; None == None; ints exact; dicts recursively."""
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(eq(a[k], b[k], tol) for k in a)
    if a is None or b is None or isinstance(a, (bool, str, list)) or isinstance(b, (bool, str, list)):
        return a == b
    return abs(float(a) - float(b)) <= tol


def diffs(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only on one side")
            else:
                out += diffs(a[k], b[k], f"{path}/{k}")
    elif not eq(a, b):
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def sr(out_dir):
    res = {"rule": __doc__.split("Pass rules")[1].split("CS ")[0].strip(), "datasets": {}}; ok = True
    for ds in ("coco", "nus", "flickr"):
        z = os.path.join(ROC, ds, "e059", f"CPDXBRO_{ds}_s42.npz"); o = os.path.join(out_dir, f"sr_{ds}_validation.json")
        rc, log = run(["sr", "--ds", ds, "--pop", "validation", "--ref", z, "--model", f"CPDXBRO_s42={z}", "--out", o])
        r = {"rc": rc}
        if rc == 0:
            new = json.load(open(o))["models"]["CPDXBRO_s42"]; old = json.load(open(os.path.join(ROS, ds, "e059", f"{ds}_CPDXBRO_vs_CPDXB_s42.json")))["models"]["CPDXBRO_s42"]
            strip = lambda d: {k: v for k, v in d.items() if k not in ("status",)}
            r["A_diffs"] = sum((diffs(strip(new["A"][n]), old["A"][n], f"A/{n}") for n in RI.A_AXES[ds]), [])
            r["graded_diffs"] = diffs({k: v for k, v in new["A"]["graded"].items() if k != "status"},
                                      old["A"]["graded"], "graded")
            r["coverage_diffs"] = sum((diffs(new["coverage"][n], old["coverage"][n], f"cov/{n}") for n in RI.A_AXES[ds]), [])
            keys = ("recall", "recall_support", "precision", "precision_support", "base_rate", "base_support", "lift")
            r["pair_diffs"] = sum((diffs({k: new["pairs"][p][k] for k in keys}, old["pairs"][p], f"pairs/{p}") for p in new["pairs"]), [])
            pn = np.load(os.path.splitext(o)[0] + "_perquery.npz"); po = np.load(os.path.join(ROS, ds, "e059", f"{ds}_CPDXBRO_vs_CPDXB_s42_perquery.npz"))
            r["perquery_equal"] = {k: bool(np.array_equal(pn[k], po[k], equal_nan=True)) for k in pn.files}
            r["n_compared"] = {"A_axes": RI.A_AXES[ds], "pairs": list(new["pairs"]), "perquery": len(pn.files)}
            r["ok"] = not (r["A_diffs"] or r["graded_diffs"] or r["coverage_diffs"] or r["pair_diffs"]) and all(r["perquery_equal"].values())
        else:
            r["log"] = log; r["ok"] = False
        ok &= r["ok"]; res["datasets"][ds] = r; print(ds, "ok" if r["ok"] else "FAIL", flush=True)
    res["pass"] = bool(ok); return res


def axes(out_dir):
    """rot_interp.build_axes on the validation rows == sr_axes.build_axes rows (the SR train-split construction)."""
    res = {"datasets": {}, "note": "sr_axes.build_axes run with sr_data.official_paths replaced by an empty set (its official-overlap "
           "assertion reads the official path lists; not allowed before release); every open() of a setting1 test.txt / database.txt raises"}
    ok = True
    RI.forbid_official_lists(); RI.D.official_paths = lambda ds: set()
    for ds in ("coco", "nus", "flickr"):
        z = os.path.join(ROC, ds, "e059", f"CPDXBRO_{ds}_s42.npz"); pop = RI.validation_population(ds, z)
        new, cov = RI.build_axes(pop); old = RI.AX.build_axes(ds); zz = np.load(z)
        rows = np.concatenate([zz["q_rows"], zz["g_rows"]]); r = {"coverage_rows": cov}
        for n in [k for k in old if not k.startswith("_")]:
            r[n] = bool(new[n]["vocab"] == old[n]["vocab"] and np.array_equal(new[n]["M"], old[n]["M"][rows]))
        r["paths"] = [old["_paths"][i] for i in rows] == new["_paths"]; r["labels"] = bool(np.array_equal(old["_labels"][rows], new["_labels"]))
        r["ok"] = all(v for k, v in r.items() if k != "coverage_rows"); ok &= r["ok"]; res["datasets"][ds] = r; print(ds, r["ok"], flush=True)
    res["pass"] = bool(ok); return res


def cs(out_dir):
    stored = json.load(open(CSR))["rows"]; res = {"runs": {}}; ok = True
    for chunk, tol in ((256, 1e-12), (1000, 0.0)):
        o = os.path.join(out_dir, f"cs_validation_chunk{chunk}.json"); ref = os.path.join(A2, "CURRENT_coco_s42.npz")
        args = ["cs", "--pop", "validation", "--ref", ref, "--emb", EMB, "--out", o, "--chunk", str(chunk), "--oracle"]
        for s in (42, 43, 44):
            args += ["--model", f"CURRENT_s{s}=" + os.path.join(A2, f"CURRENT_coco_s{s}.npz")]
        rc, log = run(args); r = {"rc": rc, "tol": tol}
        if rc == 0:
            new = json.load(open(o)); r["G3"] = new["G3"]; r["coverage"] = new["coverage"]
            r["rows"] = {}
            for s in (42, 43, 44):
                a, b = new["models"][f"CURRENT_s{s}"], stored[f"CURRENT_s{s}"]
                r["rows"][s] = {k: {"new": a[k], "stored": b[k], "abs_diff": abs(a[k] - b[k])} for k in ("s@10", "s@50", "s@100", "s@10-s_rand")}
                r["rows"][s]["tie"] = {k: [a["tie"][k], b["tie"][k]] for k in ("share_q_ge10_at_d0", "median_d0_group", "median_d_rank10")}
            r["oracle"] = {k: {"new": new["oracle"][k], "stored": stored["oracle"][k], "abs_diff": abs(new["oracle"][k] - stored["oracle"][k])} for k in ("s@10", "s@50", "s@100")}
            mx = max(v["abs_diff"] for s in r["rows"] for k, v in r["rows"][s].items() if k != "tie")
            r["max_abs_diff"] = mx; r["oracle_max_abs_diff"] = max(v["abs_diff"] for v in r["oracle"].values())
            r["tie_equal"] = all(x[0] == x[1] for s in r["rows"] for x in r["rows"][s]["tie"].values())
            r["ok"] = bool(mx <= tol and r["oracle_max_abs_diff"] <= 1e-12 and new["G3"]["pass"] and r["tie_equal"])
        else:
            r["log"] = log; r["ok"] = False
        ok &= r["ok"]; res["runs"][f"chunk{chunk}"] = r; print("chunk", chunk, r.get("max_abs_diff"), "ok" if r["ok"] else "FAIL", flush=True)
    res["pass"] = bool(ok); return res


def embed(out_dir):
    """rot_embed --pop validation (GPU given by CUDA_VISIBLE_DEVICES) on the Stage CS rows vs the stored Stage CS embedding: paths and
    caption counts identical, mean vectors and the G3 caption vectors within 1e-6 (max abs reported), then rot_interp cs with the new file
    reproduces CS_RESULTS CURRENT s42 / s43 / s44 within 1e-6."""
    ref = os.path.join(A2, "CURRENT_coco_s42.npz"); e = os.path.join(out_dir, "emb_validation.npz")
    r = subprocess.run([PY, "-I", os.path.join(HERE, "rot_embed.py"), "--pop", "validation", "--ref", ref, "--out", e], env=ENV,
                       capture_output=True, text=True, timeout=3600)
    res = {"rc": r.returncode, "tol": 1e-6}
    if r.returncode != 0:
        res.update({"log": (r.stdout + r.stderr)[-3000:], "pass": False}); return res
    new, old = np.load(e), np.load(EMB)
    res["side"] = json.load(open(e + ".json"))
    res["paths_equal"] = list(new["paths"]) == list(old["paths"]); res["n_caps_equal"] = bool(np.array_equal(new["n_caps"], old["n_caps"]))
    res["mean_emb_max_abs"] = float(np.abs(new["mean_emb"].astype(np.float64) - old["mean_emb"].astype(np.float64)).max())
    res["mean_emb_bitwise"] = bool(np.array_equal(new["mean_emb"], old["mean_emb"]))
    oc, oo = old["caption_emb"], old["owner"]; mx = 0.0
    for row in new["g3_rows"]:
        a, b = new["g3_caption_emb"][new["g3_owner"] == row], oc[oo == row]
        mx = max(mx, float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())) if a.shape == b.shape else float("inf")
    res["g3_caption_max_abs"] = mx
    o = os.path.join(out_dir, "cs_validation_newemb.json")
    args = ["cs", "--pop", "validation", "--ref", ref, "--emb", e, "--out", o, "--chunk", "256"]
    for s in (42, 43, 44):
        args += ["--model", f"CURRENT_s{s}=" + os.path.join(A2, f"CURRENT_coco_s{s}.npz")]
    rc, log = run(args); res["cs_rc"] = rc
    if rc == 0:
        stored = json.load(open(CSR))["rows"]; got = json.load(open(o))
        res["G3"] = got["G3"]
        res["cs_abs_diff"] = {s: {k: abs(got["models"][f"CURRENT_s{s}"][k] - stored[f"CURRENT_s{s}"][k]) for k in ("s@10", "s@10-s_rand")} for s in (42, 43, 44)}
        res["cs_max_abs"] = max(v for d in res["cs_abs_diff"].values() for v in d.values())
    res["pass"] = bool(res["paths_equal"] and res["n_caps_equal"] and res["mean_emb_max_abs"] <= 1e-6 and mx <= 1e-6 and rc == 0
                       and res["G3"]["pass"] and res["cs_max_abs"] <= 1e-6)
    print("embed", res["mean_emb_max_abs"], res.get("cs_max_abs"), "ok" if res["pass"] else "FAIL", flush=True)
    return res


if __name__ == "__main__":
    mode, out_dir = sys.argv[1], sys.argv[2]; os.makedirs(out_dir, exist_ok=True)
    rec = {"sr": sr, "cs": cs, "axes": axes, "embed": embed}[mode](out_dir)
    with open(os.path.join(out_dir, f"pc_{mode}_validation.json"), "x") as f:
        json.dump(rec, f, indent=1, default=str)
    print("PASS" if rec["pass"] else "FAIL"); sys.exit(0 if rec["pass"] else 1)
