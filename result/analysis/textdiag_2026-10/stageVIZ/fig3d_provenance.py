"""(2026-12-03, supervision groundeddna-ca) Provenance appendix for fig3d: link every figure input to the scored NDB record (file sha256,
checkpoint sha256 / path, selection JSON) and the CURRENT input to its verified code identity. Reads only stored files; no re-extraction,
no re-scoring, no re-rendering. A mismatch marks that figure WITHHELD. Usage: fig3d_provenance.py OUT.json"""
import hashlib, json, os, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(out):
    assert not os.path.exists(out)
    res = json.load(open(f"{TD}/stageNDB/out/NDB_RESULTS_20261203.json")); idx = json.load(open(f"{TD}/stageVIZ/out_20261203_fig3d/fig3d_index.json"))
    by_gf = {}
    for cid, c in res["cells"].items():
        f = c["files"] if isinstance(c["files"], dict) else eval(c["files"])  # stored as a dict
        by_gf[f["gf"]["path"]] = {"cell": cid, "gf_sha256": f["gf"]["sha256"], "raw": f.get("raw"), "checkpoint": c.get("checkpoint") or f.get("checkpoint"),
                                  "selection_json": c.get("selection_json"), "selection_sha256": c.get("selection_sha256")}
    rows, ok_all = [], True
    for m, g in idx["gates"].items():
        for ds, gg in g.items():
            for nm, path in gg["ndb_files"].items():
                rec = by_gf.get(path); now = sha(path)
                ok = rec is not None and rec["gf_sha256"] == now
                if rec is not None:                                            # checkpoint link via the scored raw sidecar
                    cf = res["cells"][rec["cell"]]["files"]; rm = cf["raw_meta"]; gm = cf["gf_meta"]
                    ok &= sha(rm["path"]) == rm["sha256"] and sha(gm["path"]) == gm["sha256"] and sha(cf["raw"]["path"]) == cf["raw"]["sha256"]
                    meta = json.load(open(rm["path"])); gmeta = json.load(open(gm["path"]))
                    rec["checkpoint"] = {k: v for k, v in meta.items() if "checkpoint" in k or k in ("epoch_file", "npz_sha256")}
                    rec["gf_source_sha256"] = gmeta.get("source_sha256"); ok &= gmeta.get("source_sha256") == cf["raw"]["sha256"]
                ok_all &= ok; rows.append({"method": m, "dataset": ds, "row": nm, "file": path, "sha256_now": now, "scored_record": rec, "match": ok})
    cur = {}
    for ds in ("coco", "nus"):
        p = f"{TD}/stageSR/out/codes_attempt2_20261125/CURRENT_{ds}_s42.npz"; now = sha(p)
        ctl = [x for x in res.get("ours_rows", []) if isinstance(x, dict)] if isinstance(res.get("ours_rows"), list) else res.get("ours_rows")
        cur[ds] = {"file": p, "sha256_now": now, "inputs_record": {k: v for k, v in (res.get("inputs") or {}).items() if "CURRENT" in str(k) and ds in str(k).lower()}}
    rec = {"figures_ok": bool(ok_all), "rows": rows, "current": cur, "ndb_results_sha256": sha(f"{TD}/stageNDB/out/NDB_RESULTS_20261203.json"),
           "fig3d_index_sha256": sha(f"{TD}/stageVIZ/out_20261203_fig3d/fig3d_index.json"), "withheld": [r for r in rows if not r["match"]]}
    json.dump(rec, open(out, "x"), indent=1); print("figures_ok", ok_all, "rows", len(rows), "withheld", len(rec["withheld"])); print(json.dumps(cur, indent=0)[:1500])


if __name__ == "__main__":
    main(sys.argv[1])
