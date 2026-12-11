"""(2026-11-30, CPDT official step) frozen manifest + phase gates. Reads no official metric. Usage:
  cpdt_verify.py manifest OUT.json            build the manifest (exclusive create) from the finished refit (cells_ok.json), the PC files,
                                             the CURRENT NUS/Flickr refit endpoints and stored official code dirs, the stored comparison
                                             records (sha only) and PINS_CPDT.txt
  cpdt_verify.py entry MANIFEST SHA           rehash every listed file (targets, controls, PC, stored records, PIN); exit 1 on any change
  cpdt_verify.py ctrl MANIFEST SHA            CURRENT NUS/Flickr s42 re-extraction (official, --limit) vs the stored 10-29 codes, first K rows of
                                             query and db: image_paths and multi_hot_labels identical, base_indices / codebook_indices rows
                                             identical for >= .999 of rows (exact count reported) -> out/official/ctrl_ok.json
  cpdt_verify.py encode MANIFEST SHA          every CPD target: query + db npz present, N = expected, base_indices [N,15] in 0..3, codebook_indices
                                             [N,5], image_paths unique, labels present, encode_report runs = manifest targets, limit 0, items =
                                             dataset_len for both splits -> out/official/encode_ok.json (npz sha bound)
  cpdt_verify.py score MANIFEST SHA           GF scorer outputs: every CPD and CURRENT run scored, policy global-first, no projection failure;
                                             CURRENT re-scored bio_mAP_at_R / unique equal the stored terminal_compare record (<= 1e-6 / 1e-9)
                                             -> out/official/score_ok.json"""
import glob, hashlib, json, os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; T = os.path.join(TD, "stageCPDT")
OFF = os.environ.get("CPDT_OFF_TEST") or os.path.join(T, "out/official")   # CPDT_OFF_TEST: scratch fixtures only (tests)
R = "/home/yschoi/GroundedDNA/result"; SUF = "+bs+64+e+60+proj_lr+0.001"
DS = {"mscoco": ("MSCOCO", "td1_coco_V6c1fK64apG0PSLT10W15CPDRF_N44", 44), "nuswide": ("NUSWIDE", "td1_nus_V6fK64apG0PSCPDRF_N9", 9),
      "flickr25k": ("Flickr25k", "td1_flickr_V6fK64apG0PSCPDRF_N9", 9)}
EXPECT_N = {"mscoco": (5000, 107218), "nuswide": (2100, 193734), "flickr25k": (2000, 23000)}
CUR = {"nuswide": ("td1_nus_V6fK64apG0PSRF_N9", "nus"), "flickr25k": ("td1_flickr_V6fK64apG0PSRF_N9", "flickr")}
CTRL_K = {"nuswide": 2100, "flickr25k": 2000}
STORED = {k: os.path.join(TD, f"stageT/out/terminal_compare_{s}.json") for k, s in (("mscoco", "coco"), ("nuswide", "nus"), ("flickr25k", "flickr"))}
PCS = {"mscoco": "pc/pc_coco_cpdxb_s42_e044.json", "nuswide": "pc/pc_nus_cpdxb_s42_e009.json", "flickr25k": "pc/pc_flickr_cpdxb_s42_e009.json"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cname(ep):
    return os.path.basename(os.path.dirname(os.path.dirname(ep.rstrip("/")))) + "__" + os.path.basename(ep.rstrip("/"))


def one_dir(pat):
    m = glob.glob(pat); assert len(m) == 1, (pat, m); return m[0]


def expect(ep, stop):
    """The operating point the endpoint must resolve to: the sidecar (model_state_dict.pth.runtime.json, the file resolve_inference_epoch
    reads) must describe this checkpoint (sha) at epoch = the fixed stop; its effective epsilon must equal the annealed value from the
    run's own args at that epoch (no legacy fallback: a missing sidecar fails the build)."""
    sc = json.load(open(os.path.join(ep, "model_state_dict.pth.runtime.json"))); a = {}
    for ln in open(os.path.join(ep, "args.txt")):
        import re as _re
        m_ = _re.match(r"^(\S+?)-{2,}(\S.*)$", ln.rstrip("\n"))
        if m_:
            a[m_.group(1)] = m_.group(2)
    ck = sha(os.path.join(ep, "model_state_dict.pth"))
    assert sc["checkpoint_sha256"] == ck and int(sc["checkpoint_epoch_zero_based"]) == stop, (ep, sc.get("checkpoint_epoch_zero_based"))
    H = int(sc["sinkhorn_schedule_horizon"]); ei, ef = float(sc["sinkhorn_epsilon_init"]), float(sc["sinkhorn_epsilon_final"])
    assert (H, ei, ef) == (int(a["sinkhorn_schedule_horizon"]), float(a["sinkhorn_epsilon_init"]), float(a["sinkhorn_epsilon_final"])), ep
    assert abs(float(sc["effective_sinkhorn_epsilon"]) - ef) <= 1e-12 and stop >= H - 1, (ep, sc["effective_sinkhorn_epsilon"])  # stop at / past the anneal end
    return {"epoch": stop, "effective_sinkhorn_epsilon": float(sc["effective_sinkhorn_epsilon"]), "sinkhorn_schedule_horizon": H, "ckpt_sha256": ck}


def resolved_ok(rep, runs):
    """encode_report 'resolved' entries vs the manifest expectations, run by run in order."""
    rs = rep.get("resolved") or []
    if [r.get("endpoint") for r in rs] != [r["endpoint"] for r in runs]:
        return False, "resolved endpoints differ"
    for r, t in zip(rs, runs):
        e = t["expect"]
        if not (r["load_run_epoch"] == r["model_current_epoch"] == r["resolved_epoch"] == e["epoch"] and r["source"] == "checkpoint_metadata"
                and r["annealing"] is True and r["sinkhorn_schedule_horizon"] == e["sinkhorn_schedule_horizon"] and r["checkpoint_sha256"] == e["ckpt_sha256"]
                and r["model_sinkhorn_epsilon"] is not None and abs(float(r["model_sinkhorn_epsilon"]) - e["effective_sinkhorn_epsilon"]) <= 1e-12
                and abs(float(r["effective_sinkhorn_epsilon"]) - e["effective_sinkhorn_epsilon"]) <= 1e-12):
            return False, f"resolution differs for {t['endpoint']}"
    return True, "ok"


def build(out):
    cells = json.load(open(os.path.join(T, "out/cells/cells_ok.json")))
    man = {"scope": "CPDT official comparison (user order 2026-11-30 ~12:22 KST)", "files": {}, "targets": {}, "controls": {}, "expect_n": EXPECT_N,
           "outputs": OFF, "ctrl_k": CTRL_K}
    def add(p):
        man["files"][p] = sha(p)
    add(os.path.join(T, "out/cells/cells_ok.json")); add(os.path.join(T, "PINS_CPDT.txt"))
    for k, (dname, stem, stop) in DS.items():
        eps = []
        for s in (42, 43, 44):
            d = one_dir(os.path.join(R, f"*_{stem}_s{s}{SUF}")); ep = os.path.join(d, "epoch_ckpt", f"e{stop:03d}")
            assert any(c["dir"] == d and c["ok"] for c in cells["cells"]), d
            for f in ("model_state_dict.pth", "args.txt", "model_state_dict.pth.runtime.json"):
                add(os.path.join(ep, f))
            eps.append({"seed": s, "endpoint": ep, "code_name": cname(ep), "expect": expect(ep, stop)})
        man["targets"][k] = {"dataset": dname, "runs": eps}
        pc = json.load(open(os.path.join(T, PCS[k]))); assert pc["pass"] is True, PCS[k]; add(os.path.join(T, PCS[k]))
        add(STORED[k])
    for k, (stem, sub) in CUR.items():
        runs = []
        for s in (42, 43, 44):
            d = one_dir(os.path.join(R, f"*_{stem}_s{s}{SUF}")); ep = os.path.join(d, "epoch_ckpt", "e009")
            cd = os.path.join(TD, "stageT/codes_refit_nf", sub, cname(ep)); assert os.path.isdir(cd), cd
            for f in (os.path.join(ep, "model_state_dict.pth"), os.path.join(ep, "args.txt"), os.path.join(ep, "model_state_dict.pth.runtime.json"),
                      os.path.join(cd, "extract_query.npz"), os.path.join(cd, "extract_db.npz")):
                add(f)
            runs.append({"seed": s, "endpoint": ep, "stored_codes": cd, "code_name": cname(ep), "expect": expect(ep, 9)})
        man["controls"][k] = runs
    with open(out, "x") as f:
        json.dump(man, f, indent=1)
    print(out, sha(out), len(man["files"]), "files")


def load(mp, want):
    got = sha(mp); assert got == want, f"manifest sha {got} != {want}"
    m = json.load(open(mp)); bad = [p for p, h in m["files"].items() if not os.path.isfile(p) or sha(p) != h]
    assert not bad, f"changed / missing: {bad[:3]}"
    return m


def ctrl(m, msha):
    res = {"manifest_sha256": msha, "datasets": {}}; ok = True
    for k, K in CTRL_K.items():
        c = [r for r in m["controls"][k] if r["seed"] == 42][0]
        new = os.path.join(OFF, "ctrl", k, c["code_name"]); rr = {}
        rep = json.load(open(os.path.join(OFF, "ctrl", k, "encode_report.json")))
        rr["report_ok"] = rep["runs"] == [c["endpoint"]] and rep["limit"] == K and all(rep["splits"][s]["items"] == min(K, rep["splits"][s]["dataset_len"]) for s in ("query", "db"))
        rr["resolved_ok"], rr["resolved_reason"] = resolved_ok(rep, [c])
        for s in ("query", "db"):
            a, b = np.load(os.path.join(new, f"extract_{s}.npz")), np.load(os.path.join(c["stored_codes"], f"extract_{s}.npz"))
            n = a["base_indices"].shape[0]; assert n == min(K, b["base_indices"].shape[0])
            same_bi = int((a["base_indices"] == b["base_indices"][:n]).all(1).sum()); same_cb = int((a["codebook_indices"] == b["codebook_indices"][:n]).all(1).sum())
            rr[s] = {"rows": n, "paths_identical": bool(np.array_equal(a["image_paths"], b["image_paths"][:n])),
                     "labels_identical": bool(np.array_equal(a["multi_hot_labels"], b["multi_hot_labels"][:n])),
                     "base_rows_identical": same_bi, "codebook_rows_identical": same_cb,
                     "ok": bool(np.array_equal(a["image_paths"], b["image_paths"][:n]) and np.array_equal(a["multi_hot_labels"], b["multi_hot_labels"][:n])
                                and same_bi >= .999 * n and same_cb >= .999 * n)}
        rr["ok"] = rr["report_ok"] and rr["resolved_ok"] and rr["query"]["ok"] and rr["db"]["ok"]; ok &= rr["ok"]; res["datasets"][k] = rr
    res["pass"] = bool(ok); print(json.dumps(res, indent=1))
    if ok:
        with open(os.path.join(OFF, "ctrl_ok.json"), "x") as f:
            json.dump(res, f, indent=1)
    return ok


def encode(m, msha):
    res = {"manifest_sha256": msha, "ctrl_ok_sha256": sha(os.path.join(OFF, "ctrl_ok.json")), "runs": {}}; ok = True
    for k, t in m["targets"].items():
        cd = os.path.join(OFF, "codes", k); rep = json.load(open(os.path.join(cd, "encode_report.json")))
        rok = rep["runs"] == [r["endpoint"] for r in t["runs"]] and rep["limit"] == 0 and rep.get("tool") == "remote_test_codes" \
            and all(rep["splits"][s]["items"] == rep["splits"][s]["dataset_len"] for s in ("query", "db")) \
            and (rep["splits"]["query"]["items"], rep["splits"]["db"]["items"]) == tuple(EXPECT_N[k])
        rv, why = resolved_ok(rep, t["runs"]); res.setdefault("resolved", {})[k] = {"ok": rv, "reason": why, "entries": rep.get("resolved")}; ok &= rv
        for r in t["runs"]:
            rr = {"report_ok": bool(rok)}
            for s, n in zip(("query", "db"), EXPECT_N[k]):
                p = os.path.join(cd, r["code_name"], f"extract_{s}.npz"); z = np.load(p); bi = z["base_indices"]
                rr[s] = {"sha256": sha(p), "N": int(bi.shape[0]),
                         "ok": bool(bi.shape == (n, 15) and bi.min() >= 0 and bi.max() <= 3 and z["codebook_indices"].shape == (n, 5)
                                    and len(z["image_paths"]) == n and len(set(z["image_paths"].tolist())) == n and z["multi_hot_labels"].shape[0] == n)}
            rr["ok"] = rr["report_ok"] and rr["query"]["ok"] and rr["db"]["ok"]; ok &= rr["ok"]; res["runs"][r["code_name"]] = rr
        pins = {l.split("  ", 1)[1].rstrip("\n"): l.split("  ", 1)[0] for l in open(os.path.join(T, "PINS_CPDT.txt"))}
        lf = rep.get("loaded_files") or []; unp = [f for f in lf if pins.get(f) != sha(f)]
        res.setdefault("loaded_files", {})[k] = {"n": len(lf), "unpinned_or_changed": unp}; ok &= bool(lf) and not unp
    res["pass"] = bool(ok); print(json.dumps({"pass": ok, "n_runs": len(res["runs"]), "bad": [n for n, r in res["runs"].items() if not r["ok"]]}))
    if ok:
        with open(os.path.join(OFF, "encode_ok.json"), "x") as f:
            json.dump(res, f, indent=1)
    return ok


def score(m, msha):
    res = {"manifest_sha256": msha, "encode_ok_sha256": sha(os.path.join(OFF, "encode_ok.json")), "datasets": {}}; ok = True
    for k, t in m["targets"].items():
        sp = os.path.join(OFF, "score", f"score_{k}_gf.json"); s = json.load(open(sp))
        by = {cname(str(r["run"])): r for r in s["runs"]}
        want = [r["code_name"] for r in t["runs"]] + [r["code_name"] for r in m["controls"].get(k, [])]
        rr = {"sha256": sha(sp), "policy": s.get("projection_policy"), "scored_all": sorted(by) == sorted(want),
              "no_proj_failure": all(all(int(v or 0) == 0 for v in (by[n].get("proj_failed") or [1])) for n in want if n in by)}
        if k in m["controls"]:
            st = {int(x["seed"]): x for x in json.load(open(STORED[k]))["ours_on"]}
            rr["current_rescore"] = {r["seed"]: {"rescored": by[r["code_name"]]["bio_mAP_at_R"], "stored": st[r["seed"]]["mAP_at_R"],
                                                 "abs_diff": abs(float(by[r["code_name"]]["bio_mAP_at_R"]) - float(st[r["seed"]]["mAP_at_R"])),
                                                 "abs_diff_unique": abs(float(by[r["code_name"]]["bio_unique_db"]) - float(st[r["seed"]]["db_U_over_N"]))}
                                     for r in m["controls"][k] if r["code_name"] in by}
            rr["current_ok"] = len(rr["current_rescore"]) == 3 and all(v["abs_diff"] <= 1e-6 and v["abs_diff_unique"] <= 1e-9 for v in rr["current_rescore"].values())
        else:
            rr["current_ok"] = True
        rr["ok"] = bool(rr["scored_all"] and rr["no_proj_failure"] and rr["current_ok"] and "global" in str(rr["policy"]).lower()); ok &= rr["ok"]
        res["datasets"][k] = rr
    res["pass"] = bool(ok); print(json.dumps({k: {x: v[x] for x in ("scored_all", "no_proj_failure", "current_ok", "ok")} for k, v in res["datasets"].items()}))
    if ok:
        with open(os.path.join(OFF, "score_ok.json"), "x") as f:
            json.dump(res, f, indent=1)
    return ok


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "manifest":
        build(sys.argv[2]); sys.exit(0)
    m = load(sys.argv[2], sys.argv[3])
    if cmd == "entry":
        print("entry OK", len(m["files"]), "files"); sys.exit(0)
    sys.exit(0 if {"ctrl": ctrl, "encode": encode, "score": score}[cmd](m, sys.argv[3]) else 1)
