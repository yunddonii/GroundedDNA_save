"""(2026-12-03, ROT official stage) copy of stageCPDT/cpdt_verify.py (diff rot_verify_vs_cpdt_verify.diff): frozen manifest + phase
gates for CPD + RO seed 42 (3 refit runs x endpoints P and L). Reads no official metric value. Changes: targets = 3 runs x (P, L) instead
of 9 x 1; the expected-args rule against the RO validation run; reference inputs of part C (CPD official codes, interpretability files);
the six official setting1 population lists bound by sha (post-review 1); a static check; an interp gate. ctrl / encode / score keep the
CPDT conditions.
ACCESS BOUNDARY (post-review 2): 'manifest', 'static', 'entry' and every gate hash the bytes of official artefacts -- the six setting1
test.txt / database.txt lists, the stored CPDT / stageT official codes and comparison records -- without parsing any value. That IS
official access. These commands run only inside the released sequence, after the refit has finished: manifest -> static -> MAN_SHA
substitution -> plan -> one 'all' launch. Only 'template' (reads no file) and the synthetic-fixture tests run before the release.
Usage:
  rot_verify.py template OUT.json                 the manifest's shape with __FILL__ placeholders (reads no file)
  rot_verify.py manifest OUT.json CELLS_OK.json   [released sequence] build the manifest (exclusive create) from the finished refit
                                                   (stageROT/refit cells_ok): per dataset the one run dir of the refit tag, args rule at
                                                   P and L, sidecar expectations, PC files (pass), the six population lists, stored
                                                   records and reference codes (sha of the bytes), part-C files, PINS_ROT.txt
  rot_verify.py static MANIFEST SHA                [released sequence] structure (3 x P/L, names unique, expect epochs), the args rule
                                                   re-applied to every bound args.txt, PCs pass, EXACTLY the six population lists bound
                                                   with matching sha and resolved by every endpoint's args, every file rehashed
  rot_verify.py entry MANIFEST SHA                 [released sequence] rehash every listed file; exit 1 on any change
  rot_verify.py ctrl | encode | score MANIFEST SHA  as cpdt_verify (encode: 2 endpoints per dataset)
  rot_verify.py interp MANIFEST SHA                part-C outputs complete: SR for 3 datasets x every expected model, population sizes =
                                                   the encode sizes, CS for COCO x every expected model with G3 pass -> interp_ok.json"""
import glob, hashlib, json, os, re, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; T = os.path.join(TD, "stageROT/official")
OFF = os.environ.get("ROT_OFF_TEST") or os.path.join(T, "out/official")   # ROT_OFF_TEST: scratch fixtures only (tests)
R = "/home/yschoi/GroundedDNA/result"; SUF = "+bs+64+e+60+proj_lr+0.001"; L_EP = 59
# dataset key -> (dataset, refit tag, P epoch, short name, RO validation tag)
DS = {"mscoco": ("MSCOCO", "td1_coco_V6c1fK64apG0PSLT10W15CPDRORF_N59_s42", 44, "coco", "td1_coco_V6c1fK64apG0PSLT10W15CPDXBRO_N59_s42"),
      "nuswide": ("NUSWIDE", "td1_nus_V6fK64apG0PSCPDRORF_N59_s42", 9, "nus", "td1_nus_V6fK64apG0PSCPDXBRO_N59_s42"),
      "flickr25k": ("Flickr25k", "td1_flickr_V6fK64apG0PSCPDRORF_N59_s42", 9, "flickr", "td1_flickr_V6fK64apG0PSCPDXBRO_N59_s42")}
EXPECT_N = {"mscoco": (5000, 107218), "nuswide": (2100, 193734), "flickr25k": (2000, 23000)}
CUR = {"nuswide": ("td1_nus_V6fK64apG0PSRF_N9", "nus"), "flickr25k": ("td1_flickr_V6fK64apG0PSRF_N9", "flickr")}
CPD = {"mscoco": ("td1_coco_V6c1fK64apG0PSLT10W15CPDRF_N44", 44), "nuswide": ("td1_nus_V6fK64apG0PSCPDRF_N9", 9),
       "flickr25k": ("td1_flickr_V6fK64apG0PSCPDRF_N9", 9)}
CTRL_K = {"nuswide": 2100, "flickr25k": 2000}
STORED = {k: os.path.join(TD, f"stageT/out/terminal_compare_{v[3]}.json") for k, v in DS.items()}
# (post-review 1) the evaluation population = the exact lists the encoder (dataloaders.ImgRtvDataset: <dataset_dir>/<dataset>/setting1/
# {test,database}.txt with every run's dataset_dir) and rot_interp (sr_data.SETTING1) open; bound by sha in the manifest, required by static.
DATASET_ROOT = "/home/yschoi/GroundedDNA/dataset"


def pop_lists(root):
    return [os.path.join(root, DS[k][0], "setting1", f) for k in DS for f in ("test.txt", "database.txt")]


POP_LISTS = pop_lists(DATASET_ROOT)
CPDT_OFF = os.path.join(TD, "stageCPDT/out/official")
CPDT_COMPARE = {k: os.path.join(CPDT_OFF, "compare", f"compare_{k}.json") for k in DS}
PCS = {k: f"pc/pc_{v[3]}_cpdxbro_s42_e059.json" for k, v in DS.items()}
INTERP_FILES = [os.path.join(TD, "stageSR", f) for f in ("lexicon_action.txt", "lexicon_place.txt")] + \
    [f"/home/yschoi/gdna_downloads/coco_captions_2014_20261125/extracted/captions_{s}2014.json" for s in ("train", "val")] + \
    ["/home/yschoi/GroundedDNA/dataset/MSCOCO/annotations/instances_val2014.json",
     "/home/yschoi/.cache/huggingface/hub/models--sentence-transformers--all-mpnet-base-v2/snapshots/e8c3b32edf5434bc2275fc9bab85f82640a19130/model.safetensors"]
# expected-args rule (fixed before the refit finished): the refit's args.txt may differ from the RO validation run's (CPDXBRO_N59_s42)
# ONLY in the run-identity keys and the four refit / val-split keys CPDT changed (CPDRF vs CPDXB), with exactly these values.
IDENT = {"tag", "date", "save_result_path", "save_log_path", "save_model_state_path"}
REFIT = {"val_split_ratio": "0.0", "selection_mode": "refit", "evaluation": "False", "final_epoch_eval": "True"}
WANT = {"free_router_readout": "per_slot_lowrank", "free_router_readout_rank": "192", "routing_sparse_ot_teacher_only": "False",
        "routing_plan_detach_pool": "True", "free_router": "anchors", "use_gumbel_softmax": "False", "hash_target_mode": "siglip_cos",
        "num_semantic_parts": "5", "random_seed": "42", "stop_after_epoch": "59", "epoch": "60", "lr_schedule_horizon": "60",
        "epoch_checkpoint_every": "5", "codon_input_mix": "top1"}
RX = re.compile(r"^(\S+?)-{2,}(\S.*)$")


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


def args_txt(p):
    a = {}
    for ln in open(p):
        m_ = RX.match(ln.rstrip("\n"))
        if m_:
            a[m_.group(1)] = m_.group(2)
    return a


def args_rule(refit_args, val_args, k):
    """[] when the refit args.txt obeys the rule against the RO validation run's args.txt, else the list of violations."""
    a, v = args_txt(refit_args), args_txt(val_args); bad = []
    changed = {x for x in set(a) | set(v) if a.get(x) != v.get(x)}
    extra = sorted(changed - IDENT - set(REFIT))
    if extra:
        bad.append(f"keys changed outside the rule: {extra}")
    for x, want in {**REFIT, **WANT}.items():
        if a.get(x) != want:
            bad.append(f"{x} = {a.get(x)!r}, want {want!r}")
    if a.get("tag") != f"['{DS[k][1]}']":
        bad.append(f"tag {a.get('tag')!r}")
    if a.get("dataset") != DS[k][0]:
        bad.append(f"dataset {a.get('dataset')!r}")
    if v.get("tag") != f"['{DS[k][4]}']" or v.get("val_split_ratio") != "0.1":
        bad.append("the comparison file is not the RO validation run")
    return bad


def expect(ep, stop):
    """The operating point the endpoint must resolve to: the sidecar (model_state_dict.pth.runtime.json, the file resolve_inference_epoch
    reads) must describe this checkpoint (sha) at epoch = the fixed stop; its effective epsilon must equal the annealed value from the
    run's own args at that epoch (no legacy fallback: a missing sidecar fails the build)."""
    sc = json.load(open(os.path.join(ep, "model_state_dict.pth.runtime.json"))); a = args_txt(os.path.join(ep, "args.txt"))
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


def wiring_ok(rep, runs):
    """encode_report 'wiring' (remote_test_codes change a): per endpoint, RO per-slot readout built and loaded (w_c [4,192,768],
    w_o [4,768,192], no w_v)."""
    ws = rep.get("wiring") or []
    if [w.get("endpoint") for w in ws] != [r["endpoint"] for r in runs]:
        return False, "wiring endpoints differ"
    for w in ws:
        t = w.get("router_tensors") or {}
        if not (w.get("router_readout") == w.get("model_free_router_readout") == "per_slot_lowrank" and w.get("router_rank") == 192
                and t.get("w_c") == [4, 192, 768] and t.get("w_o") == [4, 768, 192] and "w_v" not in t):
            return False, f"readout wiring differs for {w.get('endpoint')}"
    return True, "ok"


def build(out, cells_ok):
    cells = json.load(open(cells_ok)); assert cells.get("mode") == "cells", cells_ok
    man = {"scope": "ROT official stage: CPD + RO seed 42 refit, endpoints P and L (task 2026-12-03)", "files": {}, "targets": {}, "controls": {},
           "reference_cpd": {}, "expect_n": EXPECT_N, "outputs": OFF, "ctrl_k": CTRL_K, "endpoint_rule": "reported model L = e059 (fixed from "
           "stageRO/score/out/RO_VERDICT_CPDXB.md); P = COCO e044, NUS / Flickr e009 reported as well; no selection after any test value",
           "args_rule": {"ident": sorted(IDENT), "refit": REFIT, "want": WANT}, "interp_files": INTERP_FILES, "stored": {}}

    def add(p):
        man["files"][p] = sha(p)
    add(cells_ok); add(os.path.join(T, "PINS_ROT.txt"))
    for p in POP_LISTS:            # official population lists: bytes hashed here (official access; released sequence only)
        add(p)
    man["population_lists"] = list(POP_LISTS)
    for f in INTERP_FILES:
        add(f)
    for k, (dname, tag, P, short, vtag) in DS.items():
        d = one_dir(os.path.join(R, f"*_{tag}{SUF}")); vd = one_dir(os.path.join(R, f"*_{vtag}{SUF}"))
        assert any(c.get("dir") == d and c.get("tag") == tag and c.get("ok") is True for c in cells["cells"]), (d, "not a passing refit cell")
        va = os.path.join(vd, "args.txt"); add(va); runs = []
        for role, stop in (("P", P), ("L", L_EP)):
            ep = os.path.join(d, "epoch_ckpt", f"e{stop:03d}")
            for f in ("model_state_dict.pth", "args.txt", "model_state_dict.pth.runtime.json"):
                add(os.path.join(ep, f))
            bad = args_rule(os.path.join(ep, "args.txt"), va, k); assert not bad, (ep, bad)
            assert sha(os.path.join(ep, "args.txt")) == sha(os.path.join(d, "args.txt")), (ep, "endpoint args.txt differs from the run's")
            runs.append({"seed": 42, "role": role, "endpoint": ep, "code_name": cname(ep), "expect": expect(ep, stop)})
        man["targets"][k] = {"dataset": dname, "run_dir": d, "validation_args": va, "runs": runs}
        pc = json.load(open(os.path.join(T, PCS[k]))); assert pc["pass"] is True, PCS[k]; add(os.path.join(T, PCS[k]))
        add(STORED[k]); add(CPDT_COMPARE[k]); man["stored"][k] = {"terminal_compare": STORED[k], "cpdt_compare": CPDT_COMPARE[k]}
        stem, stop = CPD[k]; refs = []
        for s in (42, 43, 44):   # CPD official codes of CPDT (reference rows of part C), bytes bound here
            cd = one_dir(os.path.join(R, f"*_{stem}_s{s}{SUF}")); ep = os.path.join(cd, "epoch_ckpt", f"e{stop:03d}")
            code = os.path.join(CPDT_OFF, "codes", k, cname(ep)); assert os.path.isdir(code), code
            for f in ("extract_query.npz", "extract_db.npz"):
                add(os.path.join(code, f))
            refs.append({"seed": s, "endpoint": ep, "codes": code, "code_name": cname(ep)})
        man["reference_cpd"][k] = refs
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


def template(out):
    """The manifest's shape before the refit exists: every path pattern the builder will resolve and bind, sha256 = __FILL__. Reads no file."""
    F = "__FILL__"; t = {"status": "TEMPLATE (built by rot_verify.py template; the real manifest is written by 'manifest' after the refit)",
                         "files": {"<CELLS_OK.json of stageROT/refit>": F, os.path.join(T, "PINS_ROT.txt"): F, **{f: F for f in POP_LISTS},
                                   **{f: F for f in INTERP_FILES}},
                         "population_lists": list(POP_LISTS),
                         "access": "building, static, entry and plan hash official lists / stored official codes and records = official "
                                   "access; released sequence only: manifest -> static -> MAN_SHA -> plan -> one all launch",
                         "targets": {}, "controls": {}, "reference_cpd": {}, "expect_n": EXPECT_N, "outputs": OFF, "ctrl_k": CTRL_K,
                         "args_rule": {"ident": sorted(IDENT), "refit": REFIT, "want": WANT}}
    for k, (dname, tag, P, short, vtag) in DS.items():
        d = os.path.join(R, f"<one dir>*_{tag}{SUF}")
        t["targets"][k] = {"dataset": dname, "run_dir": d, "validation_args": os.path.join(R, f"<one dir>*_{vtag}{SUF}", "args.txt"),
                           "runs": [{"seed": 42, "role": role, "endpoint": os.path.join(d, "epoch_ckpt", f"e{e:03d}"),
                                     "files": ["model_state_dict.pth", "args.txt", "model_state_dict.pth.runtime.json"], "expect": {"epoch": e, "ckpt_sha256": F}}
                                    for role, e in (("P", P), ("L", L_EP))],
                           "pc": os.path.join(T, PCS[k]), "stored": [STORED[k], CPDT_COMPARE[k]]}
        t["reference_cpd"][k] = [os.path.join(CPDT_OFF, "codes", k, f"<run of *_{CPD[k][0]}_s{s}{SUF}>__e{CPD[k][1]:03d}", "extract_{query,db}.npz") for s in (42, 43, 44)]
    for k, (stem, sub) in CUR.items():
        t["controls"][k] = [{"endpoint": os.path.join(R, f"<one dir>*_{stem}_s{s}{SUF}", "epoch_ckpt", "e009"),
                             "stored_codes": os.path.join(TD, "stageT/codes_refit_nf", sub, "<code_name>")} for s in (42, 43, 44)]
    with open(out, "x") as f:
        json.dump(t, f, indent=1)
    print(out)


def load(mp, want):
    got = sha(mp); assert got == want, f"manifest sha {got} != {want}"
    m = json.load(open(mp)); bad = [p for p, h in m["files"].items() if not os.path.isfile(p) or sha(p) != h]
    assert not bad, f"changed / missing: {bad[:3]}"
    return m


def static(m, msha):
    """No official data: structure + args rule on the bound files + PCs (load() already rehashed every file)."""
    bad = []
    if sorted(m["targets"]) != sorted(DS):
        bad.append("target datasets")
    names = []
    for k, t in m["targets"].items():
        rs = t["runs"]
        if [r["role"] for r in rs] != ["P", "L"] or [r["expect"]["epoch"] for r in rs] != [DS[k][2], L_EP]:
            bad.append(f"{k}: endpoints {[(r.get('role'), r['expect'].get('epoch')) for r in rs]}")
        for r in rs:
            names.append(r["code_name"])
            if not r["endpoint"].endswith(f"/epoch_ckpt/e{r['expect']['epoch']:03d}") or cname(r["endpoint"]) != r["code_name"] or r["seed"] != 42:
                bad.append(f"{k}: endpoint naming {r['endpoint']}")
            if r["endpoint"] + "/args.txt" not in m["files"]:
                bad.append(f"{k}: args.txt not bound")
            else:
                v = args_rule(r["endpoint"] + "/args.txt", t["validation_args"], k)
                bad += [f"{k} {r['role']}: {x}" for x in v]
            if os.path.dirname(os.path.dirname(r["endpoint"])) != t["run_dir"] or f"_{DS[k][1]}{SUF}" not in t["run_dir"]:
                bad.append(f"{k}: run dir")
        if json.load(open(os.path.join(T, PCS[k])))["pass"] is not True:
            bad.append(f"{k}: PC not passing")
        if len(m["reference_cpd"].get(k, [])) != 3:
            bad.append(f"{k}: reference CPD codes")
    if len(set(names)) != len(names) or len(names) != 6:
        bad.append("code names not 6 unique")
    if sorted(m["controls"]) != sorted(CUR) or any(len(v) != 3 for v in m["controls"].values()):
        bad.append("controls")
    if not all(f in m["files"] for f in INTERP_FILES):
        bad.append("part-C files not bound")
    bad += population_bad(m)
    print(json.dumps({"static": "OK" if not bad else "FAIL", "bad": bad}))
    return not bad


def population_bad(m):
    """(post-review 1) exactly the six population lists, each bound with its current sha, and every target / control endpoint's args.txt
    resolving its dataset's two lists. A missing or an extra list (any bound test.txt / database.txt / train.txt or file in a setting1
    directory) is a refusal."""
    bad = []
    listed = sorted(p for p in m["files"] if os.path.basename(p) in ("test.txt", "database.txt", "train.txt")
                    or os.path.basename(os.path.dirname(p)) == "setting1")
    if listed != sorted(POP_LISTS):
        bad.append(f"population lists bound {listed} != required {sorted(POP_LISTS)}")
    if m.get("population_lists") != list(POP_LISTS):
        bad.append("manifest population_lists != the required six")
    for p in POP_LISTS:
        if p not in m["files"] or not os.path.isfile(p) or sha(p) != m["files"][p]:
            bad.append(f"population list {p}: missing or sha differs")
    eps = [r["endpoint"] for t in m["targets"].values() for r in t["runs"]] + [r["endpoint"] for v in m["controls"].values() for r in v]
    for ep in eps:
        a = args_txt(os.path.join(ep, "args.txt"))
        for f in ("test.txt", "database.txt"):
            if os.path.join(a.get("dataset_dir", ""), a.get("dataset", ""), "setting1", f) not in POP_LISTS:
                bad.append(f"{ep}: resolves a {f} outside the six lists")
    return bad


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
        wv, wwhy = wiring_ok(rep, t["runs"]); res.setdefault("wiring", {})[k] = {"ok": wv, "reason": wwhy}; ok &= wv
        for r in t["runs"]:
            rr = {"report_ok": bool(rok)}
            for s, n in zip(("query", "db"), EXPECT_N[k]):
                p = os.path.join(cd, r["code_name"], f"extract_{s}.npz"); z = np.load(p); bi = z["base_indices"]
                rr[s] = {"sha256": sha(p), "N": int(bi.shape[0]),
                         "ok": bool(bi.shape == (n, 15) and bi.min() >= 0 and bi.max() <= 3 and z["codebook_indices"].shape == (n, 5)
                                    and len(z["image_paths"]) == n and len(set(z["image_paths"].tolist())) == n and z["multi_hot_labels"].shape[0] == n)}
            rr["ok"] = rr["report_ok"] and rr["query"]["ok"] and rr["db"]["ok"]; ok &= rr["ok"]; res["runs"][r["code_name"]] = rr
        pins = {l.split("  ", 1)[1].rstrip("\n"): l.split("  ", 1)[0] for l in open(os.path.join(T, "PINS_ROT.txt"))}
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


def interp_models(m, k):
    """part-C model list of one dataset, in order: RO P, RO L, CPD s42 / s43 / s44 (P), CURRENT s42 / s43 / s44 (P; NUS / Flickr)."""
    out = [(f"RO_{r['role']}", os.path.join(OFF, "codes", k, r["code_name"])) for r in m["targets"][k]["runs"]]
    out += [(f"CPD_s{r['seed']}_P", r["codes"]) for r in m["reference_cpd"][k]]
    out += [(f"CURRENT_s{r['seed']}_P", r["stored_codes"]) for r in m["controls"].get(k, [])]
    return out


def interp(m, msha):
    res = {"manifest_sha256": msha, "score_ok_sha256": sha(os.path.join(OFF, "score_ok.json")), "datasets": {}}; ok = True
    for k, (_, _, _, short, _) in DS.items():
        p = os.path.join(OFF, "interp", f"sr_{short}.json"); r = {}
        s = json.load(open(p)); want = [n for n, _ in interp_models(m, k)]
        r["sr_sha256"] = sha(p); r["sr_models"] = list(s["models"]) == want and all(s["models"][n].get("status") == "scored" for n in ("RO_P", "RO_L"))
        r["unavailable"] = {n: v.get("reason") for n, v in s["models"].items() if v.get("status") != "scored"}
        r["sr_population"] = (s["population"]["kind"], s["population"]["n_query"], s["population"]["n_gallery"]) == ("official", *EXPECT_N[k])
        r["sr_inputs"] = all((s["models"].get(n) or {}).get("codes", {}).get("input") == d for n, d in interp_models(m, k))
        if k == "mscoco":
            p = os.path.join(OFF, "interp", "cs_coco.json"); c = json.load(open(p)); want_c = [n for n, _ in interp_models(m, k)]
            r["cs_sha256"] = sha(p); r["cs_models"] = (list(c["models"]) == want_c and c["G3"]["pass"] is True
                                                       and all(c["models"][n].get("status") == "scored" for n in ("RO_P", "RO_L")))
            r["cs_unavailable"] = {n: v.get("reason") for n, v in c["models"].items() if v.get("status") != "scored"}
            r["cs_population"] = (c["population"]["kind"], c["population"]["n_query"], c["population"]["n_gallery"]) == ("official", *EXPECT_N[k])
            r["cs_established"] = c["established"]
        r["ok"] = all(v for x, v in r.items() if x not in ("sr_sha256", "cs_sha256", "cs_established", "unavailable", "cs_unavailable"))
        ok &= r["ok"]; res["datasets"][k] = r
    res["pass"] = bool(ok); print(json.dumps({k: v["ok"] for k, v in res["datasets"].items()}))
    if ok:
        with open(os.path.join(OFF, "interp_ok.json"), "x") as f:
            json.dump(res, f, indent=1)
    return ok


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "manifest":
        build(sys.argv[2], sys.argv[3]); sys.exit(0)
    if cmd == "template":
        template(sys.argv[2]); sys.exit(0)
    m = load(sys.argv[2], sys.argv[3])
    if cmd == "entry":
        print("entry OK", len(m["files"]), "files"); sys.exit(0)
    sys.exit(0 if {"static": static, "ctrl": ctrl, "encode": encode, "score": score, "interp": interp}[cmd](m, sys.argv[3]) else 1)
