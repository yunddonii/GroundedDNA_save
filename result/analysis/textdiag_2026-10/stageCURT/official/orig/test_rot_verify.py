"""(2026-12-03) rot_verify gate / builder tests on synthetic fixtures (no official data). Adapted from stageCPDT/tests/test_cpdt_verify.py
(ctrl / encode / score: one positive and one negative per condition, now 3 datasets x (P, L)) plus the new parts: the expected-args rule,
the manifest builder end to end on a fake result tree, the static check, the readout-wiring condition and the interp gate."""
import hashlib, json, os, shutil, sys
import numpy as np, pytest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import rot_verify as V  # noqa: E402
N = {"mscoco": (6, 10), "nuswide": (5, 9), "flickr25k": (4, 8)}
PEP = {"mscoco": 44, "nuswide": 9, "flickr25k": 9}


def EXP(s, ep=9):
    return {"epoch": ep, "effective_sinkhorn_epsilon": 0.1, "sinkhorn_schedule_horizon": 10, "ckpt_sha256": f"{s:064d}"}


def RES(runs):
    return [{"endpoint": r["endpoint"], "load_run_epoch": r["expect"]["epoch"], "model_current_epoch": r["expect"]["epoch"], "model_sinkhorn_epsilon": 0.1,
             "resolved_epoch": r["expect"]["epoch"], "source": "checkpoint_metadata", "effective_sinkhorn_epsilon": 0.1, "sinkhorn_schedule_horizon": 10,
             "checkpoint_sha256": r["expect"]["ckpt_sha256"], "annealing": True} for r in runs]


def WIR(runs):
    return [{"endpoint": r["endpoint"], "router_readout": "per_slot_lowrank", "model_free_router_readout": "per_slot_lowrank", "router_rank": 192,
             "router_tensors": {"queries": [4, 768], "w_k": [768, 768], "w_c": [4, 192, 768], "w_o": [4, 768, 192], "norm.weight": [768], "norm.bias": [768]}}
            for r in runs]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def npz(p, n, seed=0, paths=None):
    rng = np.random.default_rng(seed); os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, base_indices=rng.integers(0, 4, (n, 15)), codebook_indices=rng.integers(0, 64, (n, 5)),
             image_paths=np.asarray(paths if paths is not None else [f"/x/img_{seed}_{i}.jpg" for i in range(n)]), multi_hot_labels=rng.integers(0, 2, (n, 3)))


@pytest.fixture
def env(tmp_path, monkeypatch):
    off = tmp_path / "off"; off.mkdir(); t = tmp_path / "T"; t.mkdir()
    pin_target = tmp_path / "lib.py"; pin_target.write_text("x = 1\n")
    (t / "PINS_ROT.txt").write_text(f"{sha(pin_target)}  {pin_target}\n")
    monkeypatch.setattr(V, "OFF", str(off)); monkeypatch.setattr(V, "T", str(t)); monkeypatch.setattr(V, "EXPECT_N", N)
    monkeypatch.setattr(V, "CTRL_K", {"nuswide": 3, "flickr25k": 3})
    m = {"targets": {}, "controls": {}, "files": {}, "reference_cpd": {}}
    for k in N:
        m["targets"][k] = {"dataset": k, "runs": [{"seed": 42, "role": role, "endpoint": f"/r/{k}_s42+x/epoch_ckpt/e{ep:03d}", "code_name": f"{k}_s42+x__e{ep:03d}",
                                                   "expect": EXP(42 + i, ep)} for i, (role, ep) in enumerate((("P", PEP[k]), ("L", 59)))]}
        assert all(V.cname(r["endpoint"]) == r["code_name"] for r in m["targets"][k]["runs"])
        m["reference_cpd"][k] = [{"seed": s, "codes": str(tmp_path / "cpd" / k / f"cpd_{s}"), "code_name": f"cpd_{s}"} for s in (42, 43, 44)]
    stored = {}
    for k in ("nuswide", "flickr25k"):
        runs = []
        for s in (42, 43, 44):
            cd = tmp_path / "stored" / k / f"cur_{k}_s{s}__e009"
            for sp, n in zip(("query", "db"), N[k]):
                npz(str(cd / f"extract_{sp}.npz"), n, seed=s * 10 + (sp == "db"))
            runs.append({"seed": s, "endpoint": f"/c/cur_{k}_s{s}+x/epoch_ckpt/e009", "stored_codes": str(cd), "code_name": f"cur_{k}_s{s}+x__e009", "expect": EXP(s)})
        assert all(V.cname(r["endpoint"]) == r["code_name"] for r in runs); m["controls"][k] = runs
        sp = tmp_path / f"stored_{k}.json"; sp.write_text(json.dumps({"ours_on": [{"seed": s, "mAP_at_R": .8 + s / 1000, "db_U_over_N": .2} for s in (42, 43, 44)]}))
        stored[k] = str(sp)
    monkeypatch.setattr(V, "STORED", stored)
    return {"off": off, "t": t, "m": m, "pin_target": pin_target, "tmp": tmp_path}


# ------------------------------------------------------------------ ctrl (unchanged conditions)
def mk_ctrl(e, mutate=None):
    for k in ("nuswide", "flickr25k"):
        c = e["m"]["controls"][k][0]; od = e["off"] / "ctrl" / k / c["code_name"]
        for sp in ("query", "db"):
            z = dict(np.load(os.path.join(c["stored_codes"], f"extract_{sp}.npz")))
            z = {kk: v[:3] for kk, v in z.items()}
            if mutate and mutate[0] == k and mutate[1] == sp:
                mutate[2](z)
            os.makedirs(od, exist_ok=True); np.savez(od / f"extract_{sp}.npz", **z)
        rep = {"runs": [c["endpoint"]], "limit": 3, "resolved": RES([c]), "splits": {sp: {"items": 3, "dataset_len": n} for sp, n in zip(("query", "db"), N[k])}}
        if mutate and mutate[0] == k and mutate[1] == "report":
            mutate[2](rep)
        (e["off"] / "ctrl" / k / "encode_report.json").write_text(json.dumps(rep))


def test_ctrl_pass(env):
    mk_ctrl(env); assert V.ctrl(env["m"], "s") and (env["off"] / "ctrl_ok.json").exists()


@pytest.mark.parametrize("mut", [
    ("nuswide", "query", lambda z: z.__setitem__("image_paths", np.asarray(["/other"] + list(z["image_paths"][1:])))),
    ("flickr25k", "db", lambda z: z.__setitem__("multi_hot_labels", 1 - z["multi_hot_labels"])),
    ("nuswide", "db", lambda z: z["base_indices"].__setitem__((0, 0), (z["base_indices"][0, 0] + 1) % 4)),
    ("flickr25k", "report", lambda r: r.__setitem__("runs", ["/wrong"])),
    ("nuswide", "report", lambda r: r["resolved"][0].__setitem__("model_current_epoch", 8)),
])
def test_ctrl_negative(env, mut):
    mk_ctrl(env, mut); assert not V.ctrl(env["m"], "s") and not (env["off"] / "ctrl_ok.json").exists()


# ------------------------------------------------------------------ encode (2 endpoints per dataset, + wiring)
def mk_enc(e, mutate=None):
    (e["off"] / "ctrl_ok.json").write_text("{}")
    for k, t in e["m"]["targets"].items():
        cd = e["off"] / "codes" / k
        for i, r in enumerate(t["runs"]):
            for sp, n in zip(("query", "db"), N[k]):
                npz(str(cd / r["code_name"] / f"extract_{sp}.npz"), n, seed=i)
        rep = {"tool": "remote_test_codes", "runs": [r["endpoint"] for r in t["runs"]], "limit": 0, "loaded_files": [str(e["pin_target"])],
               "resolved": RES(t["runs"]), "wiring": WIR(t["runs"]), "splits": {sp: {"items": n, "dataset_len": n} for sp, n in zip(("query", "db"), N[k])}}
        if mutate and mutate[0] == k:
            mutate[1](e, cd, t, rep)
        (cd / "encode_report.json").write_text(json.dumps(rep))


def test_encode_pass(env):
    mk_enc(env); assert V.encode(env["m"], "s") and (env["off"] / "encode_ok.json").exists()


def _wv(e, cd, t, rep):
    rep["wiring"][1]["router_tensors"]["w_v"] = [768, 768]


@pytest.mark.parametrize("mut", [
    ("nuswide", lambda e, cd, t, rep: npz(str(cd / t["runs"][1]["code_name"] / "extract_db.npz"), N["nuswide"][1] - 1)),
    ("mscoco", lambda e, cd, t, rep: rep.__setitem__("runs", list(reversed(rep["runs"])))),
    ("flickr25k", lambda e, cd, t, rep: rep.__setitem__("limit", 64)),
    ("mscoco", lambda e, cd, t, rep: rep.__setitem__("loaded_files", [])),
    ("nuswide", lambda e, cd, t, rep: rep["resolved"][1].__setitem__("resolved_epoch", 9)),
    ("flickr25k", lambda e, cd, t, rep: rep["resolved"].pop()),
    ("mscoco", lambda e, cd, t, rep: rep["wiring"][0].__setitem__("router_readout", "shared")),
    ("nuswide", lambda e, cd, t, rep: rep["wiring"][1].__setitem__("router_rank", 96)),
    ("flickr25k", _wv),
    ("mscoco", lambda e, cd, t, rep: rep["wiring"][1]["router_tensors"].pop("w_o")),
    ("nuswide", lambda e, cd, t, rep: rep.pop("wiring")),
    ("flickr25k", lambda e, cd, t, rep: rep["wiring"].reverse()),
])
def test_encode_negative(env, mut):
    mk_enc(env, mut); assert not V.encode(env["m"], "s") and not (env["off"] / "encode_ok.json").exists()


# ------------------------------------------------------------------ score (unchanged conditions)
def mk_score(e, mutate=None):
    (e["off"] / "encode_ok.json").write_text("{}"); (e["off"] / "score").mkdir()
    for k, t in e["m"]["targets"].items():
        st = {x["seed"]: x for x in json.load(open(V.STORED[k]))["ours_on"]} if k in V.STORED else {}
        runs = [{"run": r["endpoint"], "bio_mAP_at_R": .7, "bio_unique_db": .3, "proj_failed": [0, 0]} for r in t["runs"]]
        runs += [{"run": r["endpoint"], "bio_mAP_at_R": st[r["seed"]]["mAP_at_R"], "bio_unique_db": st[r["seed"]]["db_U_over_N"], "proj_failed": [0, 0]}
                 for r in e["m"]["controls"].get(k, [])]
        s = {"runs": runs, "projection_policy": "dp_base_hamming_global_first_v1"}
        if mutate and mutate[0] == k:
            mutate[1](s)
        (e["off"] / "score" / f"score_{k}_gf.json").write_text(json.dumps(s))


def test_score_pass(env):
    mk_score(env); assert V.score(env["m"], "s") and (env["off"] / "score_ok.json").exists()


@pytest.mark.parametrize("mut", [
    ("nuswide", lambda s: s["runs"][-1].__setitem__("bio_mAP_at_R", s["runs"][-1]["bio_mAP_at_R"] + 2e-6)),
    ("mscoco", lambda s: s["runs"].pop(1)),
    ("flickr25k", lambda s: s.__setitem__("projection_policy", "dp_base_hamming_v1")),
])
def test_score_negative(env, mut):
    mk_score(env, mut); assert not V.score(env["m"], "s") and not (env["off"] / "score_ok.json").exists()


# ------------------------------------------------------------------ interp gate
def mk_interp(e, mutate=None):
    (e["off"] / "score_ok.json").write_text("{}"); d = e["off"] / "interp"; d.mkdir()
    for k, (_, _, _, short, _) in V.DS.items():
        ms = V.interp_models(e["m"], k)
        s = {"population": {"kind": "official", "n_query": N[k][0], "n_gallery": N[k][1]}, "models": {n: {"codes": {"input": p}, "status": "scored"} for n, p in ms}}
        if mutate and mutate[0] == ("sr", k):
            mutate[1](s)
        (d / f"sr_{short}.json").write_text(json.dumps(s))
        if k == "mscoco":
            c = {"population": {"kind": "official", "n_query": N[k][0], "n_gallery": N[k][1]}, "models": {n: {"status": "scored"} for n, _ in ms},
                 "G3": {"pass": True}, "established": True}
            if mutate and mutate[0] == ("cs", k):
                mutate[1](c)
            (d / "cs_coco.json").write_text(json.dumps(c))


def test_interp_models_order(env):
    ms = [n for n, _ in V.interp_models(env["m"], "nuswide")]
    assert ms == ["RO_P", "RO_L", "CPD_s42_P", "CPD_s43_P", "CPD_s44_P", "CURRENT_s42_P", "CURRENT_s43_P", "CURRENT_s44_P"]
    assert [n for n, _ in V.interp_models(env["m"], "mscoco")] == ms[:5]


def test_interp_pass(env):
    mk_interp(env); assert V.interp(env["m"], "s") and (env["off"] / "interp_ok.json").exists()


@pytest.mark.parametrize("mut", [
    (("sr", "nuswide"), lambda s: s["models"].pop("RO_L")),
    (("sr", "mscoco"), lambda s: s["population"].__setitem__("kind", "validation")),
    (("sr", "flickr25k"), lambda s: s["population"].__setitem__("n_gallery", 7)),
    (("sr", "nuswide"), lambda s: s["models"]["CPD_s42_P"]["codes"].__setitem__("input", "/elsewhere")),
    (("cs", "mscoco"), lambda c: c["G3"].__setitem__("pass", False)),
    (("cs", "mscoco"), lambda c: c["models"].pop("RO_P")),
    (("sr", "flickr25k"), lambda s: s["models"]["RO_P"].__setitem__("status", "unavailable")),
    (("cs", "mscoco"), lambda c: c["models"]["RO_L"].__setitem__("status", "unavailable")),
])
def test_interp_negative(env, mut):
    mk_interp(env, mut); assert not V.interp(env["m"], "s") and not (env["off"] / "interp_ok.json").exists()


# ------------------------------------------------------------------ expected-args rule
def pad(k, v):
    return k + "-" * max(2, 60 - len(k) - len(str(v))) + str(v) + "\n"


def write_args(p, d):
    p.write_text("".join(pad(k, v) for k, v in d.items()))


REFIT_EXPECTED = {"val_split_ratio": "0.0", "selection_mode": "refit", "evaluation": "False", "final_epoch_eval": "True"}   # fixed in this test file
IDENT_EXPECTED = {"tag", "date", "save_result_path", "save_log_path", "save_model_state_path"}
WANT_EXPECTED = {"free_router_readout": "per_slot_lowrank", "free_router_readout_rank": "192", "routing_sparse_ot_teacher_only": "False",
                 "routing_plan_detach_pool": "True", "free_router": "anchors", "use_gumbel_softmax": "False", "hash_target_mode": "siglip_cos",
                 "num_semantic_parts": "5", "random_seed": "42", "stop_after_epoch": "59", "epoch": "60", "lr_schedule_horizon": "60",
                 "epoch_checkpoint_every": "5", "codon_input_mix": "top1"}


def test_rule_constants():
    assert V.REFIT == REFIT_EXPECTED and V.IDENT == IDENT_EXPECTED and V.WANT == WANT_EXPECTED and V.L_EP == 59
    assert {k: v[2] for k, v in V.DS.items()} == {"mscoco": 44, "nuswide": 9, "flickr25k": 9}


def val_args(k):
    a = {"date": "261203", "tag": f"['{V.DS[k][4]}']", "save_result_path": "/r/val", "save_log_path": "/r/val/", "save_model_state_path": "/r/val/",
         "dataset": V.DS[k][0], "dataset_dir": "/fake/dataset", "val_split_ratio": "0.1", "selection_mode": "select", "evaluation": "True", "final_epoch_eval": "False",
         "lambda_wasserstein": "0.15", "sinkhorn_schedule_horizon": "10", "sinkhorn_epsilon_init": "0.5", "sinkhorn_epsilon_final": "0.1", **WANT_EXPECTED}
    return a


def refit_args(k):
    a = val_args(k); a.update({"date": "261204", "tag": f"['{V.DS[k][1]}']", "save_result_path": "/r/rf", "save_log_path": "/r/rf/",
                               "save_model_state_path": "/r/rf/", **REFIT_EXPECTED})
    return a


@pytest.mark.parametrize("k", list(V.DS))
def test_args_rule_pass(tmp_path, k):
    write_args(tmp_path / "v.txt", val_args(k)); write_args(tmp_path / "r.txt", refit_args(k))
    assert V.args_rule(str(tmp_path / "r.txt"), str(tmp_path / "v.txt"), k) == []


ARGS_MUT = [lambda a: a.__setitem__("lambda_wasserstein", "0.2"), lambda a: a.__setitem__("evaluation", "True"),
            lambda a: a.__setitem__("final_epoch_eval", "False"), lambda a: a.__setitem__("val_split_ratio", "0.1"),
            lambda a: a.__setitem__("selection_mode", "select"), lambda a: a.__setitem__("free_router_readout", "shared"),
            lambda a: a.__setitem__("free_router_readout_rank", "96"), lambda a: a.__setitem__("routing_plan_detach_pool", "False"),
            lambda a: a.__setitem__("stop_after_epoch", "44"), lambda a: a.__setitem__("random_seed", "43"),
            lambda a: a.__setitem__("tag", "['other']"), lambda a: a.pop("lambda_wasserstein"), lambda a: a.__setitem__("new_key", "1"),
            lambda a: a.__setitem__("dataset", "CIFAR10"), lambda a: a.__setitem__("epoch_checkpoint_every", "10"),
            lambda a: a.__setitem__("routing_sparse_ot_teacher_only", "True"), lambda a: a.__setitem__("codon_input_mix", "top2")]


@pytest.mark.parametrize("i", range(len(ARGS_MUT)))
def test_args_rule_negative(tmp_path, i):
    a = refit_args("nuswide"); ARGS_MUT[i](a)
    write_args(tmp_path / "v.txt", val_args("nuswide")); write_args(tmp_path / "r.txt", a)
    assert V.args_rule(str(tmp_path / "r.txt"), str(tmp_path / "v.txt"), "nuswide")


def test_args_rule_wrong_comparison_file(tmp_path):
    v = val_args("nuswide"); v["val_split_ratio"] = "0.0"
    write_args(tmp_path / "v.txt", v); write_args(tmp_path / "r.txt", refit_args("nuswide"))
    assert V.args_rule(str(tmp_path / "r.txt"), str(tmp_path / "v.txt"), "nuswide")


def test_args_rule_real_validation_files(tmp_path):
    """real RO validation args.txt (training record): itself as 'refit' must fail; a byte copy changed exactly as the rule allows passes"""
    import glob
    for k in V.DS:
        va = glob.glob(os.path.join(V.R, f"*_{V.DS[k][4]}{V.SUF}", "args.txt")); assert len(va) == 1
        assert V.args_rule(va[0], va[0], k)
        lines = open(va[0]).read().split("\n"); out = []
        new = {**REFIT_EXPECTED, "tag": f"['{V.DS[k][1]}']", "date": "261299"}
        for ln in lines:
            m = V.RX.match(ln)
            out.append(pad(m.group(1), new[m.group(1)]).rstrip("\n") if m and m.group(1) in new else ln)
        p = tmp_path / f"{k}.txt"; p.write_text("\n".join(out))
        assert V.args_rule(str(p), va[0], k) == [], V.args_rule(str(p), va[0], k)


# ------------------------------------------------------------------ builder + static on a fake result tree
def mk_tree(tmp, monkeypatch, mutate=None):
    R = tmp / "R"; td = tmp / "TD"; T = tmp / "T2"; (T / "pc").mkdir(parents=True); cpdt = tmp / "cpdt"
    (T / "PINS_ROT.txt").write_text("x\n")
    files = []
    for f in ("lex_a.txt", "cap.json", "w.bin"):
        p = tmp / f; p.write_text(f); files.append(str(p))
    monkeypatch.setattr(V, "R", str(R)); monkeypatch.setattr(V, "T", str(T)); monkeypatch.setattr(V, "TD", str(td)); monkeypatch.setattr(V, "CPDT_OFF", str(cpdt))
    monkeypatch.setattr(V, "INTERP_FILES", files)
    droot = tmp / "dataset"; monkeypatch.setattr(V, "DATASET_ROOT", str(droot)); monkeypatch.setattr(V, "POP_LISTS", V.pop_lists(str(droot)))
    for p in V.POP_LISTS:                    # FAKE population lists (synthetic content; the real lists are never opened by the tests)
        os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(f"images/fake/{os.path.basename(p)} 0 1\n")
    monkeypatch.setattr(V, "STORED", {k: str(tmp / f"tc_{k}.json") for k in V.DS}); monkeypatch.setattr(V, "CPDT_COMPARE", {k: str(tmp / f"cc_{k}.json") for k in V.DS})
    cells = []

    def endpoint(d, ep, args, H=10):
        e = d / "epoch_ckpt" / f"e{ep:03d}"; e.mkdir(parents=True); (e / "model_state_dict.pth").write_bytes(f"w{ep}{d}".encode())
        write_args(e / "args.txt", {**args, "sinkhorn_schedule_horizon": str(H)})
        (e / "model_state_dict.pth.runtime.json").write_text(json.dumps({"checkpoint_sha256": sha(e / "model_state_dict.pth"), "checkpoint_epoch_zero_based": ep,
            "sinkhorn_schedule_horizon": H, "sinkhorn_epsilon_init": 0.5, "sinkhorn_epsilon_final": 0.1, "effective_sinkhorn_epsilon": 0.1}))
        return e
    for k, (dname, tag, P, short, vtag) in V.DS.items():
        H = 45 if k == "mscoco" else 10
        d = R / f"261204+{k}_{tag}{V.SUF}"; vd = R / f"261203+{k}_{vtag}{V.SUF}"; vd.mkdir(parents=True)
        va = val_args(k); va["dataset"] = dname; va["dataset_dir"] = str(droot); write_args(vd / "args.txt", {**va, "sinkhorn_schedule_horizon": str(H)})
        ra = refit_args(k); ra["dataset_dir"] = str(droot)
        if mutate == ("args", k):
            ra["evaluation"] = "True"
        for ep in (P, 59):
            endpoint(d, ep, ra, H)
        shutil.copy(d / "epoch_ckpt" / f"e{P:03d}" / "args.txt", d / "args.txt")
        if mutate == ("ep_args", k):
            with open(d / "epoch_ckpt" / "e059" / "args.txt", "a") as f:     # same keys and values, different bytes
                f.write("\n")
        cells.append({"tag": tag, "dir": str(d), "ok": not mutate == ("cell", k)})
        (T / V.PCS[k]).write_text(json.dumps({"pass": not mutate == ("pc", k)}))
        for f in (V.STORED[k], V.CPDT_COMPARE[k]):
            open(f, "w").write("{}")
        stem, stop = V.CPD[k]
        for s in (42, 43, 44):
            cd = R / f"261130+{k}_{stem}_s{s}{V.SUF}"; ep = endpoint(cd, stop, {})
            code = cpdt / "codes" / k / V.cname(str(ep)); code.mkdir(parents=True)
            for f in ("extract_query.npz", "extract_db.npz"):
                (code / f).write_bytes(b"c")
    for k, (stem, sub) in V.CUR.items():
        for s in (42, 43, 44):
            d = R / f"261029+{k}_{stem}_s{s}{V.SUF}"; ep = endpoint(d, 9, {"sinkhorn_epsilon_init": "0.5", "sinkhorn_epsilon_final": "0.1",
                                                                         "dataset": V.DS[k][0], "dataset_dir": str(droot)})
            cd = td / "stageT/codes_refit_nf" / sub / V.cname(str(ep)); cd.mkdir(parents=True)
            for f in ("extract_query.npz", "extract_db.npz"):
                (cd / f).write_bytes(b"c")
    co = tmp / "cells_ok.json"; co.write_text(json.dumps({"mode": "cells", "cells": cells}))
    return co


def build(tmp, monkeypatch, mutate=None):
    co = mk_tree(tmp, monkeypatch, mutate); out = tmp / "man.json"; V.build(str(out), str(co)); return out


def test_build_and_static_pass(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch); m = V.load(str(out), sha(out))
    assert V.static(m, sha(out))
    assert [r["role"] for r in m["targets"]["nuswide"]["runs"]] == ["P", "L"] and [r["expect"]["epoch"] for r in m["targets"]["mscoco"]["runs"]] == [44, 59]
    assert len(m["reference_cpd"]["flickr25k"]) == 3 and sorted(m["controls"]) == ["flickr25k", "nuswide"]
    assert m["population_lists"] == V.POP_LISTS and len(V.POP_LISTS) == 6 and all(m["files"][p] == sha(p) for p in V.POP_LISTS)
    assert V.population_bad(m) == []


# ------------------------------------------------------------------ (post-review 1) population lists: exact six, matching sha
def built(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch); return out, V.load(str(out), sha(out))


def test_population_missing_list_refused(tmp_path, monkeypatch):
    _, m = built(tmp_path, monkeypatch); m["files"].pop(V.POP_LISTS[3])
    assert any("population lists bound" in x for x in V.population_bad(m)) and not V.static(m, "s")


def test_population_extra_list_refused(tmp_path, monkeypatch):
    _, m = built(tmp_path, monkeypatch)
    extra = os.path.join(os.path.dirname(V.POP_LISTS[0]), "train.txt"); open(extra, "w").write("images/fake/t.jpg 1\n"); m["files"][extra] = sha(extra)
    assert any("population lists bound" in x for x in V.population_bad(m)) and not V.static(m, "s")


def test_population_key_altered_refused(tmp_path, monkeypatch):
    _, m = built(tmp_path, monkeypatch); m["population_lists"] = V.POP_LISTS[:5]
    assert any("population_lists" in x for x in V.population_bad(m)) and not V.static(m, "s")


def test_population_sha_mismatch_refused(tmp_path, monkeypatch):
    _, m = built(tmp_path, monkeypatch); m["files"][V.POP_LISTS[1]] = "0" * 64
    assert any("sha differs" in x for x in V.population_bad(m)) and not V.static(m, "s")


def test_population_endpoint_resolves_other_list_refused(tmp_path, monkeypatch):
    _, m = built(tmp_path, monkeypatch)
    p = m["controls"]["nuswide"][0]["endpoint"] + "/args.txt"; a = V.args_txt(p); a["dataset_dir"] = "/elsewhere"
    import pathlib; write_args(pathlib.Path(p), a)
    assert any("outside the six lists" in x for x in V.population_bad(m)) and not V.static(m, "s")


def test_population_edited_fake_list_rejected_by_load(tmp_path, monkeypatch):
    out, m = built(tmp_path, monkeypatch)
    with open(V.POP_LISTS[4], "a") as f:
        f.write("images/fake/added.jpg 0 0\n")
    with pytest.raises(AssertionError):
        V.load(str(out), sha(out))
    assert any("sha differs" in x for x in V.population_bad(m))


def test_template_lists_the_six_population_paths(tmp_path):
    out = tmp_path / "t.json"; V.template(str(out)); t = json.load(open(out))      # reads no file; real paths as strings only
    want = [f"/home/yschoi/GroundedDNA/dataset/{d}/setting1/{f}" for d in ("MSCOCO", "NUSWIDE", "Flickr25k") for f in ("test.txt", "database.txt")]
    assert t["population_lists"] == want and all(t["files"][p] == "__FILL__" for p in want) and V.POP_LISTS == want


@pytest.mark.parametrize("mut", [("args", "nuswide"), ("cell", "mscoco"), ("ep_args", "flickr25k"), ("pc", "nuswide")])
def test_build_refuses(tmp_path, monkeypatch, mut):
    with pytest.raises(AssertionError):
        build(tmp_path, monkeypatch, mut)
    assert not (tmp_path / "man.json").exists()


STATIC_MUT = [lambda m: m["targets"]["nuswide"]["runs"].reverse(), lambda m: m["targets"]["mscoco"]["runs"].pop(),
              lambda m: m["reference_cpd"]["flickr25k"].pop(), lambda m: m["files"].pop(V.INTERP_FILES[0]),
              lambda m: m["controls"].pop("nuswide"), lambda m: m["targets"]["mscoco"]["runs"][1]["expect"].__setitem__("epoch", 49),
              lambda m: m["targets"]["nuswide"]["runs"][0].__setitem__("seed", 43),
              lambda m: m["targets"]["flickr25k"]["runs"][1].__setitem__("code_name", "x__e059")]


@pytest.mark.parametrize("i", range(len(STATIC_MUT)))
def test_static_negative(tmp_path, monkeypatch, i):
    out = build(tmp_path, monkeypatch); m = V.load(str(out), sha(out)); STATIC_MUT[i](m)
    assert not V.static(m, "s")


def test_static_negative_pc_changed(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch); m = V.load(str(out), sha(out))
    (tmp_path / "T2" / V.PCS["mscoco"]).write_text(json.dumps({"pass": False}))
    with pytest.raises(AssertionError):          # the PC file is bound by sha: load refuses first
        V.load(str(out), sha(out))
    assert not V.static(m, "s")


def test_static_negative_args_changed_after_build(tmp_path, monkeypatch):
    out = build(tmp_path, monkeypatch); m = V.load(str(out), sha(out))
    import pathlib
    p = m["targets"]["nuswide"]["runs"][1]["endpoint"] + "/args.txt"; a = V.args_txt(p); a["evaluation"] = "True"; write_args(pathlib.Path(p), a)
    with pytest.raises(AssertionError):
        V.load(str(out), sha(out))
    assert not V.static(m, "s")


def test_load_refuses_changed(tmp_path):
    f = tmp_path / "a.bin"; f.write_bytes(b"1"); mp = tmp_path / "m.json"; mp.write_text(json.dumps({"files": {str(f): sha(f)}}))
    V.load(str(mp), sha(mp))
    with pytest.raises(AssertionError):
        V.load(str(mp), "0" * 64)
    f.write_bytes(b"2")
    with pytest.raises(AssertionError):
        V.load(str(mp), sha(mp))


def test_interp_reference_unavailable_is_recorded_not_fatal(env):
    mk_interp(env, (("sr", "nuswide"), lambda s: s["models"]["CURRENT_s43_P"].update({"status": "unavailable", "reason": "PopulationError: x"})))
    assert V.interp(env["m"], "s")
    rec = json.load(open(env["off"] / "interp_ok.json")); assert rec["datasets"]["nuswide"]["unavailable"] == {"CURRENT_s43_P": "PopulationError: x"}
