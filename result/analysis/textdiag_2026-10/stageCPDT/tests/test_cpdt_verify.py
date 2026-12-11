"""(2026-11-30) cpdt_verify gate tests on synthetic fixtures (no official data). One positive and one negative per condition."""
import hashlib, json, os, sys
import numpy as np, pytest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import cpdt_verify as V  # noqa: E402
N = {"mscoco": (6, 10), "nuswide": (5, 9), "flickr25k": (4, 8)}


def EXP(s):
    return {"epoch": 9, "effective_sinkhorn_epsilon": 0.1, "sinkhorn_schedule_horizon": 10, "ckpt_sha256": f"{s:064d}"}


def RES(runs):
    return [{"endpoint": r["endpoint"], "load_run_epoch": 9, "model_current_epoch": 9, "model_sinkhorn_epsilon": 0.1, "resolved_epoch": 9,
             "source": "checkpoint_metadata", "effective_sinkhorn_epsilon": 0.1, "sinkhorn_schedule_horizon": 10,
             "checkpoint_sha256": r["expect"]["ckpt_sha256"], "annealing": True} for r in runs]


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
    (t / "PINS_CPDT.txt").write_text(f"{sha(pin_target)}  {pin_target}\n")
    monkeypatch.setattr(V, "OFF", str(off)); monkeypatch.setattr(V, "T", str(t)); monkeypatch.setattr(V, "EXPECT_N", N)
    monkeypatch.setattr(V, "CTRL_K", {"nuswide": 3, "flickr25k": 3})
    m = {"targets": {}, "controls": {}, "files": {}}
    for k in N:
        m["targets"][k] = {"dataset": k, "runs": [{"seed": s, "endpoint": f"/r/{k}_s{s}+x/epoch_ckpt/e009", "code_name": f"{k}_s{s}+x__e009", "expect": EXP(s)} for s in (42, 43, 44)]}
        assert all(V.cname(r["endpoint"]) == r["code_name"] for r in m["targets"][k]["runs"])
    stored = {}
    for k in ("nuswide", "flickr25k"):
        runs = []
        for s in (42, 43, 44):
            cd = tmp_path / "stored" / k / f"cur_{k}_s{s}__e009"
            for sp, n in zip(("query", "db"), N[k]):
                npz(str(cd / f"extract_{sp}.npz"), n, seed=s * 10 + (sp == "db"))
            runs.append({"seed": s, "endpoint": f"/c/cur_{k}_s{s}+x/epoch_ckpt/e009", "stored_codes": str(cd), "code_name": f"cur_{k}_s{s}+x__e009", "expect": EXP(s)})   # code_name = cname(endpoint)
        assert all(V.cname(r["endpoint"]) == r["code_name"] for r in runs); m["controls"][k] = runs
        sp = tmp_path / f"stored_{k}.json"; sp.write_text(json.dumps({"ours_on": [{"seed": s, "mAP_at_R": .8 + s / 1000, "db_U_over_N": .2} for s in (42, 43, 44)]}))
        stored[k] = str(sp)
    monkeypatch.setattr(V, "STORED", stored)
    return {"off": off, "t": t, "m": m, "pin_target": pin_target, "tmp": tmp_path}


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
    ("flickr25k", "query", lambda z: z["codebook_indices"].__setitem__((2, 4), (z["codebook_indices"][2, 4] + 1) % 64)),
    ("nuswide", "report", lambda r: r.__setitem__("limit", 0)),
    ("flickr25k", "report", lambda r: r.__setitem__("runs", ["/wrong"])),
])
def test_ctrl_negative(env, mut):
    mk_ctrl(env, mut); assert not V.ctrl(env["m"], "s") and not (env["off"] / "ctrl_ok.json").exists()


def mk_enc(e, mutate=None):
    (e["off"] / "ctrl_ok.json").write_text("{}")
    for k, t in e["m"]["targets"].items():
        cd = e["off"] / "codes" / k
        for i, r in enumerate(t["runs"]):
            for sp, n in zip(("query", "db"), N[k]):
                npz(str(cd / r["code_name"] / f"extract_{sp}.npz"), n, seed=i)
        rep = {"tool": "remote_test_codes", "runs": [r["endpoint"] for r in t["runs"]], "limit": 0, "loaded_files": [str(e["pin_target"])], "resolved": RES(t["runs"]),
               "splits": {sp: {"items": n, "dataset_len": n} for sp, n in zip(("query", "db"), N[k])}}
        if mutate and mutate[0] == k:
            mutate[1](e, cd, t, rep)
        (cd / "encode_report.json").write_text(json.dumps(rep))


def test_encode_pass(env):
    mk_enc(env); assert V.encode(env["m"], "s") and (env["off"] / "encode_ok.json").exists()


def _db_short(e, cd, t, rep):
    npz(str(cd / t["runs"][1]["code_name"] / "extract_db.npz"), N["nuswide"][1] - 1)


def _bad_value(e, cd, t, rep):
    p = cd / t["runs"][0]["code_name"] / "extract_query.npz"; z = dict(np.load(p)); z["base_indices"][0, 0] = 4; np.savez(p, **z)


def _dup_path(e, cd, t, rep):
    n = N["flickr25k"][1]; npz(str(cd / t["runs"][2]["code_name"] / "extract_db.npz"), n, paths=["/same"] * n)


def _width14(e, cd, t, rep):
    p = cd / t["runs"][1]["code_name"] / "extract_db.npz"; z = dict(np.load(p)); z["base_indices"] = z["base_indices"][:, :14]; np.savez(p, **z)


def _changed_pin(e, cd, t, rep):
    e["pin_target"].write_text("x = 2\n")


def _unpinned(e, cd, t, rep):
    q = e["tmp"] / "other.py"; q.write_text("y = 1\n"); rep["loaded_files"].append(str(q))


@pytest.mark.parametrize("mut", [
    ("nuswide", _db_short), ("mscoco", _bad_value), ("flickr25k", _dup_path),
    ("mscoco", lambda e, cd, t, rep: rep.__setitem__("limit", 64)),
    ("nuswide", lambda e, cd, t, rep: rep.__setitem__("runs", list(reversed(rep["runs"])))),
    ("flickr25k", lambda e, cd, t, rep: rep["splits"]["db"].__setitem__("items", rep["splits"]["db"]["items"] - 1)),
    ("mscoco", lambda e, cd, t, rep: rep.__setitem__("tool", "dense_test_codes")),
    ("mscoco", lambda e, cd, t, rep: rep.__setitem__("loaded_files", [])),
    ("nuswide", _unpinned), ("flickr25k", _changed_pin), ("mscoco", _width14),
    ("nuswide", lambda e, cd, t, rep: rep["splits"]["db"].__setitem__("dataset_len", rep["splits"]["db"]["dataset_len"] + 1)),
])
def test_encode_negative(env, mut):
    mk_enc(env, mut); assert not V.encode(env["m"], "s") and not (env["off"] / "encode_ok.json").exists()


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
    ("flickr25k", lambda s: s["runs"][-2].__setitem__("bio_unique_db", s["runs"][-2]["bio_unique_db"] + 1e-6)),
    ("mscoco", lambda s: s["runs"].pop(0)),
    ("nuswide", lambda s: s["runs"].pop()),
    ("mscoco", lambda s: s["runs"][1].__setitem__("proj_failed", [0, 1])),
    ("flickr25k", lambda s: s.__setitem__("projection_policy", "dp_base_hamming_v1")),
])
def test_score_negative(env, mut):
    mk_score(env, mut); assert not V.score(env["m"], "s") and not (env["off"] / "score_ok.json").exists()


def test_load_refuses_changed(tmp_path):
    f = tmp_path / "a.bin"; f.write_bytes(b"1"); mp = tmp_path / "m.json"; mp.write_text(json.dumps({"files": {str(f): sha(f)}}))
    V.load(str(mp), sha(mp))
    with pytest.raises(AssertionError):
        V.load(str(mp), "0" * 64)
    f.write_bytes(b"2")
    with pytest.raises(AssertionError):
        V.load(str(mp), sha(mp))


RES_MUT = [lambda r: r[0].__setitem__("model_current_epoch", 8), lambda r: r[1].__setitem__("model_sinkhorn_epsilon", 0.1 + 1e-9),
           lambda r: r[2].__setitem__("source", "explicit_flag"), lambda r: r[0].__setitem__("checkpoint_sha256", "f" * 64),
           lambda r: r[1].__setitem__("annealing", False), lambda r: r[2].__setitem__("effective_sinkhorn_epsilon", 0.2),
           lambda r: r[0].__setitem__("resolved_epoch", 10), lambda r: r[1].__setitem__("load_run_epoch", None),
           lambda r: r[0].__setitem__("sinkhorn_schedule_horizon", 9), lambda r: r.reverse(), lambda r: r.clear(),
           lambda r: r[0].__setitem__("model_sinkhorn_epsilon", None)]


@pytest.mark.parametrize("i", range(len(RES_MUT)))
def test_encode_resolution_negative(env, i):
    mk_enc(env, ("nuswide", lambda e, cd, t, rep: RES_MUT[i](rep["resolved"])))
    assert not V.encode(env["m"], "s") and not (env["off"] / "encode_ok.json").exists()


CTRL_MUT = [lambda r: r[0].__setitem__("model_current_epoch", 8), lambda r: r[0].__setitem__("model_sinkhorn_epsilon", 0.1 + 1e-9),
            lambda r: r[0].__setitem__("source", "explicit_flag"), lambda r: r[0].__setitem__("checkpoint_sha256", "f" * 64),
            lambda r: r[0].__setitem__("annealing", False), lambda r: r[0].__setitem__("effective_sinkhorn_epsilon", 0.2),
            lambda r: r[0].__setitem__("resolved_epoch", 10), lambda r: r[0].__setitem__("endpoint", "/other"), lambda r: r.clear()]


@pytest.mark.parametrize("i", range(len(CTRL_MUT)))
def test_ctrl_resolution_negative(env, i):
    mk_ctrl(env, ("flickr25k", "report", lambda rep: CTRL_MUT[i](rep["resolved"])))
    assert not V.ctrl(env["m"], "s") and not (env["off"] / "ctrl_ok.json").exists()


def _endpoint(tmp, stop=9, H=10, ei=1.0, ef=0.1, eff=None, sc_epoch=None, sc_sha=None, argsH=None):
    ep = tmp / "run" / "epoch_ckpt" / f"e{stop:03d}"; ep.mkdir(parents=True)
    (ep / "model_state_dict.pth").write_bytes(b"weights")
    pad = lambda k, v: k + "-" * max(2, 60 - len(k) - len(str(v))) + str(v) + "\n"
    (ep / "args.txt").write_text(pad("sinkhorn_schedule_horizon", argsH or H) + pad("sinkhorn_epsilon_init", ei) + pad("sinkhorn_epsilon_final", ef))
    sc = {"checkpoint_sha256": sc_sha or sha(ep / "model_state_dict.pth"), "checkpoint_epoch_zero_based": stop if sc_epoch is None else sc_epoch,
          "sinkhorn_schedule_horizon": H, "sinkhorn_epsilon_init": ei, "sinkhorn_epsilon_final": ef, "effective_sinkhorn_epsilon": ef if eff is None else eff}
    (ep / "model_state_dict.pth.runtime.json").write_text(json.dumps(sc)); return str(ep)


def test_expect_pass(tmp_path):
    e = V.expect(_endpoint(tmp_path), 9); assert e["epoch"] == 9 and e["effective_sinkhorn_epsilon"] == 0.1 and e["sinkhorn_schedule_horizon"] == 10


@pytest.mark.parametrize("kw", [{"sc_sha": "0" * 64}, {"sc_epoch": 8}, {"eff": 0.2}, {"argsH": 11}, {"H": 12, "argsH": 12}])
def test_expect_negative(tmp_path, kw):
    with pytest.raises(AssertionError):
        V.expect(_endpoint(tmp_path, **kw), 9)


def test_expect_missing_sidecar(tmp_path):
    ep = _endpoint(tmp_path); os.remove(os.path.join(ep, "model_state_dict.pth.runtime.json"))
    with pytest.raises(FileNotFoundError):
        V.expect(ep, 9)
