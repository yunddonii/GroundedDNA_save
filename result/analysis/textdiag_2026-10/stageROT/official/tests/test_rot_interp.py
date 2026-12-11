"""(2026-12-03) rot_interp: population wiring, chunked A layer, grouped pair counting, CS, on synthetic data (no official data, no real
dataset file except none: every dataset path is redirected to tmp fixtures)."""
import json, os, sys
import numpy as np, pytest
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import rot_interp as RI  # noqa: E402
SM, S, AX, D, CSS = RI.SM, RI.S, RI.AX, RI.D, RI.CSS


# ------------------------------------------------------------------ pair counting vs numpy brute force
def brute_pairs(Mq, Mg, cq, cg):
    oq, og = Mq.any(1), Mg.any(1)
    judged = oq[:, None] & og[None, :]
    share = ((Mq.astype(np.float32) @ Mg.astype(np.float32).T) > 0) & judged
    equal = cq[:, None] == cg[None, :]
    return SM.pair_metrics(equal, share, judged)


@pytest.mark.parametrize("seed", range(6))
def test_pair_block_equals_brute_force(seed):
    rng = np.random.default_rng(seed)
    nq, ng, V = int(rng.integers(20, 120)), int(rng.integers(50, 600)), int(rng.integers(2, 12))
    Mq, Mg = rng.random((nq, V)) < .25, rng.random((ng, V)) < .25
    Mq[:3] = False; Mg[:5] = False                                    # unobserved rows
    k = int(rng.integers(1, 6)); cq, cg = rng.integers(0, k, nq), rng.integers(0, k + 2, ng)   # heavy code ties, codes absent on one side
    blk, cnt = RI.pair_block(Mq, Mg, cq, cg)
    assert blk == brute_pairs(Mq, Mg, cq, cg)
    assert cnt["J"] == int(Mq.any(1).sum()) * int(Mg.any(1).sum())


def test_pair_block_scale_brute_force():
    """a larger synthetic case (1500 x 40000), brute force in query chunks with sr_metrics.pair_metrics' own formulas"""
    rng = np.random.default_rng(11); nq, ng, V = 1500, 40000, 30
    Mq, Mg = rng.random((nq, V)) < .06, rng.random((ng, V)) < .06
    pool = rng.integers(0, 64, 9); cq, cg = pool[rng.integers(0, 9, nq)], pool[rng.integers(0, 9, ng)]
    blk, cnt = RI.pair_block(Mq, Mg, cq, cg)
    S_ = E = J = TP = 0; og = Mg.any(1)
    for s in range(0, nq, 100):
        q = Mq[s:s + 100]; j = q.any(1)[:, None] & og[None, :]
        sh = ((q.astype(np.float32) @ Mg.astype(np.float32).T) > 0) & j; eq = (cq[s:s + 100, None] == cg[None, :]) & j
        S_ += int(sh.sum()); E += int(eq.sum()); J += int(j.sum()); TP += int((sh & eq).sum())
    assert cnt == {"S": S_, "E": E, "J": J, "TP": TP}
    assert blk["precision"] == SM._ratio(TP, E)[0] and blk["recall"] == SM._ratio(TP, S_)[0] and blk["base_rate"] == SM._ratio(S_, J)[0]


def test_pair_block_empty_supports():
    Mq = np.zeros((4, 3), bool); Mg = np.ones((5, 3), bool)
    blk, cnt = RI.pair_block(Mq, Mg, np.zeros(4, int), np.zeros(5, int))
    assert cnt == {"S": 0, "E": 0, "J": 0, "TP": 0} and blk["precision"] is None and blk["recall"] is None and blk["lift"] is None


def test_own_slot_pairs_uses_slot_codon_and_tcsr():
    rng = np.random.default_rng(3); nq, ng = 40, 300
    axes = {n: {"M": rng.random((nq + ng, 6)) < .3} for n in ("object", "scene", "ambiguous")}
    qd, gd = rng.integers(0, 4, (nq, 15)).astype(np.int8), rng.integers(0, 2, (ng, 15)).astype(np.int8)
    out = RI.own_slot_pairs("nus", axes, nq, qd, gd)
    assert list(out) == ["slot1/object", "slot4/scene"]
    for (m, n), key in zip(RI.OWN["nus"], out):
        cq, cg = S.codon_id(qd.reshape(-1, 5, 3)[:, m]), S.codon_id(gd.reshape(-1, 5, 3)[:, m])
        ref = brute_pairs(axes[n]["M"][:nq], axes[n]["M"][nq:], cq, cg)
        assert {k: out[key][k] for k in ref} == ref
        c = out[key]["counts"]; assert out[key]["E1"] == (c["TP"] / c["S"] if c["S"] else None)
        assert out[key]["U1"] == (c["FP"] / (c["J"] - c["S"]) if c["J"] - c["S"] else None)


# ------------------------------------------------------------------ A layer: chunked == sr_score's full-matrix computation
def full_a_layer(ds, axes, nq, qd, gd):
    """sr_score.score_model's A + graded block, copied loop, on the full matrices (no chunking)."""
    ng = len(axes["_paths"]) - nq; q, g = np.arange(nq), np.arange(nq, nq + ng)
    d = SM.hamming(qd, gd); out = {}
    for n in RI.A_AXES[ds]:
        share, judged = AX.share_judged(axes[n], q, g)
        out[n] = S.summarise(S.per_query_binary(d, share, judged))
        out[n + "_excl"] = float(1.0 - judged.mean()); out[n + "_noj"] = int((judged.sum(1) == 0).sum())
    gain, gj, cnt = AX.graded_gain(axes, AX.GRADED_AXES[ds], q, g)
    nd = {k: [SM.tie_ndcg_at_k(d[i], gain[i], gj[i], K=k)[0] for i in range(nq)] for k in S.NDCG_KS}
    out["graded"] = {f"ndcg{k}": SM.macro(nd[k])[0] for k in S.NDCG_KS}
    out["graded_excl"] = float(1.0 - gj.mean()); out["hist"] = {int(c): int((cnt == c).sum()) for c in np.unique(cnt)}
    return out


@pytest.mark.parametrize("ds,chunk", [("nus", 7), ("nus", 1000), ("coco", 13)])
def test_a_layer_chunked_equals_full(ds, chunk):
    rng = np.random.default_rng(5); nq, ng = 45, 700
    names = ["O", "O-p", "A", "L"] if ds == "coco" else ["object", "scene", "ambiguous"]
    axes = {n: {"M": rng.random((nq + ng, 5)) < .2} for n in names}; axes["_paths"] = [str(i) for i in range(nq + ng)]
    pool = rng.integers(0, 4, (60, 15)).astype(np.int8); qd, gd = pool[rng.integers(0, 60, nq)], pool[rng.integers(0, 60, ng)]
    got, _ = RI.a_layer(ds, axes, nq, qd, gd, chunk=chunk); ref = full_a_layer(ds, axes, nq, qd, gd)
    for n in names:
        assert {k: v for k, v in got["A"][n].items() if k not in ("provisional", "status")} == ref[n]
        assert got["coverage"][n]["judged_exclusion_rate_mean"] == ref[n + "_excl"] and got["coverage"][n]["queries_without_judged_gallery"] == ref[n + "_noj"]
    assert {k: got["A"]["graded"][k] for k in ref["graded"]} == ref["graded"]
    assert got["A"]["graded"]["judged_exclusion_rate_mean"] == ref["graded_excl"] and got["A"]["graded"]["observed_axis_count_distribution"] == ref["hist"]


def test_axis_status_flickr_not_established():
    assert all(v.startswith("not established") for v in RI.STATUS["flickr"].values())
    assert RI.STATUS["nus"]["ambiguous"] == "report only" and RI.STATUS["coco"]["O-p"].startswith("sensitivity")


# ------------------------------------------------------------------ population wiring
@pytest.fixture
def fake_ds(tmp_path, monkeypatch):
    """a fake NUS layout: setting1 train / test / database lists under tmp; DS_ROOT redirected (no real dataset file is opened)."""
    root = tmp_path / "NUSWIDE"; s1 = root / "setting1"; s1.mkdir(parents=True); rng = np.random.default_rng(0)
    def write(name, paths):
        lab = rng.integers(0, 2, (len(paths), 21)); (s1 / name).write_text("".join(p + " " + " ".join(map(str, l)) + "\n" for p, l in zip(paths, lab)))
        return lab
    tr = [f"images/a/tr_{i}.jpg" for i in range(30)]; te = [f"images/a/te_{i}.jpg" for i in range(6)]; db = [f"images/a/db_{i}.jpg" for i in range(20)]
    labs = {"train": write("train.txt", tr), "test": write("test.txt", te), "database": write("database.txt", db)}
    monkeypatch.setitem(D.SETTING1, "nus", str(s1)); monkeypatch.setitem(D.DS_ROOT, "nus", str(root)); monkeypatch.setitem(D.N_TRAIN, "nus", 30)
    return {"root": root, "s1": s1, "paths": {"train": tr, "test": te, "database": db}, "labs": labs, "tmp": tmp_path}


def extract_dir(d, paths, labs, root, codes=None, perm=None):
    d.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(1)
    for side, (p, l) in zip(("query", "db"), zip(paths, labs)):
        idx = np.arange(len(p)) if perm is None or side == "query" else perm
        c = rng.integers(0, 4, (len(p), 15)) if codes is None else codes
        np.savez(d / f"extract_{side}.npz", image_paths=np.asarray([str(root) + "/" + x for x in p])[idx], multi_hot_labels=np.asarray(l)[idx],
                 base_indices=c[idx])
    return str(d)


def test_official_population_requires_release(fake_ds):
    with pytest.raises(PermissionError):
        RI.official_population("nus", False)
    pop = RI.official_population("nus", True)
    assert pop.q_paths == fake_ds["paths"]["test"] and pop.g_paths == fake_ds["paths"]["database"] and np.array_equal(pop.g_lab, fake_ds["labs"]["database"])


def test_official_population_overlap_refused(fake_ds):
    db = fake_ds["paths"]["database"][:-1] + [fake_ds["paths"]["test"][0]]
    (fake_ds["s1"] / "database.txt").write_text("".join(p + " " + " ".join(["0"] * 21) + "\n" for p in db))
    with pytest.raises(RI.PopulationError):
        RI.official_population("nus", True)


def test_load_codes_official_dir_and_gf(fake_ds):
    pop = RI.official_population("nus", True); P = fake_ds["paths"]
    d = extract_dir(fake_ds["tmp"] / "codes" / "run__e009", (P["test"], P["database"]), (fake_ds["labs"]["test"], fake_ds["labs"]["database"]), fake_ds["root"])
    c = RI.load_codes(pop, d, "m")
    z = np.load(os.path.join(d, "extract_db.npz"))
    ref = RI.gf_batch_project_to_valid(z["base_indices"])["projected_codes"]
    assert np.array_equal(c["g_dna"], ref) and c["g_dna"].dtype == np.int8 and RI.SM.hamming(c["g_dna"], c["g_dna"]).shape == (20, 20)


@pytest.mark.parametrize("what", ["perm", "label", "width", "value", "path"])
def test_adapt_refusals(fake_ds, what):
    pop = RI.official_population("nus", True); P = fake_ds["paths"]; labs = [fake_ds["labs"]["test"], fake_ds["labs"]["database"].copy()]
    paths = [P["test"], list(P["database"])]; codes = None; perm = None
    if what == "perm":                   # rows 0 and 1 carry identical labels, so only the order check can refuse the swap
        labs[1][1] = labs[1][0]; perm = np.r_[1, 0, np.arange(2, 20)]
        (fake_ds["s1"] / "database.txt").write_text("".join(p + " " + " ".join(map(str, l)) + "\n" for p, l in zip(P["database"], labs[1])))
        pop = RI.official_population("nus", True)
    elif what == "label":
        labs[1][3, 0] = 1 - labs[1][3, 0]
    elif what == "width":
        codes = np.zeros((20, 14), int)
    elif what == "value":
        codes = np.full((20, 15), 4)
    elif what == "path":
        paths[1][5] = "images/a/other.jpg"
    if what in ("width", "value"):   # query side keeps valid codes; the gallery carries the bad ones
        d = fake_ds["tmp"] / "c"; d.mkdir()
        np.savez(d / "extract_query.npz", image_paths=np.asarray([str(fake_ds["root"]) + "/" + x for x in P["test"]]), multi_hot_labels=labs[0], base_indices=np.zeros((6, 15), int) + np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2]))
        np.savez(d / "extract_db.npz", image_paths=np.asarray([str(fake_ds["root"]) + "/" + x for x in P["database"]]), multi_hot_labels=labs[1], base_indices=codes)
        d = str(d)
    else:
        d = extract_dir(fake_ds["tmp"] / "c", paths, labs, fake_ds["root"], perm=perm)
    with pytest.raises(RI.PopulationError) as ei:
        RI.load_codes(pop, d, "m")
    assert what != "perm" or "different order" in str(ei.value)


def test_validation_population_and_sr_npz(fake_ds):
    P, L = fake_ds["paths"]["train"], fake_ds["labs"]["train"]; q, g = np.array([3, 1, 7]), np.array([0, 2, 4, 5, 9, 11])
    dna = RI.gf_batch_project_to_valid(np.random.default_rng(2).integers(0, 4, (30, 15)))["projected_codes"].astype(np.int8)
    z = fake_ds["tmp"] / "sr.npz"; root = str(fake_ds["root"])
    np.savez(z, q_rows=q, g_rows=g, q_paths=np.asarray([root + "/" + P[i] for i in q]), g_paths=np.asarray([root + "/" + P[i] for i in g]),
             q_dna=dna[q], g_dna=dna[g], q_labels=L[q], g_labels=L[g])
    pop = RI.validation_population("nus", str(z)); c = RI.load_codes(pop, str(z), "m")
    assert pop.q_paths == [P[i] for i in q] and np.array_equal(c["q_dna"], dna[q])
    bad = fake_ds["tmp"] / "bad.npz"; raw = np.zeros((6, 15), np.int8)          # all-A codes are not valid DNA -> projection changes them
    np.savez(bad, q_rows=q, g_rows=g, q_paths=np.asarray([root + "/" + P[i] for i in q]), g_paths=np.asarray([root + "/" + P[i] for i in g]),
             q_dna=dna[q], g_dna=raw, q_labels=L[q], g_labels=L[g])
    with pytest.raises(RI.PopulationError):
        RI.load_codes(pop, str(bad), "m")


def test_forbid_official_lists(fake_ds, monkeypatch):
    import builtins
    monkeypatch.setattr(builtins, "open", builtins.open)        # restored after the test
    RI.forbid_official_lists()
    with pytest.raises(PermissionError):
        open(fake_ds["s1"] / "test.txt")
    with pytest.raises(PermissionError):
        open(fake_ds["s1"] / "database.txt")
    open(fake_ds["s1"] / "train.txt").close()


# ------------------------------------------------------------------ COCO captions / axes coverage
def test_coco_captions_cov_and_axes(tmp_path, monkeypatch):
    cap = tmp_path / "caps"; cap.mkdir()
    ann = {"train2014": [(1, "a man riding a horse on the beach"), (1, "a person riding on a beach"), (2, "a dog in a kitchen")], "val2014": [(7, "cat sitting")]}
    for sp, a in ann.items():
        (cap / f"captions_{sp}.json").write_text(json.dumps({"annotations": [{"image_id": i, "caption": c} for i, c in a]}))
    monkeypatch.setattr(D, "CAPTION_DIR", str(cap))
    lex = tmp_path / "lex"; lex.mkdir(); (lex / "lexicon_action.txt").write_text("riding\nsitting\n"); (lex / "lexicon_place.txt").write_text("beach\nkitchen\n")
    paths = ["images/train2014/COCO_train2014_000000000001.jpg", "images/train2014/COCO_train2014_000000000002.jpg",
             "images/val2014/COCO_val2014_000000000007.jpg", "images/val2014/COCO_val2014_000000000009.jpg"]
    caps = RI.coco_captions_cov(paths)
    assert [len(caps[p]) for p in paths] == [2, 1, 1, 0]
    monkeypatch.setattr(D, "coco_category_names_alphabetical", lambda: [f"c{i}" for i in range(79)] + ["person"])
    lab = np.zeros((4, 80), np.int8); lab[0, 79] = 1; lab[1, 3] = 1
    pop = RI.Pop("coco", "official", paths[:1], lab[:1], paths[1:], lab[1:], {})
    monkeypatch.setattr(RI, "SRD", str(lex))
    axes, cov = RI.build_axes(pop, lex_dir=str(lex))
    assert cov["query"]["rows_0_captions"] == 0 and cov["gallery"]["rows_0_captions"] == 1 and cov["gallery"]["rows_lt5_captions"] == 3
    assert axes["A"]["M"][0].sum() == 1 and axes["A"]["M"][1:].sum() == 0          # 'riding' in 2 captions of image 1 only (consensus 2)
    assert axes["L"]["M"][0].sum() == 1 and axes["L1"]["M"][1].sum() == 1          # 'beach' x2 for image 1; 'kitchen' once for image 2 (k=1 only)
    assert cov["query"]["rows_without_O-p"] == 1 and cov["gallery"]["rows_without_O"] == 2


# ------------------------------------------------------------------ CS
def cs_full(M, nq, qd, gd, k):
    Sx = M[:nq] @ M[nq:].T; return CSS.s_at_k(CSS.hamming(qd, gd), Sx, k), Sx.mean(1)


@pytest.mark.parametrize("chunk", [3, 64])
def test_cs_model_chunked_equals_full(chunk):
    rng = np.random.default_rng(9); nq, ng = 30, 400
    M = rng.normal(size=(nq + ng, 16)); pool = rng.integers(0, 4, (25, 15)).astype(np.int8)
    qd, gd = pool[rng.integers(0, 25, nq)], pool[rng.integers(0, 25, ng)]
    r, p10, sr = RI.cs_model((M[:nq], M[nq:]), np.ones(nq, bool), np.ones(ng, bool), qd, gd, chunk=chunk)
    f10, fsr = cs_full(M, nq, qd, gd, 10)
    assert np.allclose(p10, f10, rtol=0, atol=1e-12) and np.allclose(sr, fsr, rtol=0, atol=1e-12)
    assert abs(r["s@10-s_rand"] - float((f10 - fsr).mean())) <= 1e-12


def test_cs_keep_rule_removes_rows_on_both_sides():
    rng = np.random.default_rng(4); nq, ng = 10, 150; M = rng.normal(size=(nq + ng, 8)); qd = rng.integers(0, 4, (nq, 15)); gd = rng.integers(0, 4, (ng, 15))
    kq, kg = np.ones(nq, bool), np.ones(ng, bool); kq[2] = False; kg[[0, 7]] = False
    r, p10, _ = RI.cs_model((M[:nq], M[nq:]), kq, kg, qd, gd)
    assert r["n_query"] == 9 and r["n_gallery"] == 148
    ref = CSS.s_at_k(CSS.hamming(qd[kq], gd[kg]), M[:nq][kq] @ M[nq:][kg].T, 10); assert np.allclose(p10, ref, atol=1e-12, rtol=0)


def test_g3_check_positive_and_negative():
    rng = np.random.default_rng(1); nq, ng = 8, 20; n = nq + ng
    own = np.repeat(np.arange(n), 3); ce = rng.normal(size=(len(own), 6)); ce /= np.linalg.norm(ce, axis=1, keepdims=True)
    M = np.zeros((n, 6)); np.add.at(M, own, ce); M /= 3
    emb = {"mean_emb": M.astype(np.float32), "caption_emb": ce.astype(np.float32), "owner": own}
    class Z(dict):
        files = property(lambda self: list(self))
    assert RI.g3_check(Z(emb), nq, ng)["pass"]
    emb["mean_emb"] = (M + 1e-3).astype(np.float32); assert not RI.g3_check(Z(emb), nq, ng)["pass"]


def test_keep_rows():
    kq, kg = RI.keep_rows(np.array([5, 0, 1, 6, 0, 0, 2]), 3)
    assert kq.tolist() == [True, False, True] and kg.tolist() == [True, False, False, True]


def test_cli_sr_official_end_to_end(fake_ds):
    """rot_interp main() with --pop official --released on the fake NUS layout: two models, outputs written exclusively, own-slot blocks
    equal the brute force on the adapted codes, and a second run onto the same output is refused."""
    P, L = fake_ds["paths"], fake_ds["labs"]; root = fake_ds["root"]
    dirs = [extract_dir(fake_ds["tmp"] / "codes" / f"m{i}", (P["test"], P["database"]), (L["test"], L["database"]), root) for i in range(2)]
    out = str(fake_ds["tmp"] / "sr_nus.json")
    assert RI.main(["sr", "--ds", "nus", "--pop", "official", "--released", "--model", f"A={dirs[0]}", "--model", f"B={dirs[1]}", "--out", out, "--chunk", "4"]) == 0
    r = json.load(open(out)); pop = RI.official_population("nus", True); axes, _ = RI.build_axes(pop)
    assert list(r["models"]) == ["A", "B"] and r["population"]["kind"] == "official" and (r["population"]["n_query"], r["population"]["n_gallery"]) == (6, 20)
    c = RI.load_codes(pop, dirs[1], "B")
    for m, n in RI.OWN["nus"]:
        cq, cg = S.codon_id(c["q_dna"].reshape(-1, 5, 3)[:, m]), S.codon_id(c["g_dna"].reshape(-1, 5, 3)[:, m])
        ref = brute_pairs(axes[n]["M"][:6], axes[n]["M"][6:], cq, cg)
        assert {k: r["models"]["B"]["pairs"][f"slot{m}/{n}"][k] for k in ref} == ref
    assert os.path.exists(fake_ds["tmp"] / "sr_nus_perquery.npz")
    with pytest.raises(FileExistsError):
        RI.main(["sr", "--ds", "nus", "--pop", "official", "--released", "--model", f"A={dirs[0]}", "--out", out])


def test_cli_official_without_release_refused(fake_ds):
    with pytest.raises(PermissionError):
        RI.main(["sr", "--ds", "nus", "--pop", "official", "--model", "A=/nonexistent", "--out", str(fake_ds["tmp"] / "x.json")])
    assert not os.path.exists(fake_ds["tmp"] / "x.json")


def test_cli_reference_mismatch_is_unavailable(fake_ds):
    P, L = fake_ds["paths"], fake_ds["labs"]; root = fake_ds["root"]
    good = extract_dir(fake_ds["tmp"] / "codes" / "ro", (P["test"], P["database"]), (L["test"], L["database"]), root)
    bad = extract_dir(fake_ds["tmp"] / "codes" / "ref", (P["test"], P["database"]), (L["test"], L["database"]), root, perm=np.r_[1, 0, np.arange(2, 20)])
    out = str(fake_ds["tmp"] / "sr2.json")
    assert RI.main(["sr", "--ds", "nus", "--pop", "official", "--released", "--model", f"RO_P={good}", "--model", f"CPD_s42_P={bad}", "--out", out]) == 0
    r = json.load(open(out))["models"]
    assert r["RO_P"]["status"] == "scored" and r["CPD_s42_P"]["status"] == "unavailable" and r["CPD_s42_P"]["codes"]["input"] == bad
