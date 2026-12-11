"""Global-first bio projection policy (text-path addendum PB, adopted 2026-10-30) and policy-tagged evaluation outputs.

The default policy (dp_base_hamming_v1) must stay bit-identical; the global-first policy must keep the constraints and the minimum number of
edited bases, and among minimum-edit solutions edit the first codon's bases as often as possible (checked by brute force); invalid inputs and
infeasible constraint sets behave exactly as with the default; the evaluator records the policy and writes a separate file per policy."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

import evaluation_siglip2 as evaluation
from dna_utils import bio_constraints as bc


def _gc(x):
    return int(np.isin(x, (1, 2)).sum())


def _max_run(x):
    m = r = 1
    for i in range(1, len(x)):
        r = r + 1 if x[i] == x[i - 1] else 1
        m = max(m, r)
    return m


def test_policy_table_and_default_string_unchanged():
    assert bc.PROJECTION_POLICIES[bc.PROJECTION_POLICY_DP] == bc.PROJECTION_TIE_POLICY
    assert bc.PROJECTION_POLICIES[bc.PROJECTION_POLICY_GLOBAL_FIRST] == bc.GLOBAL_FIRST_TIE_POLICY
    assert bc.PROJECTION_TIE_POLICY.startswith("dp_base_hamming_v1:")
    with pytest.raises(ValueError, match="unknown projection policy"):
        bc.batch_project_to_valid(np.zeros((1, 15), dtype=np.int8), progress=False, policy="nope")


def test_default_policy_is_the_original_row_function():
    codes = np.random.default_rng(0).integers(0, 4, size=(400, 15)).astype(np.int8)
    res = bc.batch_project_to_valid(codes, progress=False)
    ref = np.stack([bc.project_to_valid(c)[0] for c in codes])
    assert np.array_equal(res["projected_codes"], ref)
    assert "projection_policy" not in res          # the default keeps the original key set (sealed-output validators)


@pytest.mark.parametrize("L,lo,hi,max_run", [(6, 0.4, 0.6, 2), (6, 0.3, 0.7, 2), (7, 0.4, 0.6, 3), (6, 0.4, 0.6, 1)])
def test_global_first_is_lexicographically_optimal_by_brute_force(L, lo, hi, max_run):
    allc = np.array(list(itertools.product(range(4), repeat=L)), dtype=np.int8)
    gmin, gmax = bc._resolve_gc_count_range(L, lo, hi)
    ok = np.array([gmin <= _gc(c) <= gmax and _max_run(c) <= max_run for c in allc])
    feas = allc[ok]
    assert len(feas)
    checked = 0
    for c in allc[~ok][::3]:
        diff = feas != c
        d = diff.sum(1); dmin = int(d.min())
        gbest = int(diff[d == dmin][:, :3].sum(1).max())
        p, cost = bc.project_to_valid_global_first(c, lo, hi, max_run)
        assert cost == dmin == int((p != c).sum())
        assert gmin <= _gc(p) <= gmax and _max_run(p) <= max_run
        assert int((p[:3] != c[:3]).sum()) == gbest
        assert bc.project_to_valid(c, lo, hi, max_run)[1] == dmin
        checked += 1
    assert checked > 100


def test_global_first_15mer_same_edit_count_valid_idempotent():
    codes = np.random.default_rng(1).integers(0, 4, size=(1500, 15)).astype(np.int8)
    dp = bc.batch_project_to_valid(codes, progress=False)
    gf = bc.batch_project_to_valid(codes, progress=False, policy=bc.PROJECTION_POLICY_GLOBAL_FIRST)
    assert gf["compliance_rate"] == 1.0 and gf["projection_policy"] == bc.GLOBAL_FIRST_TIE_POLICY
    assert np.array_equal(gf["edit_distances"], dp["edit_distances"])
    p, q = gf["projected_codes"], dp["projected_codes"]
    assert ((p[:, :3] != codes[:, :3]).sum(1) >= (q[:, :3] != codes[:, :3]).sum(1)).all()
    again = bc.batch_project_to_valid(p, progress=False, policy=bc.PROJECTION_POLICY_GLOBAL_FIRST)
    assert np.array_equal(again["projected_codes"], p) and (again["edit_distances"] == 0).all()
    assert ((p[:, 3:] != codes[:, 3:]).sum() < (q[:, 3:] != codes[:, 3:]).sum())


@pytest.mark.parametrize("policy", ["dp_base_hamming_v1", "dp_base_hamming_global_first_v1"])
@pytest.mark.parametrize("bad,exc", [("plus256", ValueError), ("float", TypeError), ("negative", ValueError), ("rank1", ValueError)])
def test_invalid_inputs_are_rejected_under_both_policies(policy, bad, exc):
    good = np.random.default_rng(2).integers(0, 4, size=(4, 15))
    x = {"plus256": good + 256, "float": good + 0.5, "negative": good - 5, "rank1": good[0]}[bad]
    with pytest.raises(exc):
        bc.batch_project_to_valid(x, progress=False, policy=policy)


@pytest.mark.parametrize("policy", ["dp_base_hamming_v1", "dp_base_hamming_global_first_v1"])
def test_infeasible_constraints_fail_closed_or_report_minus_one(policy):
    one = np.array([[0], [1]], dtype=np.int8)               # L = 1: no integer GC count in [40 %, 60 %]
    with pytest.raises(RuntimeError, match="bio-projection failed for 2/2 rows"):
        bc.batch_project_to_valid(one, progress=False, policy=policy)
    r = bc.batch_project_to_valid(one, progress=False, allow_projection_failures=True, policy=policy)
    assert r["edit_distances"].tolist() == [-1, -1] and r["n_failed"] == 2


def _bits(base):
    table = np.asarray(((0, 0), (0, 1), (1, 0), (1, 1)), dtype=np.uint8)
    return table[np.asarray(base, dtype=np.int64)].reshape(len(base), -1)


def test_evaluation_records_the_policy_and_keeps_one_file_per_policy(tmp_path):
    rng = np.random.default_rng(3)
    db = rng.integers(0, 4, size=(12, 15)); qy = rng.integers(0, 4, size=(4, 15))
    for name, b, lab in (("extract_db.npz", db, np.arange(12) % 3), ("extract_query.npz", qy, np.arange(4) % 3)):
        np.savez(tmp_path / name, base_indices=b, hash_2bit=_bits(b), codebook_indices=np.zeros((len(b), 5), dtype=np.int64),
                 labels=lab.astype(np.int64), image_paths=np.asarray([f"x{i}" for i in range(len(b))]))
    r_dp = evaluation.evaluation(str(tmp_path), codebook_size=64, bio_project=True, precision_at_k_list=(1,))
    f_dp = tmp_path / "evaluation_siglip2_base_bioproj.json"; before = f_dp.read_bytes()
    r_gf = evaluation.evaluation(str(tmp_path), codebook_size=64, bio_project=True, precision_at_k_list=(1,),
                                 bio_projection_policy="dp_base_hamming_global_first_v1")
    f_gf = tmp_path / "evaluation_siglip2_base_bioproj__dp_base_hamming_global_first_v1.json"
    assert f_dp.read_bytes() == before, "the global-first run overwrote the default-policy file"
    assert "bio_projection_policy" not in json.loads(f_dp.read_text())   # default: canonical key set unchanged
    assert json.loads(f_gf.read_text())["bio_projection_policy"] == bc.GLOBAL_FIRST_TIE_POLICY
    assert "db_projection_policy" not in r_dp["bio_stats"] and "qy_projection_policy" not in r_dp["bio_stats"]
    assert r_gf["bio_stats"]["qy_projection_policy"] == bc.GLOBAL_FIRST_TIE_POLICY
    assert r_dp["bio_stats"]["db_mean_edit_distance"] == r_gf["bio_stats"]["db_mean_edit_distance"]


def test_more_global_edits_never_buy_fewer_local_edits():
    """Regression found by a mutant (global edit cost 1 instead of 999): with no repeats allowed, 'GTAACG' needs one edit; a policy that
    minimised local edits FIRST would edit two global bases instead. The adopted policy keeps the minimum total first."""
    c = np.array([2, 3, 0, 0, 1, 2], dtype=np.int8)        # G T A A C G
    p, cost = bc.project_to_valid_global_first(c, 0.4, 0.6, 1)
    assert cost == 1 == int((p != c).sum()) == bc.project_to_valid(c, 0.4, 0.6, 1)[1]
