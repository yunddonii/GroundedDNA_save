"""(2026-11-25, round 10) Fixture tests of the WK3 seed-extension candidate rule in stageV8/table_wk3.py (CPD reference).
The module under test is loaded from TABLE_WK3_PATH (default: the real stageV8/table_wk3.py) so that mutated copies can be run
by r10_checks/mutants_table_wk3.py. Only the pure functions candidacy_one / candidacy are exercised; no file is written."""
import importlib.machinery, importlib.util, os

import pytest

REAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "table_wk3.py")
PATH = os.environ.get("TABLE_WK3_PATH", REAL)


def _mod():
    ld = importlib.machinery.SourceFileLoader("table_wk3_under_test", PATH)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("table_wk3_under_test", ld)); ld.exec_module(m); return m


T = _mod()
R, A = T.REF, T.ARM


def mk_cells(prec, e1, dec, cov=(0.5, 0.5)):
    """prec / e1 / dec: lists of 4 (ref, arm) pairs."""
    return [{R: {"E1": e1[i][0], "prec": prec[i][0], "U1": 0.01, "dec": dec[i][0], "cov": cov[0]},
             A: {"E1": e1[i][1], "prec": prec[i][1], "U1": 0.01, "dec": dec[i][1], "cov": cov[1]}} for i in range(4)]


def mk_ds(mAP=(0.70, 0.70), nolabel=(1e-3, 1e-3)):
    return {R: {"mAP": mAP[0], "U_over_N": 0.5, "pair": 1e-3, "nolabel": nolabel[0], "S4": 0.5},
            A: {"mAP": mAP[1], "U_over_N": 0.5, "pair": 1e-3, "nolabel": nolabel[1], "S4": 0.5}}


UP3 = [(0.2, 0.3)] * 3 + [(0.2, 0.1)]       # 3 of 4 up
EQ4 = [(0.2, 0.2)] * 4                      # none up, none down
DEC = [(0.5, 0.5)] * 4


def test_all_items_met_at_the_boundaries():
    # precision 3 of 4 strictly up; E1 equal (not down) on 4; mean decoding exactly ref - .01; no-label equal; mAP exactly ref - .008
    cells = mk_cells(UP3, EQ4, [(0.5, 0.49)] * 4)
    r = T.candidacy_one(cells, mk_ds(mAP=(0.700, 0.692), nolabel=(2e-3, 2e-3)))
    assert r["prec_up"] == 3 and r["E1_not_down"] == 4
    assert r["dec_ok"] is True and r["nolabel_ok"] is True and r["mAP_ok"] is True
    assert r["items_met"] is True


def test_equal_precision_is_not_up():
    r = T.candidacy_one(mk_cells(EQ4, EQ4, DEC), mk_ds())
    assert r["prec_up"] == 0 and r["items_met"] is False


def test_two_axes_up_is_not_enough():
    r = T.candidacy_one(mk_cells([(0.2, 0.3)] * 2 + [(0.2, 0.1)] * 2, EQ4, DEC), mk_ds())
    assert r["prec_up"] == 2 and r["items_met"] is False


def test_E1_down_on_two_axes_fails():
    r = T.candidacy_one(mk_cells(UP3, [(0.3, 0.2)] * 2 + [(0.3, 0.3)] * 2, DEC), mk_ds())
    assert r["E1_not_down"] == 2 and r["items_met"] is False


def test_decoding_just_below_tolerance_fails():
    r = T.candidacy_one(mk_cells(UP3, EQ4, [(0.5, 0.4899)] * 4), mk_ds())
    assert r["dec_ok"] is False and r["items_met"] is False


def test_nolabel_higher_fails():
    r = T.candidacy_one(mk_cells(UP3, EQ4, DEC), mk_ds(nolabel=(1e-3, 1.0001e-3)))
    assert r["nolabel_ok"] is False and r["items_met"] is False


def test_mAP_just_below_tolerance_fails():
    r = T.candidacy_one(mk_cells(UP3, EQ4, DEC), mk_ds(mAP=(0.700, 0.6919)))
    assert r["mAP_ok"] is False and r["items_met"] is False


def test_missing_values_are_NA_and_not_met():
    cells = mk_cells(UP3, EQ4, DEC); cells[0][A]["prec"] = None; cells[1][A]["dec"] = None
    r = T.candidacy_one(cells, mk_ds(mAP=(0.70, None)))
    assert r["prec_na"] == 1 and r["prec_up"] == 2
    assert r["dec_ok"] is None and r["mAP_ok"] is None and r["mAP_delta"] is None
    assert r["items_met"] is False


@pytest.mark.parametrize("which", ["dec", "nolabel", "mAP"])
def test_a_single_NA_item_is_not_met(which):
    # every other item is met; only one aggregate input is missing -> not met
    cells = mk_cells(UP3, EQ4, DEC); ds = mk_ds()
    if which == "dec":
        cells[2][R]["dec"] = None
    elif which == "nolabel":
        ds[A]["nolabel"] = None
    else:
        ds[R]["mAP"] = None
    r = T.candidacy_one(cells, ds)
    assert r["prec_up"] == 3 and r["E1_not_down"] == 4
    assert r["items_met"] is False


def test_two_of_three_datasets_rule():
    met = {"items_met": True}; no = {"items_met": False}
    assert T.candidacy({"coco_T10W15": met, "nus_base": met, "flickr25k_base": no})["seed_extension_candidate"] is True
    assert T.candidacy({"coco_T10W15": met, "nus_base": no, "flickr25k_base": no})["seed_extension_candidate"] is False
    assert T.candidacy({"coco_T10W15": no, "nus_base": no, "flickr25k_base": no})["datasets_met"] == 0


def test_reference_and_arm_names():
    assert (T.REF, T.ARM) == ("CPD", "WK3") and T.MAP_TOL == 0.008 and T.DEC_TOL == 0.01
