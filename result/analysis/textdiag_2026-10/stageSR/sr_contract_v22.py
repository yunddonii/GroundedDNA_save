"""SR evaluation contract v2.2 (2026-12-11).

User decision 2026-12-11 (verbatim "(b) 해제. 반드시 세 개의 데이터셋에서 해석성 평가를 해야 해."): Flickr25K is no longer provisional;
interpretability is always evaluated on all three datasets.

v2.2 = v2.1 + the Flickr closed-label-group adapter v1 (column names / order confirmed 12-01, AXIS_CHANGE_NOTE 53871d6d; grouping used in
the 12-10 TW follow-up Q2, stageTW/analysis_20261210/out_q2/q2_flickr_rescore.json):
  object    13 labels -> own slot 1
  condition {sky, clouds, sunset, night} -> own slot 2
  scene     {indoor, sea, lake, river, water} -> own slot 4
  ambiguous {portrait, plant_life}: scored like NUS "ambiguous", never judged, not graded, no own slot
  graded nDCG over object / condition / scene; no axis is provisional.
COCO and NUS are unchanged.

sr_data.py, sr_axes.py and sr_score.py are NOT edited (pinned files). apply() changes three module values in this process, after
checking that each still holds its v2.1 value, so the v2.1 scorer code runs unchanged on the v2.2 definition.
"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sr_axes as AX  # noqa: E402
import sr_data as D   # noqa: E402

VERSION = "v2.2"
DECIDED = "2026-12-11 user decision (b): Flickr provisional lifted; all three datasets always evaluated"

V21_FLICKR_GROUPS = {
    "object": ["people", "car", "female", "male", "baby", "animals", "dog", "bird", "tree", "flower", "food", "structures", "transport"],
    "scene": ["indoor", "night", "sunset", "sky", "clouds", "sea", "lake", "river", "water"],
    "ambiguous": ["portrait", "plant_life"],
}
V21_PROVISIONAL = {"flickr"}
V21_FLICKR_GRADED = ["object", "scene"]

FLICKR_GROUPS = {
    "object": ["people", "car", "female", "male", "baby", "animals", "dog", "bird", "tree", "flower", "food", "structures", "transport"],
    "condition": ["sky", "clouds", "sunset", "night"],
    "scene": ["indoor", "sea", "lake", "river", "water"],
    "ambiguous": ["portrait", "plant_life"],
}
FLICKR_GRADED = ["object", "condition", "scene"]
OWN_SLOT = {"coco": {"O": 1, "A": 3, "L": 4}, "nus": {"object": 1, "scene": 4}, "flickr": {"object": 1, "condition": 2, "scene": 4}}
NOT_JUDGED = {"coco": ["O-p", "A1", "L1"], "nus": ["ambiguous"], "flickr": ["ambiguous"]}


def state():
    """'v2.1', 'v2.2' or 'unknown' for the three module values this contract touches."""
    g, p, gr = D.GROUPS["flickr"], AX.PROVISIONAL, AX.GRADED_AXES["flickr"]
    if g == V21_FLICKR_GROUPS and p == V21_PROVISIONAL and gr == V21_FLICKR_GRADED:
        return "v2.1"
    if g == FLICKR_GROUPS and p == set() and gr == FLICKR_GRADED:
        return "v2.2"
    return "unknown"


def apply():
    """Switch this process to v2.2. Idempotent; refuses any module state other than exact v2.1 or v2.2."""
    s = state()
    if s == "v2.2":
        return VERSION
    if s != "v2.1":
        raise RuntimeError(f"sr_contract_v22: unexpected SR module state (GROUPS.flickr={D.GROUPS['flickr']!r}, "
                           f"PROVISIONAL={AX.PROVISIONAL!r}, GRADED_AXES.flickr={AX.GRADED_AXES['flickr']!r})")
    grouped = sorted(sum(FLICKR_GROUPS.values(), []))
    if grouped != sorted(D.FLICKR_COLUMNS):
        raise RuntimeError("sr_contract_v22: Flickr groups do not partition the 24 label columns")
    D.GROUPS["flickr"] = copy.deepcopy(FLICKR_GROUPS)
    AX.PROVISIONAL = set()
    AX.GRADED_AXES["flickr"] = list(FLICKR_GRADED)
    assert state() == "v2.2"
    return VERSION
