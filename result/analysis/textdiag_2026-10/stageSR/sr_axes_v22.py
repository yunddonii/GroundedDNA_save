"""SR contract v2.2 train-only axis builder (supervision findings SRV22-VALIDATION-ENTRY-READS-OFFICIAL / SR22-TRAIN-ONLY-FULL-ENTRY,
2026-12-11).

The frozen v2.1 builder sr_axes.build_axes (044f330c) opens setting1 test.txt and database.txt through sr_data.official_paths for one
assertion: the train split shares no row with the official query / DB-only rows. The v2.2 entry must not read those files. This module:

1. admits the train split by IDENTITY instead: setting1 train.txt must have the sha256 and row count recorded in the frozen admission
   record below. Those exact bytes were used by the released stage-TW SR run of 2026-12-10 (PINS_TWSR.txt pins them; run_tw_sr.rc 0,
   all six dataset x endpoint streams rc 0), in which the frozen build_axes ran its official-overlap assertion for COCO, NUS and Flickr.
   The disjointness therefore rests on that record; this module does not re-establish it and does not claim more than it.
2. builds the axes with a copy of the frozen build_axes body without that one assertion line. Everything else is the frozen code
   (same train rows and order, same label matrices, same caption axes, same partition assertion); module values are read live, so
   sr_contract_v22.apply() takes effect. check_v22_entry.py compares this body with the frozen source text.
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sr_axes as AX  # noqa: E402
import sr_data as D   # noqa: E402

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
# Frozen admission record (values copied from PINS_TWSR.txt / PINS_SR_attempt2_20261125.json; evidence files bound by sha256).
TRAIN_ADMISSION = {
    "coco": {"rel": "MSCOCO/setting1/train.txt", "rows": 10000,
             "sha256": "23654f5427c93f84a36be133098db4eb9bcf0bdf311be5f205313c97e10fed41"},
    "nus": {"rel": "NUSWIDE/setting1/train.txt", "rows": 10500,
            "sha256": "91bbb6c8c2eb6b738a647a0aa996705a17b89c3122433db20e524643831cbd10"},
    "flickr": {"rel": "Flickr25k/setting1/train.txt", "rows": 5000,
               "sha256": "16320e1b7afb0b8ec138e26ad2aa3348bc09a733332ce2354122c1f2b7c47108"},
}
ADMISSION_EVIDENCE = {
    os.path.join(TD, "stageTW/sr/PINS_TWSR.txt"): "f1c6af102373a73fd67c44e3516bb1410e9b6ae6f7e181842749562b8fd5bbf2",
    os.path.join(TD, "stageTW/sr/run_tw_sr.log"): "280213f36e9f6f579bb9a1892c2a13ad71bbcf85c02b753b3a3ce152e926d3de",
}
FROZEN_SR_AXES_SHA = "044f330c31d92698a36a3cc3603442e4aeba052ac3c024cc9c7378a02fd97380"
LAST_ADMISSION = {}   # dataset -> admission record of the last build in this process (read by the v2.2 entry's sidecar)


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def admit_train_split(ds):
    """Refuse unless setting1 train.txt is byte-identical to the admitted one and the evidence files are unchanged."""
    a = TRAIN_ADMISSION[ds]
    p = os.path.join(D.SETTING1[ds], "train.txt")
    if os.path.relpath(p, D.DATASET_ROOT) != a["rel"]:
        raise RuntimeError(f"sr_axes_v22: unexpected train split path {p}")
    got = _sha(p)
    if got != a["sha256"]:
        raise RuntimeError(f"sr_axes_v22: {ds} train.txt sha256 {got} is not the admitted {a['sha256']}")
    for ep, want in ADMISSION_EVIDENCE.items():
        if _sha(ep) != want:
            raise RuntimeError(f"sr_axes_v22: admission evidence changed: {ep}")
    if _sha(AX.__file__) != FROZEN_SR_AXES_SHA:
        raise RuntimeError("sr_axes_v22: sr_axes.py is not the frozen 044f330c")
    return {"dataset": ds, "train_txt": p, "train_txt_sha256": got, "rows": a["rows"],
            "evidence": dict(ADMISSION_EVIDENCE), "basis": "released stage-TW SR run 2026-12-10 (frozen build_axes overlap assertion)"}


def build_axes_train_only(ds, lex_dir=AX.HERE, with_captions=True):
    """dict axis -> {"M": bool [N, V], "vocab": [...], "provisional": bool}; plus "_paths" (train.txt order)."""
    LAST_ADMISSION[ds] = admit_train_split(ds)
    paths, lab = D.train_split(ds)
    assert len(paths) == TRAIN_ADMISSION[ds]["rows"], (ds, len(paths))
    axes = {}
    if ds == "coco":
        names = D.coco_category_names_alphabetical()
        assert lab.shape[1] == 80
        axes["O"] = {"M": lab.astype(bool), "vocab": names, "provisional": False}
        keep = [i for i, n in enumerate(names) if n != "person"]
        axes["O-p"] = {"M": lab[:, keep].astype(bool), "vocab": [names[i] for i in keep], "provisional": False,
                       "note": "sensitivity of O, not an independent axis"}
        if with_captions:
            A, L, av, lv = AX.caption_axes(paths, lex_dir, k=2)
            A1, L1, _, _ = AX.caption_axes(paths, lex_dir, k=1)
            axes["A"] = {"M": AX._to_matrix(A, av), "vocab": av, "provisional": False,
                         "note": "action-word sharing, not a relation-tuple test"}
            axes["L"] = {"M": AX._to_matrix(L, lv), "vocab": lv, "provisional": False}
            axes["A1"] = {"M": AX._to_matrix(A1, av), "vocab": av, "provisional": False, "note": ">=1 caption sensitivity"}
            axes["L1"] = {"M": AX._to_matrix(L1, lv), "vocab": lv, "provisional": False, "note": ">=1 caption sensitivity"}
    else:
        cols = D.NUS_COLUMNS if ds == "nus" else D.FLICKR_COLUMNS
        assert lab.shape[1] == len(cols), (ds, lab.shape, len(cols))
        prov = ds in AX.PROVISIONAL
        for g, members in D.GROUPS[ds].items():
            idx = [cols.index(m) for m in members]
            axes[g] = {"M": lab[:, idx].astype(bool), "vocab": members, "provisional": prov}
        grouped = sorted(sum(D.GROUPS[ds].values(), []))
        assert grouped == sorted(cols), "label groups do not partition the columns"
    axes["_paths"] = paths
    axes["_labels"] = lab
    return axes


def _official_trap(*_a, **_k):
    raise RuntimeError("SR v2.2 entry: official split access (setting1 test.txt / database.txt) is forbidden")


def install():
    """Route sr_score.main's axis construction to the train-only builder and trap every official-split reader in this process."""
    AX.build_axes = build_axes_train_only
    D.official_paths = _official_trap
    D.official_query_paths = _official_trap
    D.official_db_only_paths = _official_trap
    D._split_paths = _official_trap
