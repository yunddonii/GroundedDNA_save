"""SRB-s42 (SR baseline comparison, MS-COCO, seed 42) -- shared constants, guards and bit rules.

Status: a substitute-feature exploratory comparison, post hoc on the selection validation set. The baselines were trained on
the v6prov cache's CLIP global features (now unreadable, /data I/O errors). Here their heads run on the SR cache's global
features (same CLIP model, revision and source images; not byte-identical). Nothing here bypasses
baseline.base_model.verify_checkpoint_data_context in general: only the isolated tools in this folder accept a checkpoint,
and only one listed in the SRB manifest.

The SR modules (stageSR/sr_*.py) are imported read-only; this folder never modifies them.
"""
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SR_DIR = os.environ.get("SR_SRC", os.path.dirname(HERE))
if SR_DIR not in sys.path:
    sys.path.insert(0, SR_DIR)

import sr_data as D  # noqa: E402
import sr_score as SC  # noqa: E402

GD = "/home/yschoi/GroundedDNA"
PROD_SR = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR"   # production SR modules
PARAMS_ROOT = os.path.join(GD, "params_baseline_d6")
SUB_CACHE = D.CACHE["coco"]                       # SR cache (substitute features)
SUB_FEATURES = os.path.join(SUB_CACHE, "visual_global.f16.npy")
ORIG_CACHE = "/data/yschoi/groundeddna_cache_v6prov/mscoco_clip_tokens"   # training cache (unreadable now)
CURRENT_CODES = os.path.join(SR_DIR, "out", "codes_attempt2_20261125", "CURRENT_coco_s42.npz")
OH_OLD_NPZ = os.path.join(GD, "result/analysis/current_vs_oh_decoding_20261109/oh/coco_T10W15_s42.npz")
OH_OLD_AUDIT = os.path.join(GD, "result/analysis/current_vs_oh_decoding_20261109/oh/coco_T10W15_s42.audit.json")
PROVENANCE = os.path.join(GD, "docs/paper_draft/tables/d6_validation_selected_30bit/provenance.json")
N_BITS = 30
D_IN = 512
LABEL = ("substitute-feature exploratory comparison; post hoc on the selection validation set "
         "(E* was chosen on the same 1,000 validation queries by the D6 raw 15-base Hamming mAP@R)")

# method -> E* (D6 P0s1 validation selection). Cross-checked by srb_manifest against two /home records:
# provenance.json cells[].estar and the P0refit directory suffix _e<E*>.
ESTAR = {"cibhash": 4, "cimon": 139, "mls3rduh": 149, "greedyhash": 59, "bihalf": 119, "oh": 169,
         "sdc_paper": 94, "hhch": 64, "crovca": 4}
# method key -> (params u0 directory name, P0s1/P0refit leaf prefix, provenance cell method, accepted checkpoint-config
# method names = the baseline.base_model._build_method aliases of that method)
NAMES = {
    "cibhash": ("cibhash", "cibhash", "cibhash", ("cibhash",)),
    "cimon": ("cimon", "cimon", "cimon", ("cimon",)),
    "mls3rduh": ("mls3rduh", "mls3rduh", "mls3rduh", ("mls3rduh",)),
    "greedyhash": ("greedyhash", "greedyhash", "greedyhash", ("greedyhash", "greedy-hash", "greedy_hash")),
    "bihalf": ("bihalf", "bihalf", "bihalf", ("bihalf", "bi-half", "bi_half")),
    "oh": ("oh", "oh", "oh", ("oh",)),
    "sdc_paper": ("sdc-paper", "sdc_paper", "sdc-paper", ("sdc",)),
    "hhch": ("hhch", "hhch", "hhch", ("hhch",)),
    "crovca": ("crovca", "crovca", "crovca", ("crovca",)),
}
assert set(NAMES) == set(ESTAR)

# Path fragments that must never reach an SRB tool (official / refit / test / quarantined artifacts).
FORBIDDEN_FRAGMENTS = ("P0refit", "_dnaeval", "refit", "official", "quarantine", "setting1/test.txt",
                       "setting1/database.txt", "setting1/query.txt", "/stageT/out", "/stageTA/out")


class SRBError(RuntimeError):
    pass


# Declared substitute-feature identity (SR cache meta.json, 2026-10-22 build). Checked against the meta bytes actually read.
EXPECTED_IDENTITY = {"backbone": "openai/clip-vit-base-patch16",
                     "model_revision": "57c216476eefef5ab752ec549e440a49ae4ae5f3",
                     "dtype": "float16", "D_proj": 512, "N": 10000,
                     "canonical_transform": {"resize": [224, 224], "interpolation": "bilinear", "crop": False,
                                             "normalization": "openai_clip"},
                     "image_normalize_mean": [0.48145466, 0.4578275, 0.40821073],
                     "image_normalize_std": [0.26862954, 0.26130258, 0.27577711]}
HEX64 = re.compile(r"[0-9a-f]{64}")


def read_checked(path, expected, what):
    """Read the file ONCE; its sha256 must equal a required expected value (missing / malformed = error). The returned
    bytes are the ones the caller then parses / loads, so the checked bytes are the used bytes."""
    if not isinstance(expected, str) or not HEX64.fullmatch(expected):
        raise SRBError(f"{what}: required sha256 missing or malformed ({expected!r})")
    with open(guard_path(path, what), "rb") as f:
        raw = f.read()
    got = hashlib.sha256(raw).hexdigest()
    if got != expected:
        raise SRBError(f"{what}: sha256 {got} != expected {expected}")
    return raw


def read_observed(path, what):
    """Read the file ONCE and return (bytes, sha256) -- for an input with no earlier record (newly observed)."""
    with open(guard_path(path, what), "rb") as f:
        raw = f.read()
    return raw, hashlib.sha256(raw).hexdigest()


def meta_identity(meta):
    hp = meta.get("hf_provenance") or {}
    if not isinstance(hp, dict):
        raise SRBError("meta hf_provenance is not a mapping")
    def num(v):
        try:
            return int(v)
        except (TypeError, ValueError):
            return v
    return {"backbone": meta.get("backbone"), "model_revision": hp.get("model_revision"), "dtype": meta.get("dtype"),
            "D_proj": num(meta.get("D_proj")), "N": num(meta.get("N")),
            "canonical_transform": meta.get("canonical_transform"),
            "image_normalize_mean": meta.get("image_normalize_mean"), "image_normalize_std": meta.get("image_normalize_std")}


def check_identity(meta):
    """The meta bytes read must declare exactly the expected cache / model / preprocessing identity."""
    got = meta_identity(meta)
    bad = {k: (got.get(k), v) for k, v in EXPECTED_IDENTITY.items() if got.get(k) != v}
    if bad:
        raise SRBError(f"substitute-feature identity mismatch (got, expected): {bad}")
    return got


def production_modules():
    """Production entries refuse SR modules imported from anywhere but PROD_SR (the SR_SRC hook is for synthetic tests)."""
    import sr_axes, sr_metrics, sr_text  # noqa: E401
    mods = {"sr_axes": sr_axes, "sr_data": D, "sr_metrics": sr_metrics, "sr_score": SC, "sr_text": sr_text}
    prod = os.path.realpath(PROD_SR)
    bad = {k: m.__file__ for k, m in mods.items() if os.path.dirname(os.path.realpath(m.__file__)) != prod}
    if bad:
        raise SRBError(f"SR modules not imported from the production directory {PROD_SR}: {bad}")
    return {k: {"path": os.path.realpath(m.__file__), "sha256": sha(m.__file__)} for k, m in mods.items()}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_rows(rows):
    return hashlib.sha256(np.asarray(rows, dtype=np.int64).tobytes()).hexdigest()


def guard_path(path, what):
    """Refuse a forbidden path. Applied to every file an SRB tool opens."""
    p = os.path.realpath(str(path))
    for frag in FORBIDDEN_FRAGMENTS:
        if frag in str(path) or frag in p:
            raise SRBError(f"{what}: forbidden path ({frag!r}): {path}")
    return p


def guard_checkpoint(path):
    """Only a stage-1 (opt_train-only) seed-42 30-bit MS-COCO checkpoint under params_baseline_d6."""
    p = guard_path(path, "checkpoint")
    root = os.path.realpath(PARAMS_ROOT) + "/"
    if not p.startswith(root):
        raise SRBError(f"checkpoint outside {PARAMS_ROOT}: {path}")
    leaf = os.path.basename(os.path.dirname(p))
    if "_mscoco_30b_P0s1_seed42_" not in leaf or not os.path.basename(p).startswith("epoch_"):
        raise SRBError(f"not a P0s1 seed-42 30-bit MS-COCO epoch checkpoint: {path}")
    return p


def native_bits(z):
    """Native baseline rule (baseline/base_model.py sign() then 0 -> +1): bit 1 iff z >= 0. z must be finite."""
    z = np.asarray(z)
    if not np.isfinite(z).all():
        raise SRBError("non-finite pre-sign value")
    return (z >= 0).astype(np.uint8)


def gt0_bits(z):
    """Rule of the 2026-11-09 OH extraction (extract_oh_matched.py: continuous_code > 0): bit 1 iff z > 0."""
    z = np.asarray(z)
    if not np.isfinite(z).all():
        raise SRBError("non-finite pre-sign value")
    return (z > 0).astype(np.uint8)


def cache_rows_for_paths(paths, image_ids, n_expected=None):
    """Canonical (train.txt-relative) image paths -> SR cache rows via the cache's image_ids.json. Missing or duplicate
    paths are input errors."""
    if n_expected is not None and len(image_ids) != n_expected:
        raise SRBError(f"image_ids has {len(image_ids)} rows, expected {n_expected}")
    pos = {}
    for i, s in enumerate(image_ids):
        if s in pos:
            raise SRBError(f"duplicate image id in the cache: {s}")
        pos[s] = i
    canon = SC.canonical_paths(paths, D.DS_ROOT["coco"])
    if len(set(canon)) != len(canon):
        raise SRBError("duplicate paths in the population")
    missing = [p for p in canon if p not in pos]
    if missing:
        raise SRBError(f"{len(missing)} population paths are not in the cache (first {missing[0]})")
    return np.asarray([pos[p] for p in canon], dtype=np.int64)


def check_split_membership(q_cache_rows, g_cache_rows, opt_train_rows, train_all_rows):
    """Gallery = exactly the cache's opt_train rows; queries = exactly train_all minus opt_train (the carved validation)."""
    opt = set(np.asarray(opt_train_rows).tolist())
    val = set(np.asarray(train_all_rows).tolist()) - opt
    if set(np.asarray(g_cache_rows).tolist()) != opt or len(g_cache_rows) != len(opt):
        raise SRBError("gallery rows are not exactly the opt_train rows")
    if set(np.asarray(q_cache_rows).tolist()) != val or len(q_cache_rows) != len(val):
        raise SRBError("query rows are not exactly the carved validation rows")
    return True


def load_json(path):
    with open(guard_path(path, "json")) as f:
        return json.load(f)
