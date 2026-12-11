"""D3 -- relative parameter shift of the stage-BB CLIP suffix copies (blocks 10-11) against the verified pretrained snapshot.

Observation only. Per tensor, in float64:
    rel      = ||theta - theta0||_F / ||theta0||_F            (NA when ||theta0|| = 0)
    radial   = <theta - theta0, theta0> / ||theta0||^2         (signed scale change along theta0; < 0 = shrink)
    orth_rel = ||(theta - theta0) - radial * theta0|| / ||theta0||   (change of direction, relative)
    max_abs  = max |theta - theta0|,  n_changed = #elements with theta != theta0,
    shrink_sign_frac = among changed elements with theta0 != 0, the share whose change has the sign of -theta0.
Aggregates (part / block / parameter family, and part / block, and part) pool the sums of squares and the inner products.
Nothing is excluded from the per-tensor table; the "matrices only" aggregate is reported next to the all-tensor one.

A parameter shift is not a function change, not evidence of too little / enough depth, and not Auto-RGN (a gradient-norm
ratio). CPU, read-only, no forward pass, no training. Each checkpoint is read once; its sha256 must equal the training run's
own runtime sidecar record (listed in the fixed manifest); the bytes that were hashed are the bytes loaded.

Usage: d3_shift.py run --manifest M --manifest_sha256 S --out DIR      (DIR must not exist)
Exit: 0 ok, 1 refused / failed (message on stderr; nothing is retried).
"""
import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
import time

import torch

TREE = "/home/yschoi/gdna_textdiag"           # shared tree that provides dna_utils.clip_suffix_identity (pinned)
BLOCKS = (10, 11)
PARTS = ("vision", "text")
PREFIX = {"vision": "clip_vision_suffix.", "text": "clip_text_suffix."}
REF_PREFIX = {"vision": "vision_model.encoder.layers.", "text": "text_model.encoder.layers."}
# arm -> expected args.txt flags. A flag absent from args.txt (introduced after that run) counts as off / ''.
ARM_EXPECT = {
    "FZ": {"clip_vision_suffix": True, "train_clip_vision_blocks": "", "clip_text_suffix": False, "train_clip_text_blocks": ""},
    "VB2": {"clip_vision_suffix": True, "train_clip_vision_blocks": "10,11", "clip_text_suffix": False, "train_clip_text_blocks": ""},
    "VTB2": {"clip_vision_suffix": True, "train_clip_vision_blocks": "10,11", "clip_text_suffix": True, "train_clip_text_blocks": "10,11"},
}
ARM_PARTS = {"FZ": ("vision",), "VB2": ("vision",), "VTB2": ("vision", "text")}
ALLOWED_DTYPES = {(torch.float32, torch.float32), (torch.float32, torch.float16)}   # (checkpoint, reference)
FAMILIES = ("attn_qkv", "attn_out", "mlp_fc1", "mlp_fc2", "ln1", "ln2")
FORBIDDEN_FRAGMENTS = ("refit", "official", "quarantine", "/stageT/out", "/stageTA/out", "setting1/test.txt",
                       "setting1/database.txt", "setting1/query.txt")
HEX64 = re.compile(r"[0-9a-f]{64}")
LABEL = ("D3 observation: relative parameter shift of CLIP suffix blocks 10-11 vs the verified pretrained snapshot; "
         "not a function change, not depth evidence, not Auto-RGN")


class D3Error(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------------------------- inputs
def guard_path(path, what):
    p = os.path.realpath(str(path))
    for frag in FORBIDDEN_FRAGMENTS:
        if frag in str(path) or frag in p:
            raise D3Error(f"{what}: forbidden path ({frag!r}): {path}")
    return p


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def read_checked(path, expected, what):
    """Read ONCE; the sha256 must equal the required expected value; the returned bytes are the ones the caller loads."""
    if not isinstance(expected, str) or not HEX64.fullmatch(expected):
        raise D3Error(f"{what}: required sha256 missing or malformed ({expected!r})")
    with open(guard_path(path, what), "rb") as f:
        raw = f.read()
    got = sha_bytes(raw)
    if got != expected:
        raise D3Error(f"{what}: sha256 {got} != expected {expected}")
    return raw


ARGS_LINE = re.compile(r"^([A-Za-z0-9_]+)-+(.*)$")


def parse_args_txt(text):
    """args.txt lines are key + dash padding + value. Only the flags D3 reads are used; none of them can be negative, so the
    known dash-padding ambiguity (a leading minus merging into the padding) does not apply to them."""
    out = {}
    for line in text.splitlines():
        m = ARGS_LINE.match(line.rstrip("\n"))
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def _flag_bool(v):
    if v is None:
        return False
    if v in ("True", "False"):
        return v == "True"
    raise D3Error(f"boolean flag with value {v!r}")


def check_arm_args(arm, args):
    if arm not in ARM_EXPECT:
        raise D3Error(f"unknown arm {arm!r}")
    exp = ARM_EXPECT[arm]
    got = {"clip_vision_suffix": _flag_bool(args.get("clip_vision_suffix")),
           "train_clip_vision_blocks": args.get("train_clip_vision_blocks", ""),
           "clip_text_suffix": _flag_bool(args.get("clip_text_suffix")),
           "train_clip_text_blocks": args.get("train_clip_text_blocks", "")}
    bad = {k: (got[k], exp[k]) for k in exp if got[k] != exp[k]}
    if bad:
        raise D3Error(f"{arm}: args.txt flags differ from the arm (got, expected): {bad}")
    return got


def load_checkpoint(raw):
    """The bytes were hashed against the training run's own record before this call. weights_only=False matches the path that
    already loaded these stage-BB checkpoints (stageBB/check_bb.py ckpt_checks, check-cells PASS); no other load mode is tried."""
    try:
        sd = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001 -- any unpickling failure is a refusal, not a retry
        raise D3Error(f"checkpoint could not be loaded: {type(e).__name__}: {e}")
    if not isinstance(sd, dict):
        raise D3Error(f"checkpoint is not a state dict ({type(sd).__name__})")
    return sd


# ---------------------------------------------------------------------------------------------------------------- mapping
def family_of(k):
    if k.startswith("self_attn.") and k.split(".")[1] in ("q_proj", "k_proj", "v_proj"):
        return "attn_qkv"
    if k.startswith("self_attn.out_proj."):
        return "attn_out"
    if k.startswith("mlp.fc1."):
        return "mlp_fc1"
    if k.startswith("mlp.fc2."):
        return "mlp_fc2"
    if k.startswith("layer_norm1."):
        return "ln1"
    if k.startswith("layer_norm2."):
        return "ln2"
    raise D3Error(f"unknown parameter family for block key {k!r}")


def map_keys(sd, part, ref_blocks, arm):
    """One-to-one map  <PREFIX[part]><i>.<k>  ->  reference block BLOCKS[i], key k. Missing or extra keys refuse; so does any
    suffix key of a part the arm must not have."""
    for p in PARTS:
        if p not in ARM_PARTS[arm]:
            stray = sorted(k for k in sd if k.startswith(PREFIX[p]))
            if stray:
                raise D3Error(f"{arm}: unexpected {p} suffix tensors in the checkpoint, e.g. {stray[:3]}")
    ck = {k for k in sd if k.startswith(PREFIX[part])}
    expected = {}
    for i, b in enumerate(BLOCKS):
        if b not in ref_blocks or not ref_blocks[b]:
            raise D3Error(f"{part}: reference block {b} missing")
        for k in ref_blocks[b]:
            expected[f"{PREFIX[part]}{i}.{k}"] = (b, k)
    missing, extra = sorted(set(expected) - ck), sorted(ck - set(expected))
    if missing or extra:
        raise D3Error(f"{arm}/{part}: key mapping not one-to-one: missing {missing[:3]} ({len(missing)}), extra {extra[:3]} ({len(extra)})")
    if len(set(expected.values())) != len(expected):
        raise D3Error(f"{part}: reference keys are not distinct")
    return expected


# ----------------------------------------------------------------------------------------------------------------- arithmetic
def tensor_stats(t, t0, name="tensor"):
    if tuple(t.shape) != tuple(t0.shape):
        raise D3Error(f"{name}: shape {tuple(t.shape)} != reference {tuple(t0.shape)}")
    if (t.dtype, t0.dtype) not in ALLOWED_DTYPES:
        raise D3Error(f"{name}: dtype pair (checkpoint {t.dtype}, reference {t0.dtype}) not allowed")
    if not bool(torch.isfinite(t).all()) or not bool(torch.isfinite(t0).all()):
        raise D3Error(f"{name}: non-finite value in the checkpoint or the reference")
    a, b = t.detach().to(torch.float64).reshape(-1), t0.detach().to(torch.float64).reshape(-1)
    d = a - b
    ref_sq, d_sq, dot = float((b * b).sum()), float((d * d).sum()), float((d * b).sum())
    n0 = math.sqrt(ref_sq)
    changed = d != 0
    n_changed = int(changed.sum())
    c2 = changed & (b != 0)
    shrink = float((torch.sign(d[c2]) == -torch.sign(b[c2])).double().mean()) if int(c2.sum()) else None
    if n0 > 0:
        radial = dot / ref_sq
        orth_sq = max(d_sq - 2 * radial * dot + radial * radial * ref_sq, 0.0)
        rel, orth_rel = math.sqrt(d_sq) / n0, math.sqrt(orth_sq) / n0
    else:
        radial = rel = orth_rel = None
    return {"numel": int(a.numel()), "ndim": int(t.dim()), "dtype_ckpt": str(t.dtype), "dtype_ref": str(t0.dtype),
            "ref_norm": n0, "delta_norm": math.sqrt(d_sq), "rel": rel, "radial": radial, "orth_rel": orth_rel,
            "max_abs": float(d.abs().max()) if d.numel() else 0.0, "n_changed": n_changed, "shrink_sign_frac": shrink,
            "_ref_sq": ref_sq, "_d_sq": d_sq, "_dot": dot}


def aggregate(stats):
    ref_sq = sum(s["_ref_sq"] for s in stats)
    d_sq = sum(s["_d_sq"] for s in stats)
    dot = sum(s["_dot"] for s in stats)
    out = {"n_tensors": len(stats), "numel": sum(s["numel"] for s in stats), "ref_norm": math.sqrt(ref_sq),
           "delta_norm": math.sqrt(d_sq), "max_abs": max((s["max_abs"] for s in stats), default=0.0),
           "n_changed": sum(s["n_changed"] for s in stats)}
    if ref_sq > 0:
        r = dot / ref_sq
        out.update(rel=math.sqrt(d_sq / ref_sq), radial=r,
                   orth_rel=math.sqrt(max(d_sq - 2 * r * dot + r * r * ref_sq, 0.0) / ref_sq))
    else:
        out.update(rel=None, radial=None, orth_rel=None)
    return out


def part_stats(sd, part, ref_blocks, arm):
    mapping = map_keys(sd, part, ref_blocks, arm)
    per = []
    for ck in sorted(mapping):
        b, k = mapping[ck]
        s = tensor_stats(sd[ck], ref_blocks[b][k], ck)
        s.update(key=ck, ref_key=f"{REF_PREFIX[part]}{b}.{k}", block=b, family=family_of(k))
        per.append(s)
    aggs = []
    for b in list(BLOCKS) + ["all"]:
        sel_b = [s for s in per if b == "all" or s["block"] == b]
        for fam in list(FAMILIES) + ["all", "matrices_only"]:
            if fam == "all":
                sel = sel_b
            elif fam == "matrices_only":
                sel = [s for s in sel_b if s["ndim"] == 2]
            else:
                sel = [s for s in sel_b if s["family"] == fam]
            if sel:
                aggs.append(dict(aggregate(sel), block=b, family=fam))
    return per, aggs


def strip_private(rows):
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


# ------------------------------------------------------------------------------------------------------------- controls
def arithmetic_controls():
    """Synthetic, deterministic: pure scaling gives rel = radial = alpha and orth 0; an orthogonal step gives radial 0."""
    g = torch.Generator().manual_seed(20261126)
    x = torch.randn(64, 32, generator=g, dtype=torch.float32)
    alpha = 0.01
    s1 = tensor_stats((x.double() * (1 + alpha)).float(), x, "control_scale")
    u = torch.randn(64, 32, generator=g, dtype=torch.float64)
    xd = x.double()
    u = u - (u * xd).sum() / (xd * xd).sum() * xd
    eps = 1e-3
    y = (xd + eps * u / u.norm() * xd.norm()).float()
    s2 = tensor_stats(y, x, "control_orth")
    z = tensor_stats(x.clone(), x, "control_equal")
    zero = tensor_stats(torch.ones(4), torch.zeros(4), "control_zero_ref")
    checks = {
        "scale: |rel - alpha| <= 1e-6": abs(s1["rel"] - alpha) <= 1e-6,
        "scale: |radial - alpha| <= 1e-6": abs(s1["radial"] - alpha) <= 1e-6,
        "scale: orth_rel <= 1e-6": s1["orth_rel"] <= 1e-6,
        "orth: |radial| <= 1e-6": abs(s2["radial"]) <= 1e-6,
        "orth: |orth_rel - 1e-3| <= 1e-6": abs(s2["orth_rel"] - eps) <= 1e-6,
        "equal: delta_norm == 0 and n_changed == 0": z["delta_norm"] == 0.0 and z["n_changed"] == 0,
        "zero reference: rel is NA": zero["rel"] is None and zero["radial"] is None,
    }
    if not all(checks.values()):
        raise D3Error(f"arithmetic control failed: {[k for k, v in checks.items() if not v]}")
    return checks


def fz_negative_control(row_label, part_per):
    bad = [s["key"] for s in part_per if s["n_changed"] != 0 or s["delta_norm"] != 0.0]
    if bad:
        raise D3Error(f"{row_label}: FZ negative control failed -- {len(bad)} frozen suffix tensors differ from the "
                      f"pretrained snapshot, e.g. {bad[:3]}")


def block_swap_control(sd, ref_blocks, part):
    """The suffix's first block compared with reference block 11 (not 10) must differ: the comparison can tell blocks apart."""
    stats = []
    for k in ref_blocks[BLOCKS[1]]:
        stats.append(tensor_stats(sd[f"{PREFIX[part]}0.{k}"], ref_blocks[BLOCKS[1]][k], f"swap:{k}"))
    agg = aggregate(stats)
    if not (agg["rel"] is not None and agg["rel"] > 0):
        raise D3Error("block-swap control failed: suffix block 0 equals reference block 11")
    return {"rel_block0_vs_ref11": agg["rel"]}


# -------------------------------------------------------------------------------------------------------------- reference
class Reference:
    """Verified pretrained snapshot via dna_utils.clip_suffix_identity (the stage-BB identity path); one identity for all rows."""

    def __init__(self, identity_fn=None, text_identity_fn=None, vision_loader=None, text_loader=None):
        if identity_fn is None:
            if TREE not in sys.path:
                sys.path.insert(0, TREE)
            from dna_utils import clip_suffix_identity as CSI
            identity_fn, text_identity_fn = CSI.suffix_identity_from_cache, CSI.text_suffix_identity_from_cache
            vision_loader, text_loader = CSI.load_vision_blocks, CSI.load_text_blocks
            self.module_file = os.path.realpath(CSI.__file__)
        else:
            self.module_file = None
        self._idf, self._tidf, self._vl, self._tl = identity_fn, text_identity_fn, vision_loader, text_loader
        self.identity = None
        self.cache_dirs = {}
        self._verified = set()
        self._blocks = {}

    def blocks(self, cache_dir, part):
        """Verify (once per cache dir and part) that the run's cache resolves to the same verified snapshot, then return that
        snapshot's blocks 10-11 of the part (loaded once)."""
        if (part, cache_dir) not in self._verified:
            ident = (self._idf if part == "vision" else self._tidf)(cache_dir)
            self.cache_dirs.setdefault(cache_dir, {})[part] = {
                "identity_sha256": ident["identity_sha256"], "revision": ident["revision"],
                "weight_sha256": ident["weight_sha256"], "snapshot_dir": ident["snapshot_dir"]}
            if self.identity is None:
                self.identity = ident
            elif ident["identity_sha256"] != self.identity["identity_sha256"]:
                raise D3Error(f"{cache_dir} ({part}): resolves to another pretrained identity than the first row's")
            self._verified.add((part, cache_dir))
        key = (part, self.identity["identity_sha256"])
        if key not in self._blocks:
            self._blocks[key] = (self._vl if part == "vision" else self._tl)(self.identity, BLOCKS)
        return self._blocks[key]


# ------------------------------------------------------------------------------------------------------------------ run
def load_manifest(path, expected_sha):
    raw = read_checked(path, expected_sha, "manifest")
    m = json.loads(raw)
    if m.get("schema") != "d3_manifest/1" or not isinstance(m.get("rows"), list) or not m["rows"]:
        raise D3Error("manifest schema / rows invalid")
    need = ("arm", "dataset", "epoch", "role", "run_dir", "ckpt_path", "ckpt_sha256_record", "args_path", "args_sha256",
            "runtime_path", "runtime_sha256", "cache_dir")
    for r in m["rows"]:
        miss = [k for k in need if k not in r or r[k] in (None, "")]
        if miss:
            raise D3Error(f"manifest row {r.get('arm')}/{r.get('dataset')}/{r.get('epoch')} lacks {miss}")
        if r["role"] not in ("endpoint", "trajectory"):
            raise D3Error(f"manifest role {r['role']!r}")
    keys = [(r["arm"], r["dataset"], r["epoch"]) for r in m["rows"]]
    if len(set(keys)) != len(keys):
        raise D3Error("manifest has duplicate (arm, dataset, epoch) rows")
    if m["rows"][0]["arm"] != "FZ":
        raise D3Error("the first manifest row must be an FZ row (the negative control runs first)")
    return m


def process_row(r, ref, swap_done):
    label = f"{r['arm']}/{r['dataset']}/e{int(r['epoch']):03d}"
    rt = json.loads(read_checked(r["runtime_path"], r["runtime_sha256"], f"{label} runtime"))
    if rt.get("checkpoint_sha256") != r["ckpt_sha256_record"]:
        raise D3Error(f"{label}: runtime sidecar record differs from the manifest")
    if int(rt.get("checkpoint_epoch_zero_based", -1)) != int(r["epoch"]):
        raise D3Error(f"{label}: runtime sidecar epoch {rt.get('checkpoint_epoch_zero_based')} != manifest epoch")
    if os.path.realpath(rt.get("checkpoint_path", "")) != os.path.realpath(r["ckpt_path"]):
        raise D3Error(f"{label}: runtime sidecar names another checkpoint path")
    args = parse_args_txt(read_checked(r["args_path"], r["args_sha256"], f"{label} args.txt").decode())
    flags = check_arm_args(r["arm"], args)
    if os.path.realpath(args.get("siglip2_feature_cache_dir", "")) != os.path.realpath(r["cache_dir"]):
        raise D3Error(f"{label}: args.txt cache dir differs from the manifest")
    raw = read_checked(r["ckpt_path"], r["ckpt_sha256_record"], f"{label} checkpoint")
    sd = load_checkpoint(raw)
    out = {"label": label, "arm": r["arm"], "dataset": r["dataset"], "epoch": int(r["epoch"]), "role": r["role"],
           "ckpt_path": r["ckpt_path"], "ckpt_sha256": sha_bytes(raw), "ckpt_sha256_matches_run_record": True,
           "flags": flags, "context": {k: args.get(k) for k in ("clip_suffix_lr", "clip_text_suffix_lr", "weight_decay",
                                                                   "batch_size", "stop_after_epoch")},
           "n_state_tensors": len(sd), "parts": {}}
    for part in ARM_PARTS[r["arm"]]:
        rb = ref.blocks(r["cache_dir"], part)
        per, aggs = part_stats(sd, part, rb, r["arm"])
        if r["arm"] == "FZ":
            fz_negative_control(label + "/" + part, per)
        if part == "vision" and not swap_done.get("vision"):
            out["block_swap_control"] = block_swap_control(sd, rb, part)
            swap_done["vision"] = True
        out["parts"][part] = {"per_tensor": strip_private(per), "aggregates": aggs}
    del sd, raw
    return out


def fmt(x, nd=6):
    return "NA" if x is None else f"{x:.{nd}g}"


def write_table(res, path):
    L = [f"# D3 relative parameter shift (CLIP suffix blocks 10-11 vs pretrained {res['identity'].get('revision', '')[:12]})", "",
         res["label"] + ".", "",
         "rel = ||theta-theta0||/||theta0|| pooled over the part; radial < 0 = shrink along theta0; orth = change of direction.", "",
         "## Endpoints", "", "| arm | dataset | epoch | part | rel | radial | orth_rel | rel block10 | rel block11 | rel matrices | max abs | changed / numel |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in res["rows"]:                                   # endpoint table
        if row["role"] != "endpoint":
            continue
        for part, P in row["parts"].items():
            A = {(a["block"], a["family"]): a for a in P["aggregates"]}
            a = A[("all", "all")]
            L.append(f"| {row['arm']} | {row['dataset']} | {row['epoch']} | {part} | {fmt(a['rel'])} | {fmt(a['radial'])} | "
                     f"{fmt(a['orth_rel'])} | {fmt(A[(10, 'all')]['rel'])} | {fmt(A[(11, 'all')]['rel'])} | "
                     f"{fmt(A[('all', 'matrices_only')]['rel'])} | {fmt(a['max_abs'])} | {a['n_changed']} / {a['numel']} |")
    L += ["", "## Trajectory (every saved epoch checkpoint, endpoints included; secondary)", "",
          "| arm | dataset | epoch | part | rel | radial | orth_rel | max abs |", "|---|---|---|---|---|---|---|---|"]
    for row in res["rows"]:
        for part, P in row["parts"].items():
            a = next(x for x in P["aggregates"] if x["block"] == "all" and x["family"] == "all")
            L.append(f"| {row['arm']} | {row['dataset']} | {row['epoch']} | {part} | {fmt(a['rel'])} | {fmt(a['radial'])} | "
                     f"{fmt(a['orth_rel'])} | {fmt(a['max_abs'])} |")
    L += ["", "## Per-family (endpoints, block all)", "", "| arm | dataset | part | family | rel | radial | orth_rel |", "|---|---|---|---|---|---|---|"]
    for row in res["rows"]:
        if row["role"] != "endpoint":
            continue
        for part, P in row["parts"].items():
            for a in P["aggregates"]:
                if a["block"] == "all" and a["family"] in FAMILIES:
                    L.append(f"| {row['arm']} | {row['dataset']} | {part} | {a['family']} | {fmt(a['rel'])} | {fmt(a['radial'])} | {fmt(a['orth_rel'])} |")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


def run(manifest, manifest_sha, out_dir, threads=8, ref=None):
    if os.path.exists(out_dir):
        raise D3Error(f"output {out_dir} exists; D3 runs once")
    torch.set_num_threads(int(threads))
    t0 = time.time()
    m = load_manifest(manifest, manifest_sha)
    controls = {"arithmetic": arithmetic_controls()}
    ref = ref or Reference()
    rows, swap_done = [], {}
    for r in m["rows"]:
        rows.append(process_row(r, ref, swap_done))
    fz = [x["label"] for x in rows if x["arm"] == "FZ"]
    if not fz:
        raise D3Error("no FZ row: the negative control did not run")
    controls["fz_negative"] = {"rows": fz, "all_exactly_zero": True}
    controls["block_swap"] = next((x["block_swap_control"] for x in rows if "block_swap_control" in x), None)
    if controls["block_swap"] is None:
        raise D3Error("block-swap control did not run")
    ident = dict(ref.identity or {})
    imported = {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        # absolute paths only: some extension modules report a bare relative name (e.g. '_ops.py'), which would resolve
        # against the working directory
        if isinstance(f, str) and os.path.isabs(f) and os.path.isfile(f) and os.path.realpath(f).startswith(TREE + "/"):
            imported[os.path.relpath(os.path.realpath(f), TREE)] = sha_bytes(open(f, "rb").read())
    res = {"tool": "d3_shift.py", "tool_sha256": sha_bytes(open(os.path.abspath(__file__), "rb").read()),
           "imported_tree_sources": dict(sorted(imported.items())),
           "label": LABEL, "manifest": os.path.realpath(manifest), "manifest_sha256": manifest_sha,
           "identity": {k: ident.get(k) for k in ("revision", "identity_sha256", "weight_sha256", "snapshot_dir", "weight_file")},
           "cache_dirs": ref.cache_dirs, "identity_module": ref.module_file, "controls": controls,
           "excluded_tensors": [], "rows": rows,
           "env": {"torch": torch.__version__, "threads": torch.get_num_threads(), "python": sys.version.split()[0]},
           "elapsed_s": round(time.time() - t0, 1)}
    os.makedirs(out_dir)
    p = os.path.join(out_dir, "D3_shift.json")
    with open(p + ".tmp", "w") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    os.replace(p + ".tmp", p)
    write_table(res, os.path.join(out_dir, "D3_TABLE.md"))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--manifest", required=True)
    r.add_argument("--manifest_sha256", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    try:
        res = run(a.manifest, a.manifest_sha256, a.out, a.threads)
    except (D3Error, OSError, ValueError, RuntimeError) as e:
        print(f"[d3] refused: {e}", file=sys.stderr)
        return 1
    print(f"[d3] done: {len(res['rows'])} rows, {res['elapsed_s']} s -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
