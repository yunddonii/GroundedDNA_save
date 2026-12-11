"""RO / TSOT validation scoring manifest builder (stageRO/DESIGN_RO_TSOT.md v1 + Amendment 1; adapted from
stageT2CT/score/t2sr_manifest.py: same entry record and identity rules, diff in ro_manifest_vs_t2sr_manifest.diff). Every checkpoint sha
is computed from the file's BYTES; the run's runtime sidecar must name the same sha, epoch and run / checkpoint.

Entries, in run order (36 = 3 datasets x 2 bases x 2 endpoints x (1 base control + 2 arms)), seed 42 only:
  for each dataset (coco, nus, flickr), base (CURB, CPDXB), endpoint in the fixed order P (COCO e044, NUS / Flickr e009), L (e059):
    <BASE>_<ds>_s42_e<ep>        reference base_repro_gate = the existing-base reproduction control: re-extracted on the CURRENT applied
                                 tree, its arrays must equal the T2CT stored code of the same run / endpoint bit for bit and its legacy
                                 mAP@R must equal the T2CT stored compat value within 1e-9 (gate; a failure stops that base's stream:
                                 its comparisons are NOT ESTABLISHED, no fallback, no retry). CPDXB = "CPDB" in T2CT = "TCX BASE".
    <BASE>RO_<ds>_s42_e<ep>      new run (arm RO), compared ONLY with its own base at the same endpoint
    <BASE>TSOT_<ds>_s42_e<ep>    new run (arm TSOT), compared ONLY with its own base at the same endpoint
Args identity (all read from the real args.txt of the entry's epoch dir):
  flags_expected (key -> expected value string; None = key absent): the three new keys free_router_readout, free_router_readout_rank,
  routing_sparse_ot_teacher_only (absent in base runs, which predate them; RO per_slot_lowrank / 192 / False; TSOT shared / 192 / True),
  routing_sparse_ot_gamma_per_eps (base / RO None, TSOT 400.0), plan_distill_target postmask, free_router anchors,
  routing_plan_detach_pool (CPDXB family True, CURB family False), codon_input_mix (CURB and every arm top1; CPDXB base absent).
  arm entries also carry args_diff = the full key diff vs the own base's args.txt at the same epoch: added keys must be exactly the three
  new keys (+ codon_input_mix for CPDXB arms: the CPDXB base ran 11-28, before T2CT added that key), no key removed, and changed values
  only in the run-identity keys (tag, date, save_*_path) plus routing_sparse_ot_gamma_per_eps for TSOT.
Output codes: out/codes/<ds>/e<ep>/<ARM>_<ds>_s42.npz; mechanism records: out/mech/<ds>/e<ep>/<ARM>_<ds>_s42.json.
Usage: ro_manifest.py --out ro_manifest.json   (refuses to overwrite)"""
import argparse
import hashlib
import json
import os
import re
import sys

RESULT = "/home/yschoi/GroundedDNA/result"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
T2 = os.path.join(TD, "stageT2CT", "score")
T2_MAN = os.path.join(T2, "t2sr_manifest.json")
T2_MAN_SHA = "d6fd0d8872a6ff6bc190b46770f3763a889b59f9edaa098ad64c733d89dcced5"
SUF = "+bs+64+e+60+proj_lr+0.001"
SEED = 42
DSNAME = {"coco": "mscoco", "nus": "nuswide", "flickr": "flickr25k"}
RECIPE = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}
PRIMARY = {"coco": 44, "nus": 9, "flickr": 9}
EPOCHS = {"coco": (44, 59), "nus": (9, 59), "flickr": (9, 59)}          # P, L (fixed in advance; no selection)
BASES = {"CURB": {"t2ct_arm": "CURB", "detach": "False", "mix": "top1"},
         "CPDXB": {"t2ct_arm": "CPDB", "detach": "True", "mix": None}}
ARM_TYPES = ("RO", "TSOT")
NEW_KEYS = ("free_router_readout", "free_router_readout_rank", "routing_sparse_ot_teacher_only")
RUN_ID_KEYS = ("tag", "date", "save_log_path", "save_result_path", "save_model_state_path")
N_POP = {"coco": (1000, 9000), "nus": (1050, 9450), "flickr": (500, 4500)}
TOL = 1e-9


def flags_expected(base, arm_type):
    """key -> expected args.txt value string (None = the key must be absent)."""
    f = {"free_router": "anchors", "plan_distill_target": "postmask", "routing_plan_detach_pool": BASES[base]["detach"],
         "routing_sparse_ot_gamma_per_eps": "None"}
    if arm_type == "BASE":
        f.update({k: None for k in NEW_KEYS})
        f["codon_input_mix"] = BASES[base]["mix"]
    elif arm_type == "RO":
        f.update({"free_router_readout": "per_slot_lowrank", "free_router_readout_rank": "192",
                  "routing_sparse_ot_teacher_only": "False", "codon_input_mix": "top1"})
    elif arm_type == "TSOT":
        f.update({"free_router_readout": "shared", "free_router_readout_rank": "192", "routing_sparse_ot_teacher_only": "True",
                  "routing_sparse_ot_gamma_per_eps": "400.0", "codon_input_mix": "top1"})
    else:
        raise ValueError(arm_type)
    return f


def diff_rule(base, arm_type):
    """(added keys, allowed changed keys, required changed keys) of an arm's args.txt vs its own base's at the same epoch."""
    added = set(NEW_KEYS) | ({"codon_input_mix"} if BASES[base]["mix"] is None else set())
    allowed = set(RUN_ID_KEYS) | ({"routing_sparse_ot_gamma_per_eps"} if arm_type == "TSOT" else set())
    required = {"routing_sparse_ot_gamma_per_eps"} if arm_type == "TSOT" else set()
    return sorted(added), sorted(allowed), sorted(required)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_rel(path):
    parts = os.path.normpath(str(path)).split(os.sep)
    for i, x in enumerate(parts):
        if re.search(r"\+(mscoco|nuswide|flickr25k)_setting1_", x):
            return "/".join(parts[i:])
    raise SystemExit(f"[ro-manifest] no run folder in {path}")


def run_dir(ds, tag, result=RESULT):
    pat = re.compile(r"^\d{6}\+" + DSNAME[ds] + "_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    m = sorted(d for d in os.listdir(result) if pat.match(d))
    if len(m) != 1:
        raise SystemExit(f"[ro-manifest] {tag}: {len(m)} run dirs")
    return os.path.join(result, m[0])


def args_map(p):
    d = {}
    for line in open(p):
        m = re.match(r"^([A-Za-z0-9_]+)-", line.rstrip("\n"))
        if m:
            if m.group(1) in d:
                raise SystemExit(f"[ro-manifest] {p}: duplicate key {m.group(1)}")
            d[m.group(1)] = line.rstrip("\n")[len(m.group(1)):].lstrip("-")
    return d


def arg_value(p, key):
    return args_map(p).get(key)


def args_diff(arm_args, base_args):
    a, b = args_map(arm_args), args_map(base_args)
    return {"added": sorted(set(a) - set(b)), "removed": sorted(set(b) - set(a)),
            "changed": sorted(k for k in set(a) & set(b) if a[k] != b[k])}


def diff_ok(d, base, arm_type):
    added, allowed, required = diff_rule(base, arm_type)
    bad = []
    if d["added"] != added:
        bad.append(f"added keys {d['added']} != expected {added}")
    if d["removed"]:
        bad.append(f"removed keys {d['removed']}")
    if not set(d["changed"]) <= set(allowed):
        bad.append(f"changed keys outside the allowed set: {sorted(set(d['changed']) - set(allowed))}")
    if not set(required) <= set(d["changed"]):
        bad.append(f"required changed keys missing: {sorted(set(required) - set(d['changed']))}")
    return bad


def entry(ds, arm, base, arm_type, ep, rdir, out=OUT):
    epd = os.path.join(rdir, "epoch_ckpt", f"e{ep:03d}")
    ck = os.path.join(epd, "model_state_dict.pth")
    rt_p = ck + ".runtime.json"
    rt = json.load(open(rt_p))
    ck_sha = sha(ck)
    if rt.get("checkpoint_sha256") != ck_sha:
        raise SystemExit(f"[ro-manifest] {ds} {arm} e{ep}: runtime sidecar sha != file bytes")
    if int(rt.get("checkpoint_epoch_zero_based", -1)) != ep:
        raise SystemExit(f"[ro-manifest] {ds} {arm} e{ep}: runtime epoch {rt.get('checkpoint_epoch_zero_based')}")
    if run_rel(rt.get("checkpoint_path", "")) != run_rel(ck):
        raise SystemExit(f"[ro-manifest] {ds} {arm} e{ep}: runtime record names another run / checkpoint")
    args = os.path.join(epd, "args.txt")
    fx = flags_expected(base, arm_type)
    got = {k: arg_value(args, k) for k in fx}
    if got != fx:
        raise SystemExit(f"[ro-manifest] {ds} {arm} e{ep}: args flags {got} != expected {fx}")
    nq, ng = N_POP[ds]
    return {"dataset": ds, "arm": arm, "base": base, "arm_type": arm_type, "seed": SEED, "epoch": ep,
            "name": f"{arm}_{ds}_s{SEED}_e{ep:03d}", "run_dir": rdir, "epoch_dir": epd, "checkpoint": ck, "checkpoint_sha256": ck_sha,
            "runtime": rt_p, "runtime_sha256": sha(rt_p), "args": args, "args_sha256": sha(args), "flags_expected": fx,
            "config": os.path.join(rdir, "config.pt"), "config_sha256": sha(os.path.join(rdir, "config.pt")),
            "recorded_checkpoint_path": rt.get("checkpoint_path"), "timeout_s": 7200, "threads": 8, "n_query": nq, "n_gallery": ng,
            "role": ("P" if ep == PRIMARY[ds] else "L"),
            "out_npz": os.path.join(out, "codes", ds, f"e{ep:03d}", f"{arm}_{ds}_s{SEED}.npz"),
            "mech_out": os.path.join(out, "mech", ds, f"e{ep:03d}", f"{arm}_{ds}_s{SEED}.json")}


def base_ref(e, t2e, t2_dir=T2):
    """The T2CT stored code of the same run / endpoint (its manifest entry t2e): identity-checked, legacy reference = stored compat."""
    if t2e["checkpoint"] != e["checkpoint"] or t2e["checkpoint_sha256"] != e["checkpoint_sha256"]:
        raise SystemExit(f"[ro-manifest] {e['name']}: T2CT entry names another checkpoint")
    code = t2e["out_npz"]
    stem = os.path.splitext(code)[0]
    side_p, comp_p = stem + ".json", stem + "_compat.json"
    ver_p = os.path.join(t2_dir, "out", "verify", e["dataset"], f"e{e['epoch']:03d}", f"{t2e['name']}_verify.json")
    side, comp, ver = json.load(open(side_p)), json.load(open(comp_p)), json.load(open(ver_p))
    if side.get("npz_sha256") != sha(code) or side.get("checkpoint_sha256") != e["checkpoint_sha256"]:
        raise SystemExit(f"[ro-manifest] {e['name']}: stored code / sidecar / checkpoint identity mismatch")
    leg_c = (comp.get("compat") or {}).get("legacy_mAP_at_R")
    if ver.get("pass") is not True or ver.get("name") != t2e["name"] or not isinstance(leg_c, float) \
            or abs(side["legacy_mAP_at_R"] - leg_c) > TOL:
        raise SystemExit(f"[ro-manifest] {e['name']}: the stored T2CT record did not pass its own gate")
    return {"kind": "base_repro_gate", "t2ct_entry": t2e["name"], "code": code, "code_sha256": sha(code),
            "sidecar": side_p, "sidecar_sha256": sha(side_p), "compat": comp_p, "compat_sha256": sha(comp_p),
            "t2ct_verify": ver_p, "t2ct_verify_sha256": sha(ver_p), "legacy_mAP_at_R": leg_c,
            "checkpoint_sha256": side["checkpoint_sha256"], "source": "T2CT scoring 2026-11-30 (stored code, compat and verify record)"}


def build(result=RESULT, out=OUT, t2_man=T2_MAN, t2_man_sha=T2_MAN_SHA, t2_dir=T2):
    if sha(t2_man) != t2_man_sha:
        raise SystemExit("[ro-manifest] the T2CT manifest is not the recorded file")
    T2E = {(e["dataset"], e["arm"], e["seed"], e["epoch"]): e for e in json.load(open(t2_man))["entries"]}
    entries = []
    for ds in ("coco", "nus", "flickr"):
        for base, bd in BASES.items():
            dirs = {"BASE": run_dir(ds, f"td1_{ds}_{RECIPE[ds]}{base}_N59_s{SEED}", result)}
            for at in ARM_TYPES:
                dirs[at] = run_dir(ds, f"td1_{ds}_{RECIPE[ds]}{base}{at}_N59_s{SEED}", result)
            for ep in EPOCHS[ds]:
                b = entry(ds, base, base, "BASE", ep, dirs["BASE"], out)
                b["reference"] = base_ref(b, T2E[(ds, bd["t2ct_arm"], SEED, ep)], t2_dir)
                entries.append(b)
                for at in ARM_TYPES:
                    x = entry(ds, base + at, base, at, ep, dirs[at], out)
                    d = args_diff(x["args"], b["args"])
                    bad = diff_ok(d, base, at)
                    if bad:
                        raise SystemExit(f"[ro-manifest] {x['name']}: args diff vs own base: {bad}")
                    x["args_diff"] = {"base_args": b["args"], "base_args_sha256": b["args_sha256"], **d}
                    x["reference"] = {"kind": "new_run", "own_base": b["name"], "note": f"{at} arm on base {base}"}
                    entries.append(x)
    assert len(entries) == 36, len(entries)
    return {"schema": "ro_manifest/1", "epochs": {k: list(v) for k, v in EPOCHS.items()}, "primary": PRIMARY, "seed": SEED,
            "bases": sorted(BASES), "arm_types": list(ARM_TYPES), "new_keys": list(NEW_KEYS), "t2ct_manifest": [t2_man, t2_man_sha],
            "purpose": "RO / TSOT validation scoring: <BASE>RO vs <BASE> and <BASE>TSOT vs <BASE> (own base only; arms and bases never "
                       "pooled), 3 datasets x seed 42, endpoints P and L; each base re-extracted first as the reproduction control",
            "entries": entries}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[ro-manifest] {a.out} exists; refusing to overwrite", file=sys.stderr)
        return 1
    m = build()
    with open(a.out + ".tmp", "x") as f:
        json.dump(m, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(f"[ro-manifest] {len(m['entries'])} entries -> {a.out} sha256 {sha(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
