"""Stage BB (2026-11-25; plan_backbone_adaptation_20261125.md v2 section 5): checks of the suffix arms' smoke and cells.
  check_bb.py --check-smoke ARM   one Flickr smoke (epochs 0-1): run, args, log lines, checkpoint contents, five scorer outputs and
                                  their suffix-path lines; writes out/<ARM>_smoke/smoke_ok.json with the cell guards (stageV8 formula).
  check_bb.py --check-cells ARM   the three seed-42 cells: run, args, log lines, final + epoch checkpoint contents.
  check_bb.py --check-scoring ARM the fifteen scorer outputs of the cells and their suffix-path lines.
Reference for args: the matching CPD run (stageV8 round 9). Allowed differences: the run-location keys (date, tag, save_* paths; each
run's own values are checked against its own directory, never substituted across runs; 06:33 audit item 5), the four cache paths
(donor -> donor_pfx10), the arm flags, and the new parser keys at their defaults. No model forward; the pretrained CLIP blocks are read
once (CPU, HF offline) to compare the copied blocks. Exit 0 only if every check passes."""
import argparse, glob, json, math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); WT = "/home/yschoi/gdna_textdiag"
R = os.environ.get("BB_RESULT_ROOT", "/home/yschoi/GroundedDNA/result")      # (tests may point both roots at a temporary tree)
OUT_ROOT = os.environ.get("BB_OUT_ROOT", os.path.join(HERE, "out"))
DS = ("coco", "nus", "flickr25k")
GROUP = {"coco": "coco_T10W15", "nus": "nus_base", "flickr25k": "flickr25k_base"}
EPOCH = {"coco": "e044", "nus": "e009", "flickr25k": "e009"}
ROWS_OPT = {"coco_T10W15": 9000, "nus_base": 9450, "flickr25k_base": 4500}; NEPOCH = {"coco_T10W15": 45, "nus_base": 10, "flickr25k_base": 10}
PATH_KEYS = ("siglip2_feature_cache_dir", "eval_cache_dir", "qwen_text_cache_path", "text_whiten_npz")
ARMVAL = {"FZ": {"clip_vision_suffix": "True", "train_clip_vision_blocks": "", "clip_suffix_lr": "1e-05"},
          "VB2": {"clip_vision_suffix": "True", "train_clip_vision_blocks": "10,11", "clip_suffix_lr": "1e-05"}}
FIXED = {"hash_target_mode": "siglip_cos", "use_gumbel_softmax": "False", "num_semantic_parts": "5", "num_codebooks": "5",
         "routing_plan_detach_pool": "True", "routing_key_source": "packed_residual", "freeze_backbone": "True"}
N_SUFFIX = 32
SCORERS = ("mideval", "decoding", "near", "collision", "usage")


def tagof(ds, arm, smoke=False):
    if smoke:
        return f"td1_flickr_V6fK64apG0PS{arm}SMK_s42"
    return {"coco": f"td1_coco_V6c1fK64apG0PSLT10W15{arm}_N44_s42", "nus": f"td1_nus_V6fK64apG0PS{arm}_N9_s42",
            "flickr25k": f"td1_flickr_V6fK64apG0PS{arm}_N9_s42"}[ds]


def rdirs(tag):
    return sorted(glob.glob(os.path.join(R, f"*_{tag}+bs+64+e+60+proj_lr+0.001")))


def rdir(tag):
    m = rdirs(tag)
    return m[0] if len(m) == 1 else None


def presence(tag, reftag, label):
    """(supervision B5) the target run and the CPD reference run must each exist exactly once; both are explicit PASS items."""
    nt, nr = len(rdirs(tag)), len(rdirs(reftag))
    return {f"{label}: target run dir exists exactly once ({nt} found)": nt == 1,
            f"{label}: CPD reference run dir {reftag} exists exactly once ({nr} found)": nr == 1}


def args_raw(d):
    out = {}
    for line in open(os.path.join(d, "args.txt")):
        m = re.match(r"^([A-Za-z0-9_]+)-{2,}(.*)$", line.rstrip("\n"))
        if m:
            out[m.group(1)] = m.group(2)
    return out


# (supervision 06:33 audit item 5) the run-location keys: the ONLY args.txt keys holding the run's date or tag (checked on the CPD smoke
# and CPD COCO runs). Each run's values must describe that run's own directory; they are never compared across runs by substitution.
LOC_KEYS = ("date", "tag", "save_result_path", "save_log_path", "save_model_state_path")
RUN_SUFFIX = "+bs+64+e+60+proj_lr+0.001"


def run_location(a, run_dir, tag, who):
    """Problems of one run's location keys + the run directory's middle segment (dataset / setting) when the name is well formed.
    date = 6 digits and the directory-name prefix; tag = exactly [tag]; save_result_path = the run directory itself (root R, name
    '<date>+<segment>_<tag>+bs+64+e+60+proj_lr+0.001'); save_log_path = save_model_state_path = that directory + '/'."""
    p = []; rd = os.path.normpath(run_dir); base = os.path.basename(rd); date = a.get("date")
    for k in LOC_KEYS:
        if k not in a:
            p.append(f"{who}: run-location key {k} missing")
    if not (isinstance(date, str) and re.fullmatch(r"\d{6}", date)):
        p.append(f"{who}: date {date!r} is not 6 digits"); date = None
    if a.get("tag") != repr([tag]):
        p.append(f"{who}: tag {a.get('tag')!r}, expected {repr([tag])!r}")
    if os.path.normpath(os.path.dirname(rd)) != os.path.normpath(R):
        p.append(f"{who}: run directory {rd!r} is not under the result root {R!r}")
    end = f"_{tag}{RUN_SUFFIX}"; seg = None
    if date is not None and base.startswith(date + "+") and base.endswith(end) and len(base) > len(date) + 1 + len(end):
        seg = base[len(date) + 1:-len(end)]
    else:
        p.append(f"{who}: directory name {base!r} is not '<date {date}>+<segment>{end}'")
    if a.get("save_result_path") != rd:
        p.append(f"{who}: save_result_path {a.get('save_result_path')!r} is not the run directory {rd!r}")
    for k in ("save_log_path", "save_model_state_path"):
        if a.get(k) != rd + "/":
            p.append(f"{who}: {k} {a.get(k)!r} is not {rd + '/'!r}")
    return p, seg


def args_ok(d, ref, arm, tag, reftag):
    a, b = args_raw(d), args_raw(ref); probs = []
    pa, sa = run_location(a, d, tag, "arm"); pb, sb = run_location(b, ref, reftag, "CPD")
    probs += pa + pb
    if sa is not None and sb is not None and sa != sb:
        probs.append(f"run directory segment: arm {sa!r} vs CPD {sb!r}")
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if k in LOC_KEYS:
            continue
        if k in ARMVAL[arm]:
            if va != ARMVAL[arm][k]:
                probs.append(f"{k}={va!r}, expected {ARMVAL[arm][k]!r}")
            continue
        if k in PATH_KEYS:
            if va is None or vb is None or not va.replace("_pfx10", "", 1) == vb or "_pfx10" not in va:
                probs.append(f"{k}: {va!r} is not the _pfx10 counterpart of {vb!r}")
            continue
        if va != vb:
            probs.append(f"{k}: arm {va!r} vs CPD {vb!r}")
    for k, v in FIXED.items():
        if a.get(k) != v:
            probs.append(f"{k}={a.get(k)!r}, expected {v!r}")
    return probs


def finite_epochs(d, n_expected):
    import csv
    rows = list(csv.DictReader(open(os.path.join(d, "log.csv"))))
    bad = [r.get("epoch") for r in rows if not all(math.isfinite(float(v)) for k, v in r.items() if k.startswith("train_loss") and v not in ("", None))]
    return len(rows), bad


def run_log(log):
    return open(log, errors="replace").read() if os.path.exists(log) else ""


def log_checks(txt, arm, n_epochs):
    ok = {"[clip-suffix] active line in the training log": "[clip-suffix] active: layer-10 prefix -> blocks 10-11" in txt,
          "[clip-suffix] init from the verified snapshot line in the training log": "[clip-suffix] init from verified snapshot" in txt}
    grp = re.findall(r"\[clip-suffix\] optimizer group: (\d+) tensors, ([\d,]+) params @ lr=([0-9.e-]+) weight_decay=([0-9.e-]+)", txt)
    lrs = re.findall(r"\[clip-suffix\] epoch (\d+): effective lr ([0-9.e+-]+)", txt)
    if arm == "VB2":
        ok["VB2: one optimizer-group line, 32 tensors, lr 1e-05"] = len(grp) == 1 and grp[0][0] == str(N_SUFFIX) and float(grp[0][2]) == 1e-5
        ok[f"VB2: effective lr 1.000e-05 printed for all {n_epochs} epochs"] = len(lrs) == n_epochs and all(float(x) == 1e-5 for _, x in lrs)
    else:
        ok["FZ: no suffix optimizer group (frozen copy)"] = not grp and not lrs
    return ok


_PRE = {}


def pretrained(run_dir):
    """(supervision B1) the pretrained blocks 10-11 of the VERIFIED snapshot named by the run's prefix cache (never a name-based load)."""
    cache = args_raw(run_dir).get("siglip2_feature_cache_dir")
    if cache not in _PRE:
        sys.path.insert(0, os.environ.get("BB_SOURCE_TREE", WT))
        from dna_utils.clip_suffix_identity import suffix_identity_from_cache, load_vision_blocks
        ident = suffix_identity_from_cache(cache); blk = load_vision_blocks(ident, (10, 11))
        _PRE[cache] = ({f"clip_vision_suffix.{i}.{n}": t for i, b in enumerate((10, 11)) for n, t in blk[b].items()}, ident)
    return _PRE[cache]


def ckpt_checks(path, arm, label, run_dir):
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=False)
    keys = sorted(k for k in sd if k.startswith("clip_vision_suffix."))
    pre, ident = pretrained(run_dir); ok = {}
    ok[f"{label}: pretrained reference = verified prefix snapshot {ident['revision'][:12]} (identity {ident['identity_sha256'][:12]})"] = True
    ok[f"{label}: {N_SUFFIX} clip_vision_suffix tensors with the pretrained shapes"] = (len(keys) == N_SUFFIX and set(keys) == set(pre)
                                                                                  and all(tuple(sd[k].shape) == tuple(pre[k].shape) for k in keys))
    ok[f"{label}: no backbone.* tensor (slim / compact format)"] = not any(k.startswith("backbone.") for k in sd)
    if len(keys) == N_SUFFIX and set(keys) == set(pre):
        same = [torch.equal(sd[k].float(), pre[k].float()) for k in keys]
        if arm == "FZ":
            ok[f"{label}: FZ copy equals the pretrained blocks"] = all(same)
        else:
            ok[f"{label}: VB2 copy differs from the pretrained blocks"] = not all(same)
    return ok


def scorer_checks(out_root, arm, groups, tagfn):
    ok = {}
    for g in groups:
        for k in SCORERS:
            j = os.path.join(out_root, arm, k, f"{g}_s42.json"); lg = j[:-5] + ".log"
            present = os.path.exists(j) and os.path.getsize(j) > 0
            try:
                json.load(open(j)) if present else None; parsed = present
            except Exception:
                parsed = False
            ok[f"{g} {k}: output parsed"] = parsed
            ok[f"{g} {k}: suffix path used ([clip-suffix] active in the scorer log)"] = "[clip-suffix] active" in run_log(lg)
    return ok


def show(ok):
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    return bool(ok) and all(ok.values())


def check_smoke(arm):
    so = os.path.join(OUT_ROOT, f"{arm}_smoke"); tag = tagof("flickr25k", arm, smoke=True); reftag = "td1_flickr_V6fK64apG0PSCPDSMK_s42"
    ok = {}; rc = open(os.path.join(so, "cells.txt")).read().split() if os.path.exists(os.path.join(so, "cells.txt")) else []
    d = rdir(tag); ref = rdir(reftag)
    ok[f"{tag} rc 0"] = rc == [f"0|{tag}"]
    ok.update(presence(tag, reftag, "smoke"))
    ok["smoke: args / epoch / log / checkpoint checks ran (both run dirs unique)"] = bool(d and ref)
    if d and ref:
        probs = args_ok(d, ref, arm, tag, reftag); ok["args = CPD smoke + pfx cache paths + arm flags + new parser keys at defaults"] = not probs
        for p in probs[:20]:
            print("  args:", p)
        n, bad = finite_epochs(d, 2); ok["2 finite epochs"] = n == 2 and not bad
        ok.update(log_checks(run_log(os.path.join(so, f"{tag}.log")), arm, 2))
        ok.update(ckpt_checks(os.path.join(d, "model_state_dict.pth"), arm, "final checkpoint", d))
    ok.update(scorer_checks(so, arm, ("flickr25k_base",), None))
    t = dict(l.split() for l in open(os.path.join(so, "times.txt"))) if os.path.exists(os.path.join(so, "times.txt")) else {}
    wall = int(t["end"]) - int(t["start"]) if "start" in t and "end" in t else None
    ok["smoke cell wall time recorded (10 s .. 3,600 s)"] = wall is not None and 10 <= wall <= 3600
    good = show(ok)
    if good:
        tf = wall / 2.0
        guards = {x: int(max(3600, math.ceil(3 * NEPOCH[x] * tf * ROWS_OPT[x] / 4500 / 600) * 600)) for x in ROWS_OPT}
        sz = os.path.getsize(os.path.join(d, "model_state_dict.pth"))
        json.dump({"arm": arm, "checks": ok, "smoke_wall_s": wall, "guards_s": guards, "final_checkpoint_bytes": sz}, open(os.path.join(so, "smoke_ok.json"), "w"), indent=1)
        print("guards (s):", guards, "final checkpoint bytes:", sz)
    return 0 if good else 1


def check_cells(arm):
    ov = os.path.join(OUT_ROOT, arm); rc = open(os.path.join(ov, "run", "cells.txt")).read().split() if os.path.exists(os.path.join(ov, "run", "cells.txt")) else []
    ok = {}
    for ds in DS:
        tag = tagof(ds, arm); reftag = tag.replace(arm, "CPD", 1); d = rdir(tag); ref = rdir(reftag)
        ok[f"{tag} rc 0"] = f"0|{tag}" in rc
        ok.update(presence(tag, reftag, tag))
        ok[f"{tag}: args / epoch / log / checkpoint checks ran (both run dirs unique)"] = bool(d and ref)
        if not (d and ref):
            continue
        probs = args_ok(d, ref, arm, tag, reftag); ok[f"{tag} args = CPD + pfx paths + arm flags"] = not probs
        for p in probs[:20]:
            print("  args:", p)
        ne = 45 if ds == "coco" else 10
        n, bad = finite_epochs(d, ne); ok[f"{tag} {ne} finite epochs"] = n == ne and not bad
        ok.update({f"{tag} {k}": v for k, v in log_checks(run_log(os.path.join(ov, "run", f"{tag}.log")), arm, ne).items()})
        ok.update(ckpt_checks(os.path.join(d, "model_state_dict.pth"), arm, f"{tag} final", d))
        ok.update(ckpt_checks(os.path.join(d, "epoch_ckpt", EPOCH[ds], "model_state_dict.pth"), arm, f"{tag} {EPOCH[ds]}", d))
    return 0 if show(ok) else 1


def check_scoring(arm):
    return 0 if show(scorer_checks(OUT_ROOT, arm, tuple(GROUP.values()), None)) else 1


if __name__ == "__main__":
    # (supervision B4) real options: check_bb.py --check-smoke ARM | --check-cells ARM | --check-scoring ARM (exactly one)
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    for opt in ("--check-smoke", "--check-cells", "--check-scoring"):
        g.add_argument(opt, choices=sorted(ARMVAL), metavar="ARM")
    a = ap.parse_args()
    if a.check_smoke:
        sys.exit(check_smoke(a.check_smoke))
    if a.check_cells:
        sys.exit(check_cells(a.check_cells))
    sys.exit(check_scoring(a.check_scoring))
