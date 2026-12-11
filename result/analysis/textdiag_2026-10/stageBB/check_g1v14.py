"""Stage BB G1V14 (plan_backbone_adaptation_20261125.md v2.1 section 5.1): with every new flag off and the old cache, the CPD Flickr
smoke (epochs 0-1) under the BB source must equal the stored CPD smoke run (round 9, pre-BB source) bit for bit.

  check_g1v14.py --new RUN_DIR --ref RUN_DIR --out JSON
Checks (all must hold; exit 0 only then):
  1. log.csv: the same header in the same order, the same number of rows (>= 2), every cell string-equal (as written).
  2. config.pt: keys(new) = keys(ref) + the three BB parser keys, those at their defaults (clip_vision_suffix False,
     train_clip_vision_blocks '', clip_suffix_lr 1e-05); every shared key equal, except declared run-location keys whose values contain
     the run's own tag (tag, save_* paths, config_path, hash_path) - those must equal the reference value with the tag replaced, up to the
     run-directory date prefix.
  3. model_state_dict.pth: the same keys, every tensor torch.equal; no clip_vision_suffix.* key.
  4. model_state_dict.pth.runtime.json: the same checkpoint epoch and effective Sinkhorn epsilon.
"""
import argparse, csv, json, math, os, re, sys

import torch

NEW_KEYS = {"clip_vision_suffix": False, "train_clip_vision_blocks": "", "clip_suffix_lr": 1e-05}
LOC_KEYS = {"tag", "save_result_path", "save_log_path", "config_path", "save_model_state_path", "hash_path"}
DATE = re.compile(r"/\d{6}\+")


def cfg(d):
    c = torch.load(os.path.join(d, "config.pt"), map_location="cpu", weights_only=False)
    return dict(c) if isinstance(c, dict) else dict(vars(c))


def tagstr(t):
    """config.pt stores --tag as a one-element list (seen on the CPD smoke run)."""
    return t[0] if isinstance(t, list) and len(t) == 1 and isinstance(t[0], str) else t


def loc_equal(new, ref, new_tag, ref_tag):
    if isinstance(new, list) and isinstance(ref, list):
        return len(new) == len(ref) and all(loc_equal(a, b, new_tag, ref_tag) for a, b in zip(new, ref))
    if not (isinstance(new, str) and isinstance(ref, str)):
        return new == ref
    return DATE.sub("/D+", new) == DATE.sub("/D+", ref.replace(ref_tag, new_tag))


def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def check(new, ref):
    ok, info = {}, {}
    ln = list(csv.reader(open(os.path.join(new, "log.csv"))))
    lr = list(csv.reader(open(os.path.join(ref, "log.csv"))))
    diff = [(i, j, ln[i][j], lr[i][j]) for i in range(min(len(ln), len(lr))) for j in range(min(len(ln[i]), len(lr[i])))
            if ln[i][j] != lr[i][j]]
    ok["log.csv: same header, >= 2 epoch rows, every cell equal"] = (len(ln) == len(lr) and len(ln) >= 3 and ln[0] == lr[0]
                                                                    and all(len(a) == len(b) for a, b in zip(ln, lr)) and not diff)
    info["log_rows"] = len(ln) - 1; info["log_columns"] = len(ln[0]) if ln else 0; info["log_differences_first3"] = diff[:3]
    cn, cr = cfg(new), cfg(ref)
    nt, rt = tagstr(cn.get("tag")), tagstr(cr.get("tag"))
    ok["config: both tags are single strings"] = isinstance(nt, str) and isinstance(rt, str)
    if not ok["config: both tags are single strings"]:
        nt, rt = str(nt), str(rt)
    extra = sorted(set(cn) - set(cr)); missing = sorted(set(cr) - set(cn))
    ok["config: new keys = the three BB parser keys"] = extra == sorted(NEW_KEYS) and not missing
    ok["config: BB parser keys at their defaults"] = all(k in cn and cn[k] == v and type(cn[k]) is type(v) for k, v in NEW_KEYS.items())
    shared = sorted(set(cn) & set(cr))
    # (v2, 2026-11-25 06:14) 'date' = config.py time.strftime("%y%m%d") at run creation. v1 did not declare it and failed on the real
    # G1V14 run ('261125' vs '261124'; every other config key, the log and the checkpoint were equal). It may differ only when each
    # value is 6 digits and equals the date prefix of ITS OWN run directory.
    dates_ok = all(isinstance(c.get("date"), str) and re.fullmatch(r"\d{6}", c["date"]) and os.path.basename(os.path.normpath(d)).startswith(c["date"] + "+")
                   for c, d in ((cn, new), (cr, ref)))
    ok["config: 'date' = each run directory's own date prefix"] = bool(dates_ok)
    bad = [k for k in shared if k not in LOC_KEYS and k != "date" and not same(cn[k], cr[k])]
    badloc = [k for k in shared if k in LOC_KEYS and not loc_equal(cn[k], cr[k], nt, rt)]
    ok["config: every shared key equal (run-location keys equal up to tag and date)"] = not bad and not badloc
    info.update({"config_extra": extra, "config_missing": missing, "config_unequal": bad[:10], "config_loc_unequal": badloc,
                 "tags": [nt, rt], "n_shared_keys": len(shared)})
    sn = torch.load(os.path.join(new, "model_state_dict.pth"), map_location="cpu", weights_only=False)
    sr = torch.load(os.path.join(ref, "model_state_dict.pth"), map_location="cpu", weights_only=False)
    sn = sn.get("model_state_dict", sn) if isinstance(sn, dict) else sn
    sr = sr.get("model_state_dict", sr) if isinstance(sr, dict) else sr
    tens = [k for k in sr if torch.is_tensor(sr[k])]
    neq = [k for k in tens if k in sn and not (torch.is_tensor(sn[k]) and sn[k].dtype == sr[k].dtype and sn[k].shape == sr[k].shape
                                               and torch.equal(sn[k], sr[k]))]
    ok["checkpoint: same keys, every tensor equal"] = sorted(sn) == sorted(sr) and len(tens) > 0 and not neq
    ok["checkpoint: no clip_vision_suffix.* key"] = not any(str(k).startswith("clip_vision_suffix.") for k in sn)
    info.update({"checkpoint_tensors": len(tens), "checkpoint_unequal_first3": neq[:3]})
    jn = json.load(open(os.path.join(new, "model_state_dict.pth.runtime.json")))
    jr = json.load(open(os.path.join(ref, "model_state_dict.pth.runtime.json")))
    ok["runtime sidecar: same epoch and effective epsilon"] = (jn["checkpoint_epoch_zero_based"] == jr["checkpoint_epoch_zero_based"]
                                                               and jn["effective_sinkhorn_epsilon"] == jr["effective_sinkhorn_epsilon"])
    return ok, info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--new", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    ok, info = check(a.new, a.ref)
    for k, v in ok.items():
        print(("PASS " if v else "FAIL ") + k)
    res = {"pass": all(ok.values()), "checks": ok, "info": info, "new": a.new, "ref": a.ref}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
