"""S4 (follow-up audit 2026-11-25): manifest of the 21 SR validation extractions. Reads files and hashes them; loads no
model and extracts nothing.

Targets: CPD s42; CURRENT s42-44; text-OFF s42-44 x COCO / NUS / Flickr. Run dirs are resolved exactly like
stageV8/run_step.sh rdir() (one match under $RR or $R); the checkpoint is the end-epoch slim checkpoint the existing
scorers use (COCO epoch_ckpt/e044, NUS / Flickr epoch_ckpt/e009). The stored V4 reference = the ONE stored
offline_mideval JSON in the arm's canonical directory (CANONICAL below: the CURRENT reference is the digest-pinned
stageV7/out_v4/CURRENT that stageV8/compare_step.py uses) whose result_dir is that epoch directory and whose .log has
'[postbio] mode BIOG'. Every other BIOG record for the same checkpoint is listed under other_records (several stages
wrote mideval JSONs of post-hoc PATCHED models -- global-codon heads, re-quantisation -- under the same result_dir, so
those values legitimately differ) and is not used. Missing items are recorded, never substituted.
Each entry also records the run's config.pt hash (read by dna_utils/args_txt_sign.py through parse_args_txt), and the
manifest records the pins file (PINS_SR.json path + sha256) the launcher verifies.
Usage: build_extract_manifest.py --pins PINS_SR.json --out out/extract_manifest.json
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
HERE = os.path.join(TD, "stageSR")
R = "/home/yschoi/GroundedDNA/result"
RR = "/data/yschoi/gdna_fixedh_route/steps/result"
EPOCH = {"coco": "e044", "nus": "e009", "flickr": "e009"}
TIMEOUT_S = {"coco": 7200, "nus": 7200, "flickr": 3600}     # per extraction (encode 10k / 10.5k / 5k rows on CPU + legacy eval)
THREADS = 8
DSNAME = {"coco": "MSCOCO", "nus": "NUSWIDE", "flickr": "Flickr25k"}
TAGS = {
    "CPD": {"coco": "td1_coco_V6c1fK64apG0PSLT10W15CPD_N44_s{s}", "nus": "td1_nus_V6fK64apG0PSCPD_N9_s{s}",
            "flickr": "td1_flickr_V6fK64apG0PSCPD_N9_s{s}"},
    "CURRENT": {"coco": "td1_coco_V6c1fK64apG0PSLT10W15_N44_s{s}", "nus": "td1_nus_V6fK64apG0PS_N9_s{s}",
                "flickr": "td1_flickr_V6fK64apG0PS_N9_s{s}"},
    "OFF": {"coco": "td1_coco_S2cK64G0OFFW15_N44_s{s}", "nus": "td1_nus_S2cK64G0OFF_N9_s{s}",
            "flickr": "td1_flickr_S2condK64G0OFF_N9_s{s}"},
}
SEEDS = {"CPD": (42,), "CURRENT": (42, 43, 44), "OFF": (42, 43, 44)}
CANONICAL = {"CPD": ["stageV8/out/CPD/mideval"], "CURRENT": ["stageV7/out_v4/CURRENT/mideval"],
             "OFF": ["stageRA/ctlw/out/mideval", "stageVG/out/mideval"]}
PINNED_TOOLS = ["stageSR/sr_codes.py", "stageSR/sr_score.py", "stageSR/sr_metrics.py", "stageSR/sr_axes.py",
                "stageSR/sr_data.py", "stageSR/sr_text.py", "stageSR/v4_check.py", "stageRA/postbio_score.py",
                "stageRA/slot_aware_projection.py"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rdir(tag):
    m = sorted(glob.glob(f"{RR}/*_{tag}+bs+64+e+60+proj_lr+0.001") + glob.glob(f"{R}/*_{tag}+bs+64+e+60+proj_lr+0.001"))
    return m


def stored_mideval_index():
    """result_dir (realpath) -> list of (json path, eval_mAP_at_R, n_val, n_db, epoch) for BIOG-mode records."""
    out = subprocess.run(["grep", "-rl", "--include=*.json", '"eval_mAP_at_R"', TD], capture_output=True, text=True)
    idx = {}
    for p in sorted(out.stdout.split()):
        try:
            d = json.load(open(p))
        except (ValueError, OSError):
            continue
        if not isinstance(d, dict) or "result_dir" not in d or "eval_mAP_at_R" not in d:
            continue
        log = os.path.splitext(p)[0] + ".log"
        if not os.path.exists(log) or "[postbio] mode BIOG:" not in open(log, errors="replace").read():
            continue
        idx.setdefault(os.path.realpath(d["result_dir"]), []).append(
            {"path": p, "eval_mAP_at_R": d["eval_mAP_at_R"], "n_val": d.get("n_val"), "n_db": d.get("n_db"),
             "epoch": d.get("epoch"), "R": d.get("eval_mAP_R_cutoff")})
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pins", required=True)
    a = ap.parse_args()
    idx = stored_mideval_index()
    entries, missing = [], []
    for arm in ("CPD", "CURRENT", "OFF"):
        for ds in ("coco", "nus", "flickr"):
            for s in SEEDS[arm]:
                tag = TAGS[arm][ds].format(s=s)
                e = {"arm": arm, "dataset": ds, "seed": s, "tag": tag, "epoch_dir_name": EPOCH[ds],
                     "timeout_s": TIMEOUT_S[ds], "threads": THREADS,
                     "out_npz": os.path.join(HERE, "out", "codes", f"{arm}_{ds}_s{s}.npz")}
                m = rdir(tag)
                if len(m) != 1:
                    e["problem"] = f"{len(m)} run dirs"
                    missing.append(e)
                    entries.append(e)
                    continue
                epd = os.path.join(m[0], "epoch_ckpt", EPOCH[ds])
                ck = os.path.join(epd, "model_state_dict.pth")
                e.update(run_dir=m[0], epoch_dir=epd, checkpoint=ck)
                for f, k in ((ck, "checkpoint_sha256"), (os.path.join(epd, "args.txt"), "args_sha256"),
                             (ck + ".runtime.json", "runtime_sha256"), (os.path.join(m[0], "config.pt"), "config_sha256")):
                    if os.path.exists(f):
                        e[k] = sha(f)
                    else:
                        e.setdefault("problem", "")
                        e["problem"] += f" missing {os.path.basename(f)}"
                recs = idx.get(os.path.realpath(epd), [])
                canon_dirs = [os.path.join(TD, c) for c in CANONICAL[arm]]
                canon = [r for r in recs if os.path.dirname(r["path"]) in canon_dirs]
                e["canonical_dirs"] = CANONICAL[arm]
                e["other_records"] = [{"path": r["path"], "eval_mAP_at_R": r["eval_mAP_at_R"]} for r in recs if r not in canon]
                if len(canon) != 1:
                    e.setdefault("problem", "")
                    e["problem"] += f" {len(canon)} canonical stored BIOG offline_mideval records"
                else:
                    c = canon[0]
                    e["stored_record"] = c
                    e["stored_record_sha256"] = sha(c["path"])
                    e["stored_mAP_at_R"] = c["eval_mAP_at_R"]
                    e["stored_n_val"], e["stored_n_db"] = c["n_val"], c["n_db"]
                    e["n_other_records_same_value"] = sum(1 for r in e["other_records"]
                                                          if r["eval_mAP_at_R"] == c["eval_mAP_at_R"])
                if "problem" in e:
                    missing.append(e)
                entries.append(e)
    man = {"n_entries": len(entries), "n_problems": len(missing), "entries": entries,
           "tool_sha256": {t: sha(os.path.join(TD, t)) for t in PINNED_TOOLS if os.path.exists(os.path.join(TD, t))},
           "built_by_sha256": sha(os.path.abspath(__file__)),
           "pins": {"path": os.path.realpath(a.pins), "sha256": sha(a.pins)}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(man, open(a.out, "w"), indent=1)
    print(json.dumps({"n_entries": len(entries), "n_problems": len(missing),
                      "problems": [(x["arm"], x["dataset"], x["seed"], x.get("problem")) for x in missing]}))


if __name__ == "__main__":
    main()
