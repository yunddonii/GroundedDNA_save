"""Official-test scoring of encoded text-path refit runs (USER-GATED: run only on the user's decision; plan v4 final step).

Reads <codes_dir>/<run>/extract_{query,db}.npz written by dense_test_codes.py --mode encode and calls the repo's own
evaluation_siglip2.evaluation (the function behind the anchor model's full-T numbers) with the DNA constraint projection on
(GC 40-60 %, homopolymer <= 3; the function's defaults), the dataset's paper mAP@R cut-off (resolve_map_at_r) and the run's
distance mode and codebook size from its args.txt. Reports raw (pre-projection) and BIO mAP@R / mAP per run and the 3-seed mean +- SD.
Usage: score_test_codes.py --codes_dir OUT --runs <epoch dir> [...] --out SCORES.json --i_have_the_users_go
"""
import argparse, json, os, sys

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np                                          # noqa: E402
import evaluation_siglip2 as EV                             # noqa: E402
from slot_role_probe import parse_args_txt                  # noqa: E402

assert EV.__file__.startswith(WT + "/"), EV.__file__


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--codes_dir", required=True); ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--i_have_the_users_go", action="store_true")
    a = ap.parse_args()
    if not a.i_have_the_users_go:
        raise SystemExit("refusing: official-test scoring needs the user's explicit decision (pass --i_have_the_users_go)")
    rows = []
    for d in a.runs:
        args = parse_args_txt(os.path.join(d, "args.txt"))
        nm = os.path.basename(os.path.dirname(os.path.dirname(d.rstrip("/")))) + "__" + os.path.basename(d.rstrip("/"))
        mr = EV.resolve_map_at_r(args.dataset)
        r = EV.evaluation(os.path.join(a.codes_dir, nm), distance_mode=str(getattr(args, "dna_distance_mode", "base")),
                          codebook_size=int(getattr(args, "codebook_size", 32)), bio_project=True, map_at_r=mr, dataset_name=args.dataset)
        bs = r.get("bio_stats", {})
        rows.append({"run": d, "dataset": args.dataset, "seed": int(args.random_seed), "R": mr,
                     "raw_mAP_at_R": bs.get("mAP_at_R_pre_projection"), "bio_mAP_at_R": r.get("mAP_at_R"),
                     "raw_mAP": bs.get("mAP_pre_projection"), "bio_mAP": r.get("mAP"),
                     "bio_unique_db": r.get("unique_code_ratio"), "proj_failed": [bs.get("db_num_proj_failed"), bs.get("qy_num_proj_failed")], "full": r})
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "full"}), flush=True)
    summ = {}
    for k in ("raw_mAP_at_R", "bio_mAP_at_R", "raw_mAP", "bio_mAP", "bio_unique_db"):
        v = [x[k] for x in rows if x[k] is not None]
        summ[k] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "n": len(v)}
    json.dump({"runs": rows, "summary": summ}, open(a.out, "w"), indent=1, default=str); print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
