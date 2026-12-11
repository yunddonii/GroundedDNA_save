"""Write PINS_NF.txt (sha256sum -c format): every source the NF runner can import (superset: whole dna_utils and GD baseline
packages) and every data / annotation / lexicon / cache index file it reads, except the official ID lists test.txt and
database.txt (read by the pinned sr_axes.build_axes only for its train/official disjointness assertion; never opened by the NF
tools, and refused by the SRB path guard). Any unreadable file -> exit 1 and no PIN file (tmp is removed).
Usage: make_nf_pins.py --out PINS_NF.txt"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nf_common as N  # noqa: E402
C, D = N.C, N.D

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "/home/yschoi/gdna_textdiag"


def files():
    out = [os.path.join(HERE, f) for f in ("nf_common.py", "nf_manifest.py", "nf_extract.py", "nf_score.py", "nf_table.py",
                                          "nf_static_check.py", "run_nf.sh", "run_nf_prod.sh", "nf_size_check.sh", "make_nf_pins.py", "run_nf_mutants.py",
                                          "manifest/NF_MANIFEST_s42.json")]
    out += [os.path.join(N.BASE_DIR, f) for f in ("srb_common.py", "srb_extract.py", "srb_score.py")]
    out += [os.path.join(C.PROD_SR, f) for f in ("sr_data.py", "sr_score.py", "sr_metrics.py", "sr_axes.py", "sr_text.py",
                                                 "lexicon_action.txt", "lexicon_place.txt")]
    out += sorted(glob.glob(os.path.join(REPO, "dna_utils", "*.py"))) + [os.path.join(REPO, "evaluation_siglip2.py")]
    out += sorted(p for p in glob.glob(os.path.join(C.GD, "baseline", "**", "*.py"), recursive=True) if "__pycache__" not in p)
    man = json.load(open(os.path.join(HERE, "manifest", "NF_MANIFEST_s42.json")))
    for ds, d in man["datasets"].items():
        sub = d["substitute_features"]
        out += [sub["path"], sub["meta"], sub["image_ids"], sub["opt_train_rows"], sub["train_all_rows"],
                os.path.join(D.SETTING1[ds], "train.txt"), d["template"]["path"]]
        for r in d["ours"].values():
            out += [r["path"], r["sidecar"]]
        for m in d["methods"].values():
            for role in ("estar", "final"):
                if m[role].get("status") == "listed":
                    out.append(m[role]["path"])
    c = man["control"]
    cs = c["substitute_features"]
    for e in c["rows"].values():
        out += [e["path"], e["expected_npz"], os.path.splitext(e["expected_npz"])[0] + ".json"]
    out += [c["template"], cs["path"], cs["meta"], cs["image_ids"], cs["opt_train_rows"], cs["train_all_rows"],
            os.path.join(D.SETTING1["coco"], "train.txt")]
    out += [r["path"] for r in c["ours"].values()] + [r["path"] for r in c["expected_values"].values()]
    # annotation inputs opened by the pinned sr_axes / sr_data on the COCO control path (category names, captions)
    out += [D.INSTANCES["val2014"]] + [os.path.join(D.CAPTION_DIR, f"captions_{sp}.json") for sp in ("train2014", "val2014")]
    seen, uniq = set(), []
    for p in out:
        rp = os.path.realpath(p)
        if rp not in seen:
            seen.add(rp)
            uniq.append(rp)
    return uniq


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    tmp = a.out + ".tmp"
    try:
        lines = []
        for p in files():
            C.guard_path(p, "pin")
            lines.append(f"{C.sha(p)}  {p}")
        with open(tmp, "w") as f:
            f.write("\n".join(lines) + "\n")
        os.replace(tmp, a.out)
    except Exception as e:  # noqa: BLE001
        if os.path.exists(tmp):
            os.remove(tmp)
        print(f"[nf-pins] FAILED, no PIN written: {e!r}", file=sys.stderr)
        return 1
    print(f"[nf-pins] {len(lines)} entries -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
