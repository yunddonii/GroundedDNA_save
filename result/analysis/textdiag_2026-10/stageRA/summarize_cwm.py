"""Table for the 1-3 what-if (codeword_memory_whatif.py): per dataset and mode, the seed mean (min–max over seeds) of each reading.
Usage: summarize_cwm.py out_cwm/ > SUMMARY_CWM.md"""
import glob, json, os, sys

import numpy as np

KEYS = [("codeword_agree_with_T", "codeword agreement with T"), ("plan_top1_agree_with_T", "plan top-1 agreement with T"),
        ("plan_HI_with_T", "plan overlap with T"), ("slots_per_patch", "slots / patch"), ("empty_slot_rate", "empty slots"),
        ("slot_token_cos", "slot-token cos"), ("mass_ratio_primary_slot1", "primary → slot 1 mass ratio"),
        ("mass_ratio_other_slot2", "other → slot 2 mass ratio")]
MODES = ["T", "D", "C", "MX", "AM"]


def main():
    d = sys.argv[1]; by = {}
    for p in sorted(glob.glob(os.path.join(d, "cwm_*.json"))):
        r = json.load(open(p)); by.setdefault(r["dataset"], []).append(r)
    L = ["# 1-3 what-if: codeword-memory routing at inference (no training) — v6 base finals, 1000 held-out training rows (Flickr 500)", "",
         "T = caption routing (teacher); D = deployment as trained (student); C = codebook-mean anchors; MX = OT with cost 1 − max_k cos(patch, "
         "codeword k of slot m); AM = argmax over the same score, no OT. Seed mean (min–max over seeds). Descriptive, no test; retrieval not measured.", ""]
    for ds, rs in by.items():
        L += [f"## {ds} ({len(rs)} seeds)", "", "| reading | " + " | ".join(MODES) + " |", "|---|" + "---|" * len(MODES)]
        for k, name in KEYS:
            cells = []
            for m in MODES:
                v = [r["modes"][m][k]["mean"] for r in rs if m in r["modes"] and isinstance(r["modes"][m].get(k), dict)]
                cells.append("—" if not v else f"{np.mean(v):.3f} ({min(v):.3f}–{max(v):.3f})")
            if any(c != "—" for c in cells):
                L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("")
    print("\n".join(L))


if __name__ == "__main__":
    main()
