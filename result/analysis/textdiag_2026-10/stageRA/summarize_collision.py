"""Collision decomposition summary (2026-11-01): per dataset and setting, means over seeds 42-44 on the image-only validation DB.
N - U_B = (N - U_K) + (U_K - U_R) + (U_R - U_B): tuple repeats, codon-head merging, projection merging. Descriptive, no test."""
import glob, json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(RA, "collision")
GROUPS = [("coco", "base"), ("coco", "T10W15"), ("nus", "base"), ("flickr25k", "base"), ("coco", "hq"), ("coco", "hq0"), ("nus", "hq"), ("nus", "hq0"),
          ("flickr25k", "hq"), ("flickr25k", "hq0")]


def main():
    L = ["# Collision decomposition — image-only validation DB (opt_train rows), seed means", "",
         "U_K = distinct 5-codeword tuples, U_R = distinct RAW 15-base DNA, U_B = distinct global-first DNA. Shares = each step's lost codes / (N - U_B).",
         "pair = sum n_c (n_c - 1) / (N (N - 1)); unrelated = collision rate among pairs sharing no dataset label (labels evaluation only). No test.", "",
         "| dataset | setting | N | U_K / N | U_R / N | U_B / N | share: tuple / codon head / projection | pair collision K / R / B | singleton B | largest bucket B | unrelated-pair collision B | codewords used / codons used per local slot |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for ds, st in GROUPS:
        fs = sorted(glob.glob(os.path.join(C, f"{ds}_{st}_s4[234].json")))
        if not fs:
            continue
        rs = [json.load(open(f)) for f in fs]; N = rs[0]["N"]
        g = lambda k, s: float(np.mean([r[s][k] for r in rs]))
        d = np.mean([[r["decomposition"]["N_minus_UK"], r["decomposition"]["UK_minus_UR"], r["decomposition"]["UR_minus_UB"]] for r in rs], 0)
        sh = d / max(1e-9, d.sum())
        sl = [(np.mean([r["slots"][str(m)]["codewords_used"] for r in rs]), np.mean([r["slots"][str(m)]["codons_used"] for r in rs])) for m in range(1, 5)]
        out[f"{ds}_{st}"] = {"n_seeds": len(rs), "N": N, "UK": g("U_over_N", "K"), "UR": g("U_over_N", "RAW"), "UB": g("U_over_N", "BIOG"), "share": sh.tolist(),
                             "pair": [g("pair_collision", s) for s in ("K", "RAW", "BIOG")], "singleton_B": g("singleton_fraction", "BIOG"),
                             "largest_B": g("largest_bucket", "BIOG"), "unrelated_B": g("unrelated_pair_collision", "BIOG"), "slots": sl}
        o = out[f"{ds}_{st}"]
        L.append(f"| {ds} | {st} ({len(rs)} seeds) | {N} | {o['UK']:.3f} | {o['UR']:.3f} | {o['UB']:.3f} | " + " / ".join(f"{x:.2f}" for x in sh)
                 + " | " + " / ".join(f"{x:.2e}" for x in o["pair"]) + f" | {o['singleton_B']:.3f} | {o['largest_B']:.0f} | {o['unrelated_B']:.2e} | "
                 + " ; ".join(f"{a:.0f}/{b:.0f}" for a, b in sl) + " |")
    json.dump(out, open(os.path.join(RA, "summary_collision.json"), "w"), indent=1)
    open(os.path.join(RA, "SUMMARY_COLLISION.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
