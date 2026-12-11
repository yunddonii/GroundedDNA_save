"""Stage R2 summary: collect r2_*.json (r2_instance_probe.py) from the main-tree bundle into SUMMARY_R2.md.
Usage: summarize_r2.py --bundle DIR --out SUMMARY_R2.md
"""
import argparse, glob, json, os, re
import numpy as np

ARMS = {"V6c1fK64apG0PS_N44": ("coco", "base"), "S2cK64G0OFF_N44": ("coco", "OFF"),
        "V6fK64apG0PS_N9": ("nus/flickr", "base"), "S2cK64G0OFF_N9": ("nus", "OFF"), "S2condK64G0OFF_N9": ("flickr", "OFF")}


def f(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bundle", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(os.path.join(a.bundle, "r2_*.json"))):
        r = json.load(open(p)); tag = re.sub(r"^r2_|\.json$", "", os.path.basename(p)); seed = tag.rsplit("_s", 1)[1]
        arm = "OFF" if "OFF" in tag else "base"
        rows.append((r["dataset"], arm, int(seed), tag, r))
    rows.sort()
    L = ["# Stage R2 — instance information in the shared vs slot-specific component (2026-10-28)", "",
         "Held-out training rows, both cached aug views; T = caption-anchor routing (the tokens cibhash saw), D = deployment. "
         "Top-1 = view-1 slot token finds its own image among the view-2 tokens (all n candidates / blocks of 64 = the loss's batch). "
         "c = mean of the 4 local tokens, r_m = z_m − c. Image-bootstrap 95 % CIs in the JSON. Descriptive, no test.", ""]
    for mode in ("T", "D"):
        L += [f"## Mode {mode}", "",
              "| dataset | arm | seed | routing | slot cos (local) | energy share c | top-1 all: full / common / residual (mean over slots 1–4) "
              "| top-1 b64: full / common / residual | residual_b per slot | B1 violation per slot | same-img other-slot cos | positive cos | "
              "other-img same-slot cos | NT-Xent b64 static / dynamic / residual / common | pre-declared reading |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for ds, arm, seed, tag, r in rows:
            d = r["modes"].get(mode)
            if d is None:
                continue
            ps = [d["per_slot"][str(m)] for m in range(1, 5)]
            g = lambda k: np.mean([p[k]["mean"] for p in ps])
            L.append("| " + " | ".join([
                ds, arm, str(seed), d["routing_mode"], f(d["slot_cos_local"]["mean"]), f(d["energy_share_common"]["mean"]),
                f"{f(g('full_all'))} / {f(d['common_all']['mean'])} / {f(g('residual_all'))}",
                f"{f(g('full_b'))} / {f(d['common_b']['mean'])} / {f(g('residual_b'))}",
                " ".join(f(p["residual_b"]["mean"]) for p in ps), " ".join(f(p["b1_violation_rate"]["mean"]) for p in ps),
                f(g("cos_same_image_other_slot")), f(g("cos_positive")), f(g("cos_other_image_same_slot")),
                f"{f(g('ntxent_static_b'))} / {f(g('ntxent_dynamic_b'))} / {f(g('ntxent_residual_static_b'))} / {f(d['ntxent_common_static_b']['mean'])}",
                d["reading"]["verdict"]]) + " |")
        L.append("")
    # cross-slot top-1 and dynamic-tau spread (T mode, base runs)
    L += ["## Cross-slot top-1 (b64, mode T, base): view-1 slot m against view-2 slot m′", "",
          "| dataset | seed | m=1 vs 2/3/4 | m=2 vs 1/3/4 | m=3 vs 1/2/4 | m=4 vs 1/2/3 | dyn-τ multiplier p1/p50/p99 per slot 1–4 |", "|---|---|---|---|---|---|---|"]
    for ds, arm, seed, tag, r in rows:
        d = r["modes"].get("T")
        if d is None or arm != "base":
            continue
        cells = []
        for m in range(1, 5):
            cs = d["per_slot"][str(m)]["cross_slot_top1_b"]; cells.append("/".join(f(cs[k], 2) for k in sorted(cs)))
        dyn = "; ".join("/".join(f(x, 3) for x in d["per_slot"][str(m)].get("dyn_tau_mult_p1_p50_p99", [None] * 3)) for m in range(1, 5))
        L.append(f"| {ds} | {seed} | " + " | ".join(cells) + f" | {dyn} |")
    L.append("")
    open(a.out, "w").write("\n".join(L)); print("\n".join(L))


if __name__ == "__main__":
    main()
