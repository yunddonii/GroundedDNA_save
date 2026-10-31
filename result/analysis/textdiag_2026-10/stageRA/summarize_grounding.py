"""Router grounding summary (2026-10-23): seed means (SD) of router_grounding.py outputs out/gr_*.json -> SUMMARY_GROUNDING.md. Descriptive, no test."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(HERE, "out"); SEEDS = (42, 43, 44)


def jl(n):
    p = os.path.join(O, n + ".json"); return json.load(open(p)) if os.path.exists(p) else None


def ms(v, d=2):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return "—" if not v else f"{np.mean(v):.{d}f}" + (f" ({np.std(v, ddof=1):.{d}f})" if len(v) > 1 else "")


def main():
    L = ["# Router grounding — does the OT plan take the patches the slot's caption describes? (2026-10-23)", "",
         "1,000 held-out rows per run (COCO: rows with GT maps), final checkpoints of the adopted v6 recipe (COCO V6c1fK64apG0PS N44, NUS/Flickr "
         "V6fK64apG0PS N9) and the COCO text-OFF N44; seeds 42–44, mean (SD over seeds). T own captions (training routing); TS another image's captions "
         "(COCO: disjoint primary categories); TX own captions with the slot-1 and slot-2 captions exchanged; D deployment (student / OFF codebook "
         "mean). entry = probability that target mass goes to the slot (chance = the slot's mass share ≈ .25); input share = share of the slot's "
         "pooled input that comes from the target (chance = target area); kept = target patches that reach the slot at all after the mask; top = "
         "target patches whose largest share goes to the slot; hit = the slot's heaviest patch lies on the target. Descriptive, no test.", ""]
    on = {s: jl(f"gr_coco_on_s{s}") for s in SEEDS}; off = {s: jl(f"gr_coco_off_s{s}") for s in SEEDS}
    cols = [("T", on, "T"), ("TS", on, "TS"), ("TX", on, "TX"), ("D student", on, "D"), ("OFF", off, "D")]
    for t, m, lab in (("primary", 0, "primary object (named in the slot-1 caption) → slot 1"), ("other", 1, "other object (slot-2 caption) → slot 2"),
                      ("background", 3, "background, 1 − all instances (slot-4 scene caption) → slot 4")):
        L += [f"## COCO: {lab}", "", "| reading | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        def row(name, f):
            L.append(f"| {name} | " + " | ".join(ms([f(R[s]["modes"][md][t]) for s in SEEDS if R[s] and md in R[s]["modes"] and t in R[s]["modes"][md]]) for _, R, md in cols) + " |")
        row(f"entry into slot {m + 1}", lambda d: d["entry"][m]["mean"]); row(f"  chance (slot {m + 1} mass share)", lambda d: d["slot_share"][m]["mean"])
        row(f"input share of slot {m + 1} from the target", lambda d: d["prec"][m]["mean"]); row("  chance (target area)", lambda d: d["area"]["mean"])
        row(f"target patches kept in slot {m + 1}", lambda d: d["kept"][m]["mean"]); row(f"target patches whose top slot is {m + 1}", lambda d: d["top"][m]["mean"])
        row(f"slot {m + 1} heaviest patch on target", lambda d: d["hit"][m]["mean"]); row("  chance", lambda d: d["hit_chance"]["mean"])
        row(f"images with input share > area, slot {m + 1}", lambda d: d["frac_images_prec_above_area"][m])
        L.append(f"| entry of this target into slots 1 / 2 / 3 / 4 | " + " | ".join(
            " / ".join(ms([R[s]["modes"][md][t]["entry"][k]["mean"] for s in SEEDS if R[s] and md in R[s]["modes"]]) for k in range(4)) for _, R, md in cols) + " |")
        L.append(f"| n images | " + " | ".join(str(R[42]["modes"][md][t]["n"]) if R[42] and md in R[42]["modes"] else "—" for _, R, md in cols) + " |")
        L.append("")
    L += ["## Caption dependence (all datasets): histogram intersection of each slot's weight map with its map under T (1 = unchanged)", "",
          "| dataset | TS slots 1–4 | TX slots 1–4 | TX slot 1 vs T slot 2 / vs T slot 1 | TX slot 2 vs T slot 1 / vs T slot 2 | D slots 1–4 |", "|---|---|---|---|---|---|"]
    for ds, lab in (("coco", "COCO N44"), ("nus", "NUS N9"), ("flickr", "Flickr N9")):
        R = {s: jl(f"gr_{ds}_on_s{s}") for s in SEEDS}
        f = lambda md, k: ms([R[s]["modes"][md]["HI_vs_T_per_slot"][k]["mean"] for s in SEEDS if R[s]])
        g = lambda key: ms([R[s]["modes"]["TX"][key]["mean"] for s in SEEDS if R[s]])
        L.append(f"| {lab} | " + " / ".join(f("TS", k) for k in range(4)) + " | " + " / ".join(f("TX", k) for k in range(4))
                 + f" | {g('slot1_now_vs_T_slot2')} / {g('slot1_now_vs_T_slot1')} | {g('slot2_now_vs_T_slot1')} / {g('slot2_now_vs_T_slot2')} | "
                 + " / ".join(f("D", k) for k in range(4)) + " |")
    L.append("")
    open(os.path.join(HERE, "SUMMARY_GROUNDING.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
