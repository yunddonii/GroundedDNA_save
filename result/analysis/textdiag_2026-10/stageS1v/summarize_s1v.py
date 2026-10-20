"""Stage S1v summary against stageS1v/PREREGISTRATION.md: S1v (dense keys + dense values) vs the base S1b, with S1d
(dense keys only) as the reference. Scores: S1v from stageS1v/{a3v2,d4d6,d7c}, S1b/S1d from stageS1/{...}; slot structure
from stageS1v/slot_structure_s1v.json and stageS1/slot_structure_all.json. Writes stageS1v/summary_s1v.json and
stageS1v/SUMMARY.md. Descriptive, n = 3 seeds, no test.
"""
import csv, json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); S1 = os.path.join(TD, "stageS1")
B1 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1_dense_routing_keys_20261009/eval_runs.txt"
BV = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1v_dense_values_20261009/eval_runs.txt"
SEEDS = (42, 43, 44)
OBJ = {"coco": ["C_primary_object", "C_secondary_object"], "nus": ["C_primary_object"], "flickr25k": ["C_primary_object", "C_secondary_object"]}
T = {"coco": .18, "nus": .15, "flickr25k": .10}
ROLE = {"coco": "PRIMARY", "nus": "replication", "flickr25k": "reported only"}
LENGTHS = {"coco": (39, 44), "nus": (4, 9), "flickr25k": (4, 9)}


def name_of(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def score_dir(arm):
    return HERE if arm == "S1v" else S1


def load(rd, arm):
    n = name_of(rd); d = score_dir(arm)
    r = list(csv.DictReader(open(os.path.join(rd, "log.csv"))))[-1]
    out = {"mAP": float(r["eval_mAP_at_R"]), "unique": float(r["eval_unique_code_ratio"]), "dead": float(r["eval_dead_code_ratio_mean"])}
    p = os.path.join(d, "a3v2", n + ".json")
    if os.path.exists(p):
        j = json.load(open(p))
        for lvl in ("codon", "codeword"):
            R = {ax: (v["R"] if v else None) for ax, v in j[lvl]["lexical"]["per_axis"].items()}
            out[lvl] = {"R": R, "S": j[lvl]["lexical"]["S"]["value"]}
    p = os.path.join(d, "d4d6", n + ".json")
    if os.path.exists(p):
        k = json.load(open(p))
        out["agree"] = float(np.mean([v["p_same_codeword_train_vs_deploy"] for v in k["D4_pairwise"].values()]))
        out["cap_S"] = k["A3_codeword_lexical_train_routed"]["S"]["value"]
    p = os.path.join(d, "d7c", n + ".json")
    if os.path.exists(p):
        (kk, v), = json.load(open(p))["runs"].items()
        out["slot1_dep"] = v["deployed"]["slot1_primary_object"]["mean"]
    return out


def s_obj(o, ds):
    if "codon" not in o:
        return None
    v = [o["codon"]["R"].get(ax) for ax in OBJ[ds]]
    return None if None in v else float(np.mean(v))


def main():
    runs = {}
    for f in (B1, BV):
        for line in open(f):
            p = line.split()
            if len(p) == 4 and re.match(r"^S1[bdv]_N\d+$", p[1]):
                runs[(p[0], p[1], int(p[2]))] = p[3]
    ss = {}
    for f in (os.path.join(S1, "slot_structure_all.json"), os.path.join(HERE, "slot_structure_s1v.json")):
        if os.path.exists(f):
            ss.update(json.load(open(f)))
    out = {}; L = ["# Stage S1v summary: dense keys + dense values (S1v) vs base S1b, reference S1d (dense keys only)", "",
                   "Deployed codes; codon level unless stated. Descriptive, n = 3 seeds, no test.", ""]
    for ds in ("coco", "nus", "flickr25k"):
        L.append(f"## {ds} (T {T[ds]}; {ROLE[ds]})"); L.append("")
        L.append("| length | seed | mAP@R S1b / S1d / S1v | unique S1b / S1d / S1v | S_obj codon S1b / S1v (Δ) | slot-token cos S1b / S1d / S1v | slot NMI S1b / S1d / S1v | D7c slot-1 S1b / S1d / S1v |")
        L.append("|---|---|---|---|---|---|---|---|")
        res = {}
        for n in LENGTHS[ds]:
            rows = {}
            for s in SEEDS:
                k = {arm: runs.get((ds, f"{arm}_N{n}", s)) for arm in ("S1b", "S1d", "S1v")}
                if None in k.values():
                    continue
                o = {arm: load(k[arm], arm) for arm in k}
                st = {arm: ss.get(name_of(k[arm]), {}).get("deployed") for arm in k}
                rows[s] = {"o": o, "st": st}
                f = lambda x, p=3: "—" if x is None else f"{x:.{p}f}"
                sb, sv = s_obj(o["S1b"], ds), s_obj(o["S1v"], ds)
                L.append(f"| N{n} | {s} | {o['S1b']['mAP']:.4f} / {o['S1d']['mAP']:.4f} / {o['S1v']['mAP']:.4f} | "
                         f"{o['S1b']['unique']:.3f} / {o['S1d']['unique']:.3f} / {o['S1v']['unique']:.3f} | "
                         f"{f(sb)} / {f(sv)} ({'—' if sb is None or sv is None else f'{sv - sb:+.3f}'}) | "
                         + " / ".join(f(st[a]['slot_token_cos_mean']) if st[a] else "—" for a in ("S1b", "S1d", "S1v")) + " | "
                         + " / ".join(f(st[a]['nmi_mean']) if st[a] else "—" for a in ("S1b", "S1d", "S1v")) + " | "
                         + " / ".join(f(o[a].get('slot1_dep'), 2) for a in ("S1b", "S1d", "S1v")) + " |")
            r = {}
            if len(rows) == 3:
                d = [s_obj(rows[s]["o"]["S1v"], ds) - s_obj(rows[s]["o"]["S1b"], ds) for s in SEEDS
                     if s_obj(rows[s]["o"]["S1v"], ds) is not None and s_obj(rows[s]["o"]["S1b"], ds) is not None]
                mb = np.mean([rows[s]["o"]["S1b"]["mAP"] for s in SEEDS]); mv = np.mean([rows[s]["o"]["S1v"]["mAP"] for s in SEEDS])
                hl = [rows[s]["o"]["S1v"]["dead"] <= max(.30, rows[s]["o"]["S1b"]["dead"] + .05) and
                      rows[s]["o"]["S1v"]["unique"] >= rows[s]["o"]["S1b"]["unique"] - .08 for s in SEEDS]
                mech = [rows[s]["st"]["S1v"] and rows[s]["st"]["S1d"] and
                        rows[s]["st"]["S1v"]["slot_token_cos_mean"] < rows[s]["st"]["S1d"]["slot_token_cos_mean"] for s in SEEDS]
                r = {"P_DELTA_obj": {"deltas": [round(x, 4) for x in d], "T": T[ds], "pass": len(d) == 3 and all(x >= T[ds] for x in d)},
                     "P_RET": {"mAP_S1b": round(float(mb), 4), "mAP_S1v": round(float(mv), 4), "diff": round(float(mv - mb), 4),
                               "verdict": "pass" if mv - mb >= -.008 else ("user zone" if mv - mb >= -.03 else "stop")},
                     "P_HEALTH": {"per_seed": hl, "pass": all(hl)},
                     "mechanism_slot_tokens_below_S1d_3of3": all(bool(x) for x in mech)}
                L.append(""); L.append(f"- N{n}: {r}"); L.append("")
            res[f"N{n}"] = r
        out[ds] = res
    json.dump(out, open(os.path.join(HERE, "summary_s1v.json"), "w"), indent=1)
    open(os.path.join(HERE, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
