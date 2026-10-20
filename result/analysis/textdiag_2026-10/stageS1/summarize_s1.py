"""Stage S1 summary against the pre-registered rules (stageS1/PREREGISTRATION.md).

Inputs: the bundle's eval_runs.txt ("<ds> <arm> <seed> <run dir>"; arm = S1b_N<len> | S1d_N<len>), each run's log.csv
(last row: validation mAP@R, unique, dead), stageS1/a3v2/<name>.json (deployed codeword / codon R per axis, S,
axis-exclusive S), stageS1/d4d6/<name>.json, stageS1/d7c/<name>.json (MS-COCO). B1 reference runs for the sanity check:
Flickr stage1/a3v2_2000 td1_flickr_H2, NUS/COCO stage3/a3v2_nuscoco td3_{nus,coco}_H2.
Writes stageS1/summary_s1.json and stageS1/SUMMARY.md. Descriptive, n = 3 seeds, no test.
Usage: summarize_s1.py [--eval_runs FILE]
"""
import argparse, csv, glob, json, os
import numpy as np

S1 = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(S1)
BUNDLE = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1_dense_routing_keys_20261009"
MAIN_RES = "/home/yschoi/GroundedDNA/result"
SEEDS = (42, 43, 44)
AX = ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_color_texture"]
OBJ = {"coco": ["C_primary_object", "C_secondary_object"], "nus": ["C_primary_object"],
       "flickr25k": ["C_primary_object", "C_secondary_object"]}
T = {"coco": .18, "nus": .15, "flickr25k": .10}
ROLE = {"coco": "PRIMARY", "nus": "replication", "flickr25k": "reported only"}
LENGTHS = {"coco": (39, 44), "nus": (4, 9), "flickr25k": (4, 9)}
B1REF = {"flickr25k": (os.path.join(TD, "stage1", "a3v2_2000"), "flickr25k_setting1_td1_flickr_H2_s{}", "*td1_flickr_H2_s{}+*"),
         "nus": (os.path.join(TD, "stage3", "a3v2_nuscoco"), "nuswide_setting1_td3_nus_H2_s{}", "*td3_nus_H2_s{}+*"),
         "coco": (os.path.join(TD, "stage3", "a3v2_nuscoco"), "mscoco_setting1_td3_coco_H2_s{}", "*td3_coco_H2_s{}+*")}


def name_of(rd):
    b = os.path.basename(rd.rstrip("/")); return b.split("+", 1)[1].split("+bs")[0]


def last_row(rd):
    r = list(csv.DictReader(open(os.path.join(rd, "log.csv"))))[-1]
    f = lambda k: float(r[k]) if r.get(k) not in (None, "") else None
    return {"epoch": int(float(r["epoch"])), "mAP": f("eval_mAP_at_R"), "unique": f("eval_unique_code_ratio"), "dead": f("eval_dead_code_ratio_mean")}


def a3(path):
    if not os.path.exists(path):
        return None
    d = json.load(open(path)); out = {}
    for lvl in ("codon", "codeword"):
        x = d[lvl]["lexical"]
        out[lvl] = {"S": x["S"]["value"], "S_ci": x["S"]["ci95"],
                    "R": {ax: (v["R"] if v else None) for ax, v in x["per_axis"].items()},
                    "S_excl": d[lvl].get("lexical_axis_exclusive", {}).get("S", {}).get("value")}
    out["rows"] = d.get("rows")
    return out


def s_obj(a, ds, lvl="codon"):
    if a is None:
        return None
    v = [a[lvl]["R"].get(ax) for ax in OBJ[ds]]
    return None if any(x is None for x in v) else float(np.mean(v))


def d4d6(path):
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    return {"agreement": {ax[2:9]: v.get("p_same_codeword_train_vs_deploy") for ax, v in d["D4_pairwise"].items()},
            "train_routed_codeword_S": d["A3_codeword_lexical_train_routed"]["S"]["value"],
            "deployed_codeword_S": d["A3_codeword_lexical_deployed"]["S"]["value"]}


def d7c(path):
    if not os.path.exists(path):
        return None
    d = json.load(open(path)); (k, v), = d["runs"].items()
    return {m: {"slot1": v[m]["slot1_primary_object"], "slot1_minus_others": v[m]["slot1_minus_slots2_4"], "per_slot": v[m]["per_slot_mean"]}
            for m in ("deployed", "caption_routed")} | {"rows_used": v["rows_used"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--eval_runs", default=os.path.join(BUNDLE, "eval_runs.txt")); a = ap.parse_args()
    runs = {}
    for line in open(a.eval_runs):
        p = line.split()
        if len(p) != 4 or not p[1].startswith(("S1b_N", "S1d_N")):
            continue
        ds, arm, seed, rd = p[0], p[1], int(p[2]), p[3]
        n = name_of(rd)
        runs[(ds, arm, seed)] = {"dir": rd, "log": last_row(rd), "a3": a3(os.path.join(S1, "a3v2", n + ".json")),
                                 "d4d6": d4d6(os.path.join(S1, "d4d6", n + ".json")), "d7c": d7c(os.path.join(S1, "d7c", n + ".json"))}
    out = {"cells_found": len(runs), "datasets": {}}
    L = ["# Stage S1 summary (dense-grounded routing keys; rules in PREREGISTRATION.md)", "",
         f"Cells found: {len(runs)} of 36. Deployed codes; codon R/S unless stated. Descriptive, n = 3 seeds, no test.", ""]
    for ds in ("coco", "nus", "flickr25k"):
        dso = {}
        for n in LENGTHS[ds]:
            b = {s: runs.get((ds, f"S1b_N{n}", s)) for s in SEEDS}; d = {s: runs.get((ds, f"S1d_N{n}", s)) for s in SEEDS}
            row = {"per_seed": {}}
            for s in SEEDS:
                if not (b[s] and d[s]):
                    continue
                bo, do_ = s_obj(b[s]["a3"], ds), s_obj(d[s]["a3"], ds)
                row["per_seed"][s] = {
                    "S1b": {"mAP": b[s]["log"]["mAP"], "unique": b[s]["log"]["unique"], "dead": b[s]["log"]["dead"], "epoch": b[s]["log"]["epoch"],
                            "S_obj_codon": bo, "S_obj_codeword": s_obj(b[s]["a3"], ds, "codeword"),
                            "S_codon": b[s]["a3"] and b[s]["a3"]["codon"]["S"], "S_codeword": b[s]["a3"] and b[s]["a3"]["codeword"]["S"],
                            "S_excl_codon": b[s]["a3"] and b[s]["a3"]["codon"]["S_excl"], "R_codon": b[s]["a3"] and b[s]["a3"]["codon"]["R"],
                            "d4d6": b[s]["d4d6"], "d7c": b[s]["d7c"]},
                    "S1d": {"mAP": d[s]["log"]["mAP"], "unique": d[s]["log"]["unique"], "dead": d[s]["log"]["dead"], "epoch": d[s]["log"]["epoch"],
                            "S_obj_codon": do_, "S_obj_codeword": s_obj(d[s]["a3"], ds, "codeword"),
                            "S_codon": d[s]["a3"] and d[s]["a3"]["codon"]["S"], "S_codeword": d[s]["a3"] and d[s]["a3"]["codeword"]["S"],
                            "S_excl_codon": d[s]["a3"] and d[s]["a3"]["codon"]["S_excl"], "R_codon": d[s]["a3"] and d[s]["a3"]["codon"]["R"],
                            "d4d6": d[s]["d4d6"], "d7c": d[s]["d7c"]},
                    "delta_S_obj_codon": None if (bo is None or do_ is None) else do_ - bo}
            ps = row["per_seed"]; complete = len(ps) == 3 and all(v["delta_S_obj_codon"] is not None for v in ps.values())
            if complete:
                deltas = [ps[s]["delta_S_obj_codon"] for s in SEEDS]
                mb = np.mean([ps[s]["S1b"]["mAP"] for s in SEEDS]); md = np.mean([ps[s]["S1d"]["mAP"] for s in SEEDS])
                health = [ps[s]["S1d"]["dead"] <= max(.30, ps[s]["S1b"]["dead"] + .05) and ps[s]["S1d"]["unique"] >= ps[s]["S1b"]["unique"] - .08 for s in SEEDS]
                row["P_DELTA_obj"] = {"deltas": [round(x, 4) for x in deltas], "T": T[ds], "pass": all(x >= T[ds] for x in deltas)}
                row["P_RET"] = {"mAP_S1b": round(float(mb), 4), "mAP_S1d": round(float(md), 4), "diff": round(float(md - mb), 4),
                                "verdict": "pass" if md - mb >= -.008 else ("user zone" if md - mb >= -.03 else "stop")}
                row["P_HEALTH"] = {"per_seed": health, "pass": all(health)}
                if ds == "coco" and all(ps[s]["S1b"]["d7c"] and ps[s]["S1d"]["d7c"] for s in SEEDS):
                    up = [ps[s]["S1d"]["d7c"]["deployed"]["slot1"]["mean"] > ps[s]["S1b"]["d7c"]["deployed"]["slot1"]["mean"] for s in SEEDS]
                    row["D7c_grounding_up_deployed_3of3"] = all(up)
            dso[f"N{n}"] = row
        out["datasets"][ds] = dso
        # B1n vs historical B1 at the base length
        n0 = LENGTHS[ds][0]; adir, pat, gpat = B1REF[ds]; san = {}
        for s in SEEDS:
            ref = a3(os.path.join(adir, pat.format(s) + ".json")); rds = glob.glob(os.path.join(MAIN_RES, gpat.format(s)))
            b = runs.get((ds, f"S1b_N{n0}", s))
            if ref and rds and b and b["a3"]:
                lr = last_row(rds[0])
                san[s] = {"B1_mAP": lr["mAP"], "B1n_mAP": b["log"]["mAP"], "B1_unique": lr["unique"], "B1n_unique": b["log"]["unique"],
                          "B1_S_obj_codon": s_obj(ref, ds), "B1n_S_obj_codon": s_obj(b["a3"], ds), "B1_S_codon": ref["codon"]["S"], "B1n_S_codon": b["a3"]["codon"]["S"]}
        out["datasets"][ds]["B1n_vs_B1"] = san
    json.dump(out, open(os.path.join(S1, "summary_s1.json"), "w"), indent=1, default=str)
    fmt = lambda x, p=3: "—" if x is None else (f"{x:+.{p}f}" if isinstance(x, float) else str(x))
    for ds in ("coco", "nus", "flickr25k"):
        L.append(f"## {ds} (T {T[ds]}; object axes {', '.join(a[2:] for a in OBJ[ds])}; {ROLE[ds]})"); L.append("")
        L.append("| length | seed | mAP@R S1b / S1d | unique S1b / S1d | dead S1b / S1d | S_obj codon S1b / S1d (Δ) | S codon S1b / S1d | S_obj codeword S1b / S1d | D7c deployed slot-1 S1b / S1d |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for n in LENGTHS[ds]:
            row = out["datasets"][ds].get(f"N{n}", {})
            for s, v in row.get("per_seed", {}).items():
                b, d = v["S1b"], v["S1d"]
                d7 = (f"{b['d7c']['deployed']['slot1']['mean']:.2f} / {d['d7c']['deployed']['slot1']['mean']:.2f}" if (b["d7c"] and d["d7c"]) else "—")
                L.append(f"| N{n} | {s} | {b['mAP']:.4f} / {d['mAP']:.4f} | {b['unique']:.3f} / {d['unique']:.3f} | {b['dead']:.3f} / {d['dead']:.3f} | "
                         f"{fmt(b['S_obj_codon'])} / {fmt(d['S_obj_codon'])} ({fmt(v['delta_S_obj_codon'])}) | {fmt(b['S_codon'])} / {fmt(d['S_codon'])} | "
                         f"{fmt(b['S_obj_codeword'])} / {fmt(d['S_obj_codeword'])} | {d7} |")
        L.append("")
        for n in LENGTHS[ds]:
            row = out["datasets"][ds].get(f"N{n}", {})
            if "P_DELTA_obj" in row:
                L.append(f"- N{n}: P-DELTA_obj {row['P_DELTA_obj']} ; P-RET {row['P_RET']} ; P-HEALTH {row['P_HEALTH']}"
                         + (f" ; D7c grounding up 3/3 (deployed): {row.get('D7c_grounding_up_deployed_3of3')}" if ds == "coco" else ""))
        san = out["datasets"][ds].get("B1n_vs_B1", {})
        if san:
            L.append(f"- B1n (S1b, N{LENGTHS[ds][0]}) vs historical B1: " + "; ".join(
                f"s{s} mAP {v['B1_mAP']:.4f}→{v['B1n_mAP']:.4f}, unique {v['B1_unique']:.3f}→{v['B1n_unique']:.3f}, S_obj {fmt(v['B1_S_obj_codon'])}→{fmt(v['B1n_S_obj_codon'])}"
                for s, v in san.items()))
        L.append("")
    open(os.path.join(S1, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
