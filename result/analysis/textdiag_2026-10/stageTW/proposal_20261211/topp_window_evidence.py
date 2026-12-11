"""Per-dataset top-p window evidence: BU0 window vs BU0TW window, from STORED stage-TW results only (no code extraction, no
scoring, no model forward). Post hoc and descriptive: only two windows were trained per dataset.

Inputs (read only, sha256 recorded):
  SR   stageTW/sr/TW_SR_RESULTS_20261210.json          COCO / NUS SR layer 3, BIOG legacy mAP@R, D-a collision / U/N
  Q2   stageTW/analysis_20261210/out_q2/q2_flickr_rescore.json   Flickr SR under the closed-label-group adapter v1
  TAB  stageTW/out/table/TABLE_TW.json                 layer 1 retrieval guard D1-D4 (trainer RAW-code validation)
  PRB  stageTW/out/probe_table/PROBE_TW.json           layer 2 confidence allocation (route D = deployment, validation)
Usage: topp_window_evidence.py OUT_JSON OUT_MD
"""
import hashlib
import json
import os
import sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
SRC = {
    "SR": os.path.join(TD, "stageTW/sr/TW_SR_RESULTS_20261210.json"),
    "Q2": os.path.join(TD, "stageTW/analysis_20261210/out_q2/q2_flickr_rescore.json"),
    "TAB": os.path.join(TD, "stageTW/out/table/TABLE_TW.json"),
    "PRB": os.path.join(TD, "stageTW/out/probe_table/PROBE_TW.json"),
}
SEEDS = (42, 43, 44)
EP = {"coco": {"P": 44, "L": 59}, "nus": {"P": 9, "L": 59}, "flickr": {"P": 9, "L": 59}}
OWN = {"coco": {"O": 1, "A": 3, "L": 4}, "nus": {"object": 1, "scene": 4}, "flickr": {"object": 1, "condition": 2, "scene": 4}}
LOCAL = (1, 2, 3, 4)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sym(b):
    return "▲" if b["lo"] > 0 else ("▼" if b["hi"] < 0 else "○")


J = {k: json.load(open(p)) for k, p in SRC.items()}
assert J["Q2"]["positive_control_pass"] is True and J["Q2"]["provisional"] is False
assert J["Q2"]["own_slot"] == OWN["flickr"], J["Q2"]["own_slot"]
assert J["TAB"]["window_bu0"] == {"coco": ["0.6", "0.95"], "nus": ["0.4", "0.8"], "flickr": ["0.6", "0.95"]}
assert J["TAB"]["window_arm"] == {"coco": ["0.4", "0.8"], "nus": ["0.3", "0.7"], "flickr": ["0.4", "0.8"]}

out = {"sources": {k: {"path": p, "sha256": sha(p)} for k, p in SRC.items()}, "this_sha256": sha(os.path.abspath(__file__)),
       "windows": {"BU0": J["TAB"]["window_bu0"], "BU0TW": J["TAB"]["window_arm"]}, "datasets": {}}


def sr_rows(ds, ep, axis):
    r = {x["arm"]: x for x in J["SR"]["abs_rows"] if x["ds"] == ds and x["ep"] == ep and x["axis"] == axis}
    assert set(r) == {"BU0", "BU0TW"}, (ds, ep, axis, set(r))
    return r


for ds in ("coco", "nus", "flickr"):
    D = {}
    for end, ep in EP[ds].items():
        E = {}
        # layer 1: retrieval guard (trainer RAW-code validation) + BIOG legacy mAP@R (SR verify records)
        cell = [c for c in J["TAB"]["results"][end]["cells"] if c["dataset"] == ds and c["epoch"] == ep]
        assert len(cell) == 1, (ds, end)
        c = cell[0]
        E["retrieval_guard"] = {"status": c["status"], "rules": c["rules"],
                                "d_mAP_raw_per_seed": [c["per_seed"][str(s)]["delta_vs_bu0"]["eval_mAP_at_R"] for s in SEEDS],
                                "d_unique_per_seed": [c["per_seed"][str(s)]["delta_vs_bu0"]["eval_unique_code_ratio"] for s in SEEDS],
                                "d_dead_per_seed": [c["per_seed"][str(s)]["delta_vs_bu0"]["eval_dead_code_ratio_mean"] for s in SEEDS]}
        lg = J["SR"]["legacy"]
        kb, kt = f"BU0|{ds}_e{ep:03d}", f"BU0TW|{ds}_e{ep:03d}"
        E["biog_legacy_mAP"] = {"BU0": lg[kb], "BU0TW": lg[kt], "delta": [t - b for b, t in zip(lg[kb], lg[kt])]}
        # layer 2: allocation on the deployment route (validation)
        al = {}
        for arm in ("BU0", "BU0TW"):
            rd = [J["PRB"]["readings"].get(f"{arm}|{ds}|{s}|{end}|D") for s in SEEDS]
            al[arm] = None if any(x is None for x in rd) else {
                "mean_k": [x["mean_k"] for x in rd], "one_slot": [x["one_slot_share"] for x in rd],
                "rho_q1_k": [x["spearman_q1_k"] for x in rd], "share_k4": [x["share_k"][3] for x in rd]}
        E["allocation_route_D"] = al
        # D-a: label-disjoint pair collision (dataset label columns, opt_train DB) and U/N
        da = J["SR"]["da"]
        E["da"] = {arm: {"U_over_N": [da[f"{ds}_e{ep:03d}_{arm}_s{s}"]["BIOG_U_over_N"] for s in SEEDS],
                         "unrelated_collision": [da[f"{ds}_e{ep:03d}_{arm}_s{s}"]["BIOG_unrelated_pair_collision"] for s in SEEDS]}
                   for arm in ("BU0", "BU0TW")}
        # layer 3: own-slot interpretability per axis
        ax_out = {}
        if ds in ("coco", "nus"):
            fd = J["SR"]["family_deltas"][f"F3_{ds}_e{ep:03d}"]
            for axis, own in OWN[ds].items():
                r = sr_rows(ds, ep, axis)
                assert r["BU0"]["own_slot"] == own and r["BU0TW"]["own_slot"] == own
                ax_out[axis] = {
                    "own_slot": own, "chance": r["BU0"]["B_ap_chance"][0], "n_query": r["BU0"]["B_ap_n"][0],
                    **{f"{q}_{arm}": r[arm][key] for arm in ("BU0", "BU0TW")
                       for q, key in (("own_ap", "B_ap"), ("own_minus_other", "own_minus_other"), ("precision", "exact_precision"),
                                      ("E1", "exact_E1"), ("U1", "exact_U1"), ("lift", "lift"), ("A_ap", "A_ap"))},
                    "own_ap_marks": fd[f"B:slot{own}/{axis}"]["mark"], "A_ap_marks": fd[f"A:{axis}"]["mark"]}
        else:
            for axis, own in OWN[ds].items():
                a = {"own_slot": own}
                for arm in ("BU0", "BU0TW"):
                    for q in ("own_ap", "own_minus_other", "precision", "E1", "U1", "lift", "A_ap"):
                        a[f"{q}_{arm}"] = []
                a["own_ap_marks"], a["A_ap_marks"] = [], []
                for s in SEEDS:
                    R = J["Q2"]["results"][f"e{ep:03d}_s{s}"]
                    for arm in ("BU0", "BU0TW"):
                        m = R["models"][f"{arm}_s{s}"]
                        k = f"slot{own}/{axis}"
                        a[f"own_ap_{arm}"].append(m["B"][k]["ap"])
                        a[f"own_minus_other_{arm}"].append(m["B"][k]["ap"] - mean([m["B"][f"slot{j}/{axis}"]["ap"] for j in LOCAL if j != own]))
                        pc = R["own_pairs_recount"][f"{arm}_s{s}"][axis]
                        a[f"precision_{arm}"].append(pc["precision"]); a[f"E1_{arm}"].append(pc["E1"]); a[f"U1_{arm}"].append(pc["U1"])
                        a[f"lift_{arm}"].append(m["pairs"][k]["lift"])
                        a[f"A_ap_{arm}"].append(m["A"][axis]["ap"])
                        a["chance"], a["n_query"] = m["B"][k]["ap_chance"], m["B"][k]["ap_n"]
                    bt = R[f"bootstrap_vs_BU0_s{s}"][f"BU0TW_s{s}"]
                    a["own_ap_marks"].append(sym(bt[f"B/slot{own}/{axis}/ap"])); a["A_ap_marks"].append(sym(bt[f"A/{axis}/ap"]))
                ax_out[axis] = a
        E["axes"] = ax_out
        D[end] = E
    out["datasets"][ds] = D

# ---------------- markdown ----------------
L = []
w = L.append
f4 = lambda x: "NA" if x is None else f"{x:.4f}"
s4 = lambda x: "NA" if x is None else f"{x:+.4f}"
sg = lambda xs: "".join("+" if x > 0 else ("−" if x < 0 else "0") for x in xs)
w("# Top-p window evidence per dataset: BU0 window vs TW window (stored stage-TW results, 2026-12-11)")
w("")
w("Post hoc, descriptive. Two trained windows per dataset only; no what-if, no new run. Windows (tau_min, tau_max): "
  f"BU0 {out['windows']['BU0']}, TW {out['windows']['BU0TW']}. P = COCO e044 / NUS e009 / Flickr e009, L = e059 of the same runs; "
  "seeds 42/43/44, never pooled into a test. Flickr layer 3 uses the closed-label-group adapter v1 (object 13 labels → slot1, condition "
  "{sky, clouds, sunset, night} → slot2, scene {indoor, sea, lake, river, water} → slot4; portrait, plant_life excluded; not provisional). "
  "Marks ▲/▼/○: paired bootstrap (1,000, seed 0, uncorrected) above / below / containing 0, per seed. Signs +/−: per-seed point "
  "difference TW − BU0.")
w("")
w("Sources: " + "; ".join(f"{k} {os.path.relpath(v['path'], TD)} sha256 {v['sha256'][:12]}" for k, v in out["sources"].items()))
w("")
for ds, D in out["datasets"].items():
    w(f"## {ds}: BU0 {tuple(out['windows']['BU0'][ds])} vs TW {tuple(out['windows']['BU0TW'][ds])}")
    w("")
    for end, E in D.items():
        g = E["retrieval_guard"]
        al = E["allocation_route_D"]
        w(f"### {end} (e{EP[ds][end]:03d})")
        w("")
        w(f"- Retrieval guard D1–D4 (RAW validation mAP@R, unique, dead): **{g['status']}**; ΔmAP {' / '.join(s4(x) for x in g['d_mAP_raw_per_seed'])}, "
          f"Δunique mean {s4(mean(g['d_unique_per_seed']))}, Δdead mean {s4(mean(g['d_dead_per_seed']))}.")
        lg = E["biog_legacy_mAP"]
        w(f"- BIOG 15-nt legacy mAP@R: BU0 {f4(mean(lg['BU0']))} → TW {f4(mean(lg['BU0TW']))}; Δ {' / '.join(s4(x) for x in lg['delta'])} ({sg(lg['delta'])}).")
        if al["BU0"] and al["BU0TW"]:
            w(f"- Allocation (deployment route D, validation): mean slots per patch {f4(mean(al['BU0']['mean_k']))} → {f4(mean(al['BU0TW']['mean_k']))}; "
              f"one-slot share {f4(mean(al['BU0']['one_slot']))} → {f4(mean(al['BU0TW']['one_slot']))}; share of 4-slot patches "
              f"{f4(mean(al['BU0']['share_k4']))} → {f4(mean(al['BU0TW']['share_k4']))}; rho(q1, k) {f4(mean(al['BU0']['rho_q1_k']))} → "
              f"{f4(mean(al['BU0TW']['rho_q1_k']))} (negative = fewer slots where the top plan mass is high).")
        else:
            w("- Allocation (route D): not recorded at this endpoint in PROBE_TW.")
        da = E["da"]
        dc = [t - b for b, t in zip(da["BU0"]["unrelated_collision"], da["BU0TW"]["unrelated_collision"])]
        du = [t - b for b, t in zip(da["BU0"]["U_over_N"], da["BU0TW"]["U_over_N"])]
        w(f"- Label-disjoint pair collision ×1e-4: {mean(da['BU0']['unrelated_collision']) * 1e4:.3f} → {mean(da['BU0TW']['unrelated_collision']) * 1e4:.3f} "
          f"({sg(dc)}); U/N {f4(mean(da['BU0']['U_over_N']))} → {f4(mean(da['BU0TW']['U_over_N']))} ({sg(du)}).")
        w("")
        w("| axis (own slot) | n | chance | own AP BU0 → TW (mean) | marks | own−other BU0 → TW | exact precision BU0 → TW (signs) | E1 (signs) | U1 (signs) | A-layer AP marks |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for axis, a in E["axes"].items():
            dp = [t - b for b, t in zip(a["precision_BU0"], a["precision_BU0TW"])]
            de = [t - b for b, t in zip(a["E1_BU0"], a["E1_BU0TW"])]
            du1 = [t - b for b, t in zip(a["U1_BU0"], a["U1_BU0TW"])]
            w(f"| {axis} (slot{a['own_slot']}) | {a['n_query']} | {f4(a['chance'])} | {f4(mean(a['own_ap_BU0']))} → {f4(mean(a['own_ap_BU0TW']))} | "
              f"{''.join(a['own_ap_marks'])} | {s4(mean(a['own_minus_other_BU0']))} → {s4(mean(a['own_minus_other_BU0TW']))} | "
              f"{f4(mean(a['precision_BU0']))} → {f4(mean(a['precision_BU0TW']))} ({sg(dp)}) | {f4(mean(a['E1_BU0']))} → {f4(mean(a['E1_BU0TW']))} ({sg(de)}) | "
              f"{f4(mean(a['U1_BU0']))} → {f4(mean(a['U1_BU0TW']))} ({sg(du1)}) | {''.join(a['A_ap_marks'])} |")
        w("")
        oo = {axis: (sum(1 for x in a["own_minus_other_BU0"] if x is not None and x > 0), sum(1 for x in a["own_minus_other_BU0TW"] if x is not None and x > 0))
              for axis, a in E["axes"].items()}
        w("own−other > 0 seeds (BU0 / TW): " + ", ".join(f"{k} {b}/3 / {t}/3" for k, (b, t) in oo.items()))
        w("")

with open(sys.argv[1], "w") as f:
    json.dump(out, f, indent=1, allow_nan=False)
with open(sys.argv[2], "w") as f:
    f.write("\n".join(L) + "\n")
print("ok", sys.argv[1], sys.argv[2])
