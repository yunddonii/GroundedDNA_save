"""(2026-12-02) Aggregate the T1 / T2 entries (stageAT/out/<base>_<ds>_s<seed>.{json,npz}) under the readings fixed in
PREREGISTRATION_T1T2.md (+ Amendment 1). Also the replay check: CURRENT COCO/NUS A1 anchors vs the stored stageAN anchors of the same
checkpoint (must match) and of another seed (must not match). Usage: at_analyze.py OUT.json OUT.md"""
import json, os, sys
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(D, "out"); AN = os.path.join(D, "..", "stageAN", "out")
V = ["A0", "A1", "A2", "A4", "A8", "T2post", "T2pre", "T2stu"]
BASES = ["cur", "cpd"]; DSS = ["coco", "nus", "flickr"]; SEEDS = [42, 43, 44]


def load(base, ds, s):
    p = os.path.join(O, f"{base}_{ds}_s{s}")
    r = json.load(open(p + ".json")); z = np.load(p + ".npz")
    keep = z["has_text"].astype(bool) & (z["Tpost_colmass"] > 1e-8).all(1) & (z["Tpre_colmass"] > 1e-8).all(1)
    m = {"gates_ok": r["gates_ok"], "n_val": r["n_val"], "n_kept": int(keep.sum()), "pc_T": float(z["pc_T"][keep].mean()),
         "T_eff": [round(float(x), 1) for x in z["T_eff"][keep].mean(0)], "T_ov": float(z["T_ov"][keep].mean()),
         "Tpre_eff": [round(float(x), 1) for x in z["Tpre_eff"][keep].mean(0)], "Tpre_ov": float(z["Tpre_ov"][keep].mean())}
    for v in V:
        m[v] = {k: float(z[f"{v}__{k}"][keep].mean()) for k in ("pc", "pc_u", "pc_Wvu", "ct", "agree", "ov", "plan_eff_slots")}
        m[v]["eff"] = [round(float(x), 1) for x in z[f"{v}__eff"][keep].mean(0)]
        m[v]["ct_slot"] = [round(float(x), 3) for x in z[f"{v}__ct_slot"][keep].mean(0)]
    return m, z


def replay():
    out = {}
    for ds in ("coco", "nus"):
        for s in SEEDS:
            z = np.load(os.path.join(O, f"cur_{ds}_s{s}.npz")); A = z["S_A1"].astype(np.float32); n = len(A)
            an = np.load(os.path.join(AN, f"{ds}_s{s}.npz")); assert (an["rows"][:n] == z["val_idx"]).all() and (an["split"][:n] == 0).all()
            same = float(np.abs(an["S"][:n].astype(np.float32) - A).max())
            other = SEEDS[(SEEDS.index(s) + 1) % 3]; an2 = np.load(os.path.join(AN, f"{ds}_s{other}.npz"))
            diff = float(np.abs(an2["S"][:n].astype(np.float32) - A).max())
            out[f"{ds}_s{s}"] = {"maxabs_same_ckpt": same, "maxabs_other_seed": diff, "pass": same < 1e-2 and diff > 1e-2}
    return out


def main():
    res = {"entries": {}, "readings": {}}
    for b in BASES:
        for ds in DSS:
            rows = []
            for s in SEEDS:
                m, _ = load(b, ds, s); res["entries"][f"{b}_{ds}_s{s}"] = m; rows.append(m)
            g = [m["A1"]["pc"] - m["pc_T"] for m in rows]
            f = [(m["A1"]["pc"] - m["T2post"]["pc"]) / gg for m, gg in zip(rows, g)]
            t2 = "where (H1-a side)" if all(x >= .50 for x in f) else ("what is read (H1-b side)" if all(x <= .20 for x in f) else "mixed")
            t1 = {}
            for al in ("A2", "A4", "A8"):
                ok = [(m[al]["pc"] - m["A1"]["pc"] <= -.10) and (m[al]["ct"] - m["A1"]["ct"] > 0) and (m[al]["agree"] - m["A1"]["agree"] >= -.01)
                      for m in rows]
                t1[al] = {"seeds_meeting_all_three": int(sum(ok)),
                          "d_pc": [round(m[al]["pc"] - m["A1"]["pc"], 4) for m in rows],
                          "d_ct": [round(m[al]["ct"] - m["A1"]["ct"], 4) for m in rows],
                          "d_agree": [round(m[al]["agree"] - m["A1"]["agree"], 4) for m in rows]}
            t1_read = ("sharpening alone moves toward the teacher at " + ",".join(a for a in t1 if t1[a]["seeds_meeting_all_three"] == 3)
                       if any(t1[a]["seeds_meeting_all_three"] == 3 for a in t1) else "not met at any alpha")
            res["readings"][f"{b}_{ds}"] = {"judged": ds != "flickr", "gap": [round(x, 4) for x in g], "closure_T2post": [round(x, 3) for x in f],
                                            "T2_reading": t2, "T1": t1, "T1_reading": t1_read,
                                            "closure_T2pre": [round((m["A1"]["pc"] - m["T2pre"]["pc"]) / gg, 3) for m, gg in zip(rows, g)]}
    res["replay"] = replay()
    res["all_gates_ok"] = all(m["gates_ok"] for m in res["entries"].values())
    json.dump(res, open(sys.argv[1], "x"), indent=1)
    L = ["# T1 / T2 results (validation rows; per seed 42 / 43 / 44)", "",
         f"All gates ok: {res['all_gates_ok']}. Replay (CURRENT A1 vs stored stageAN anchors): "
         + ", ".join(f"{k} {'pass' if v['pass'] else 'FAIL'}" for k, v in res["replay"].items()), ""]
    def tri(b, ds, fn):
        return " / ".join(f"{fn(res['entries'][f'{b}_{ds}_s{s}']):.3f}" for s in SEEDS)
    for b in BASES:
        for ds in DSS:
            rd = res["readings"][f"{b}_{ds}"]
            L += [f"## {'CURRENT' if b == 'cur' else 'CPD'} {ds.upper()}{'' if rd['judged'] else ' (reported only)'}", "",
                  "| read | anchor pc | pc of u (no W_v) | pc of W_v u | cos to teacher | plan agree | slot overlap | eff patches/slot (s42) |",
                  "|---|---|---|---|---|---|---|---|",
                  f"| teacher anchors / teacher post plan | {tri(b, ds, lambda m: m['pc_T'])} | | | | | {tri(b, ds, lambda m: m['T_ov'])} | {res['entries'][f'{b}_{ds}_s42']['T_eff']} |"]
            for v in V:
                L.append(f"| {v} | {tri(b, ds, lambda m: m[v]['pc'])} | {tri(b, ds, lambda m: m[v]['pc_u'])} | {tri(b, ds, lambda m: m[v]['pc_Wvu'])} | "
                         f"{tri(b, ds, lambda m: m[v]['ct'])} | {tri(b, ds, lambda m: m[v]['agree'])} | {tri(b, ds, lambda m: m[v]['ov'])} | "
                         f"{res['entries'][f'{b}_{ds}_s42'][v]['eff']} |")
            L += ["", f"- T2 closure (post / pre): {rd['closure_T2post']} / {rd['closure_T2pre']} -> **{rd['T2_reading']}**",
                  f"- T1: " + "; ".join(f"{a}: {rd['T1'][a]['seeds_meeting_all_three']}/3 (d_pc {rd['T1'][a]['d_pc']}, d_ct {rd['T1'][a]['d_ct']}, "
                                        f"d_agree {rd['T1'][a]['d_agree']})" for a in rd["T1"]) + f" -> **{rd['T1_reading']}**", ""]
    open(sys.argv[2], "x").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
