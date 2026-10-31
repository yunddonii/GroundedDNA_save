"""(2026-10-29) also the Stage SOT deployment-only sparse OT modes Q10 / Q40 (missing modes print —).
Summary of the 1-3 follow-up (run_cwm_score.sh): retrieval and interpretability of the deployed codes under D (student, as trained),
MX (codeword memory + OT) and AM (codeword-memory argmax, hard pooling), on the v6 base finals; C (codebook-mean anchors) from the
existing `_cb` scores alongside. D control: the D scores produced through the wrapper must equal the existing base scores (gstrat codon
S4, slot cosine, decoding) and the logged eval mAP@R. Seed means, per-seed deltas vs D; n = 3, descriptive, no test."""
import csv, glob, json, os

import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(RA); V6 = os.path.join(TD, "stageV6")
DS = {"coco": ("v6c1f_coco", "C_other_object", 44), "nus": ("v6f_nus", "C_condition", 9), "flickr25k": ("v6f_flickr25k", "C_condition", 9)}


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def read(O, n, AX, mid=None):
    o = {}
    m = mid if mid is not None else jl(os.path.join(O, "mideval", n + ".json"))
    if m:
        o["mAP"] = m["eval_mAP_at_R"]; o["unique"] = m["eval_unique_code_ratio"]
    g = jl(os.path.join(O, "gstrat", n + ".json"))
    if g:
        lx = g["codon"]["lexical"]; o["S4"] = lx["S"]["value"]
        for a in AX:
            if lx["per_axis"].get(a) is not None:
                o[f"R_{a}"] = lx["per_axis"][a]["R"]
        ex = g["codon"].get("lexical_axis_exclusive")
        if ex:
            o["xS4"] = ex["S"]["value"]
    s = jl(os.path.join(O, "slot", n + ".json"))
    if s:
        d = list(s.values())[0]["deployed"]; o["cos"] = d["slot_token_cos_mean"]; o["slots_per_patch"] = d.get("eff_slots_per_patch")
    dec = jl(os.path.join(O, "decoding", n + ".json"))
    if dec:
        o["c2w"] = float(np.mean(dec["codon"]["own_slot"]))
    return o


def logged(epoch_dir, e):
    run = os.path.dirname(os.path.dirname(epoch_dir.rstrip("/")))
    r = {int(x["epoch"]): x for x in csv.DictReader(open(os.path.join(run, "log.csv")))}
    return {"eval_mAP_at_R": float(r[e]["eval_mAP_at_R"]), "eval_unique_code_ratio": float(r[e]["eval_unique_code_ratio"])}


def main():
    L = ["# 1-3 follow-up: retrieval and interpretability of codeword-memory routing (no training)", "",
         "v6 base finals (COCO N44 e044, NUS / Flickr N9 e009), seeds 42–44, unchanged post scorers run through `cwm_score.py`. D = student as "
         "trained; MX = codeword memory + OT; AM = codeword-memory argmax (hard pooling); C = codebook-mean anchors (existing `_cb` scores). "
         "Seed mean; Δ = mean of per-seed differences vs D (count of seeds with the same sign). n = 3, descriptive, no test.", ""]
    keys = ["mAP", "unique", "S4", "xS4", "c2w", "cos", "slots_per_patch"]
    for ds, (base, ax2, e) in DS.items():
        AX = ["C_primary_object", ax2, "C_action", "C_scene_type"]; Ob = os.path.join(V6, base)
        names = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(RA, f"cwm_D_{ds}", "gstrat", "*.json")))
        if not names:
            continue
        rows = {m: {} for m in ("C", "D", "MX", "AM", "Q10", "Q40")}; ctrl = []
        for n in names:
            jobs = [l.split() for l in open(os.path.join(RA, "cwm_lists", "jobs.txt")) if l.split()[0] == ds]  # same runs as qot_lists
            ed = next(j[2] for j in jobs if os.path.basename(os.path.dirname(os.path.dirname(j[2]))).split("+", 1)[1].split("+bs")[0] + "__" + os.path.basename(j[2]) == n)
            for m in ("D", "MX", "AM", "Q10", "Q40"):
                rows[m][n] = read(os.path.join(RA, f"cwm_{m}_{ds}"), n, AX)
            rows["C"][n] = read(Ob, n + "_cb", AX)
            ex = read(Ob, n, AX, mid=logged(ed, e)); dd = rows["D"][n]
            ctrl.append({k: (dd.get(k), ex.get(k)) for k in ("mAP", "unique", "S4", "cos", "c2w") if ex.get(k) is not None})
        bad = [(n, k, v) for n, c in zip(names, ctrl) for k, v in c.items() if v[0] is None or abs(v[0] - v[1]) > 1e-6]
        L += [f"## {ds} ({len(names)} seeds) — D control vs existing base scores: {'PASS' if not bad else 'FAIL ' + str(bad[:3])}", "",
              "| reading | C (cb mean) | D (student) | MX | AM | Q10 | Q40 | Δ MX − D | Δ AM − D | Δ Q10 − D | Δ Q40 − D |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in keys + [f"R_{a}" for a in AX]:
            mv = {m: [rows[m][n].get(k) for n in names] for m in rows}
            mean = lambda v: (f"{np.mean(v):.4f}" if v and all(x is not None for x in v) else "—")
            def dl(m):
                d = [a - b for a, b in zip(mv[m], mv["D"]) if a is not None and b is not None]
                if len(d) != len(names):
                    return "—"
                s = np.sign(np.mean(d)); return f"{np.mean(d):+.4f} ({sum(np.sign(x) == s for x in d)}/{len(d)})"
            L.append(f"| {k} | {mean(mv['C'])} | {mean(mv['D'])} | {mean(mv['MX'])} | {mean(mv['AM'])} | {mean(mv['Q10'])} | {mean(mv['Q40'])} | {dl('MX')} | {dl('AM')} | {dl('Q10')} | {dl('Q40')} |")
        L.append("")
    print("\n".join(L))


if __name__ == "__main__":
    main()
