"""Addendum V summary (written before the COCO cells finish; rule fixed in addendum V): one COCO arm (C1 V6c1K64apG0PS / C2 V6c2K64apG0PS, N44)
against the reused matched OFF N44 scored with the same arm's captions (stageV6/v6coco_<arm>/). Readings P1-P4 per seed; after both arms are
summarized, the choice rule: candidate = P3 and P1 and P2 hold 3/3; one candidate -> chosen; two -> higher mean R(slot 2), within .02 -> higher
mean val mAP@R; none -> reported to the user. Writes summary_v6coco_<arm>.json, SUMMARY_V6COCO_<ARM>.md and, with both, summary_v6coco_choice.json
and SUMMARY_V6COCO_CHOICE.md. n = 3, descriptive, no test."""
import argparse, json, os

import numpy as np

import summarize_v6 as S6

HERE = S6.HERE
ARMS = {"c1": ("V6c1K64apG0PS_N44", "C_other_object", "C1 largest other thing"), "c2": ("V6c2K64apG0PS_N44", "C_used_object", "C2 object the primary uses")}
OFF, OLD, N, T = "S2cK64G0OFF_N44", "S2listK64apG0_N44", 44, 0.18


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True, choices=sorted(ARMS)); a = ap.parse_args()
    armname, field, label = ARMS[a.arm]; cfg = dict(new_axis=field, obj=["C_primary_object", field], T=T)
    O = os.path.join(HERE, f"v6coco_{a.arm}"); runs = S6.load_runs("coco"); f = S6.f
    ka, ko, kold = runs.get(armname, {}), runs.get(OFF, {}), runs.get(OLD, {})
    ss = [s for s in S6.SEEDS if s in ka and s in ko]
    A = {s: S6.metrics(O, cfg, ka[s], N, "own") for s in ss}; F = {s: S6.metrics(O, cfg, ko[s], N, "own") for s in ss}
    Rold = {s: S6.logrow(kold[s], N) for s in ss if s in kold}
    rk = f"codon_R_{field}"; AX = ["C_primary_object", field, "C_action", "C_scene_type"]
    p1 = {s: bool(A[s].get("codon_S4ci") and A[s]["codon_S4ci"][0] > 0 and A[s].get("codon_axes_pos", 0) >= 3) for s in ss}
    p2 = {s: A[s].get("codon_Sobj", np.nan) - F[s].get("codon_Sobj", np.nan) for s in ss}
    p3 = {s: bool(A[s].get(rk, -1) > 0 and A[s].get(rk, -1) > F[s].get(rk, 9)) for s in ss}
    ln = S6.jl(os.path.join(O, "labelnmi", "labelnmi.json")); p4 = None; nmi = {}
    if ln:
        by = {S6.runname(os.path.dirname(os.path.dirname(rd))) + "__" + os.path.basename(rd): v["nmi_corrected_per_slot"] for rd, v in ln["runs"].items()}
        g = lambda rd: by.get(S6.runname(rd) + f"__e{N:03d}")
        for s in ss:
            ta, to = g(ka[s]), g(ko[s])
            if ta and to:
                nmi[s] = (float(np.nanmean([np.nan if v[2] is None else v[2] for v in ta.values()])), float(np.nanmean([np.nan if v[2] is None else v[2] for v in to.values()])))   # None = label without positives
        p4 = len(nmi) == 3 and all(x > y for x, y in nmi.values())
    ok = {"P1": len(ss) == 3 and all(p1.values()), "P2": len(ss) == 3 and all(v >= T for v in p2.values()), "P3": len(ss) == 3 and all(p3.values()), "P4": p4}
    out = {"arm": a.arm, "label": label, "field": field, "seeds": ss, "P1": p1, "P2_vs_off": p2, "P3": p3, "P4_slot2_nmi_text_off": nmi, "pass": ok,
           "candidate": bool(ok["P1"] and ok["P2"] and ok["P3"]), "mean_R_slot2": float(np.nanmean([A[s].get(rk, np.nan) for s in ss])) if ss else None,
           "mean_mAP": float(np.nanmean([A[s].get("mAP", np.nan) for s in ss])) if ss else None, "arm_metrics": A, "off_metrics": F, "old_retrieval": Rold}
    L = [f"# Addendum V — COCO {label} ({armname}) vs matched OFF N44", "", f"n = 3, descriptive, no test; T = {T}; scored against this arm's captions.", "",
         "| seed | S4 [CI] | axes R>0 | R primary / slot 2 / action / scene | R slot 2 text / OFF (P3) | S_obj text / OFF / Δ (P2) | mAP@R text / OFF / old S2list | unique | slot cos | slot-2 nMI text / OFF |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s in ss:
        x, o_ = A[s], F[s]; ci = x.get("codon_S4ci") or [None, None]
        L.append(f"| {s} | {f(x.get('codon_S4'))} [{f(ci[0])}, {f(ci[1])}] | {x.get('codon_axes_pos')} | " + " / ".join(f(x.get(f'codon_R_{z}')) for z in AX)
                 + f" | {f(x.get(rk))} / {f(o_.get(rk))} | {f(x.get('codon_Sobj'))} / {f(o_.get('codon_Sobj'))} / {f(p2[s])} | {f(x.get('mAP'), False)} / "
                 f"{f(o_.get('mAP'), False)} / {f(Rold.get(s, {}).get('mAP'), False)} | {f(x.get('unique'), False)} | {f(x.get('cos'), False)} | "
                 + (f"{nmi[s][0]:.3f} / {nmi[s][1]:.3f}" if s in nmi else "—") + " |")
    L += ["", f"- P1 {ok['P1']}  P2 {ok['P2']}  **P3 {ok['P3']}**  P4 {ok['P4']}  → candidate: **{out['candidate']}**", ""]
    json.dump(out, open(os.path.join(HERE, f"summary_v6coco_{a.arm}.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(HERE, f"SUMMARY_V6COCO_{a.arm.upper()}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
    S = {k: json.load(open(os.path.join(HERE, f"summary_v6coco_{k}.json"))) for k in ARMS if os.path.exists(os.path.join(HERE, f"summary_v6coco_{k}.json"))}
    if len(S) == 2:
        cand = [k for k in ARMS if S[k]["candidate"]]
        if len(cand) == 1:
            choice, why = cand[0], "the only arm with P3, P1 and P2"
        elif len(cand) == 2:
            r1, r2 = S["c1"]["mean_R_slot2"], S["c2"]["mean_R_slot2"]
            if abs(r1 - r2) >= .02:
                choice, why = ("c1" if r1 > r2 else "c2"), f"both candidates; higher mean R(slot 2) ({r1:+.3f} vs {r2:+.3f})"
            else:
                m1, m2 = S["c1"]["mean_mAP"], S["c2"]["mean_mAP"]
                choice, why = ("c1" if m1 >= m2 else "c2"), f"both candidates, R(slot 2) within .02; higher mean mAP@R ({m1:.4f} vs {m2:.4f})"
        else:
            choice, why = None, "no arm passes P3 + P1 + P2: reported to the user; COCO slot 2 stays outside the claim"
        c = {"candidates": cand, "choice": choice, "label": ARMS[choice][2] if choice else None, "why": why,
             "per_arm": {k: {"pass": S[k]["pass"], "mean_R_slot2": S[k]["mean_R_slot2"], "mean_mAP": S[k]["mean_mAP"]} for k in ARMS}}
        json.dump(c, open(os.path.join(HERE, "summary_v6coco_choice.json"), "w"), indent=1)
        open(os.path.join(HERE, "SUMMARY_V6COCO_CHOICE.md"), "w").write(f"# Addendum V choice\n\n- choice: **{c['label']}** — {why}\n- per arm: {json.dumps(c['per_arm'])}\n")
        print("CHOICE:", c)


if __name__ == "__main__":
    main()
