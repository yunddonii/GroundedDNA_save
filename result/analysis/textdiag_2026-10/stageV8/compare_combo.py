"""Stage V8 round 3 (2026-11-18; PREREGISTRATION_R3_COMBO.md section 3.5): reported added-effect tables of a combination arm against RLA,
written before any combination cell finished. The verdict of every arm stays the compare_step.py screen against CURRENT; nothing here
is a verdict or a test (one seed per combination).
  RBH: CURRENT s42 | RLA s42 [RLA 42-44 range] | BHC s42 | RBH s42 | RBH - RLA | inside the RLA range? | interaction (RBH - RLA) - (BHC - CURRENT)
  RLX: CURRENT s42 | RLA s42 [RLA 42-44 range] | RLX s42 | RLX - RLA | inside the RLA range?
Inputs are read and validated with compare_seeds.load (fail-closed: any problem gives INCOMPLETE).
  compare_combo.py RBH | RLX      -> out/COMBO_<ARM>.md + .json (written once); exit 0 COMPLETE, 1 INCOMPLETE, 2 refused
  compare_combo.py --control       RLA against itself (every RLA difference 0, every value inside its range) + a missing arm (INCOMPLETE)"""
import contextlib, importlib.machinery, importlib.util, io, json, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    ld = importlib.machinery.SourceFileLoader(name, path); m = importlib.util.module_from_spec(importlib.util.spec_from_loader(ld.name, ld)); ld.exec_module(m); return m


CS = _load("compare_seeds_for_combo", os.path.join(HERE, "compare_seeds.py"))
B, GROUPS, AXN, ALL = CS.B, CS.GROUPS, CS.AXN, CS.ALL
PARTS = {"RBH": ("RLA", "BHC"), "RLX": ("RLA",), "RLO": ("RLA",), "CIR": ("RLA",)}


def readings():
    L = [("mAP@R", lambda r: r["mAP"]), ("U/N final DNA", lambda r: r["coll"]["U_over_N"]), ("pair collision", lambda r: r["coll"]["pair_collision"]),
         ("P(collision | no shared label)", lambda r: r["coll"]["unrelated_pair_collision"])]
    for i in range(4):
        L += [(f"E1 {AXN[i]}", lambda r, i=i: r["near"][i]["E1"]), (f"N1 {AXN[i]}", lambda r, i=i: r["near"][i]["N1"]),
              (f"U1 {AXN[i]}", lambda r, i=i: r["near"][i]["U1"]), (f"decoding AP {AXN[i]}", lambda r, i=i: r["dec"]["AP"][i]),
              (f"decoding coverage {AXN[i]}", lambda r, i=i: r["dec"]["cov"][i])]
    return L


def stage_share(raw, n):
    """share of the lost unique codes lost between K and RAW (codon stage)."""
    lost = n - raw["BIOG"]["U"]
    return (raw["K"]["U"] - raw["RAW"]["U"]) / lost if lost > 0 else None


def build(arm, out_root, cur_root, usage_root, rla_dir="RLA", r3_dir="R3_RLA"):
    P = []
    pr, Rr = CS.load(rla_dir, out_root, cur_root, usage_root, ALL, r3_dir=r3_dir); P += pr
    pa, Ra = CS.load(arm, out_root, cur_root, usage_root, (42,), cur_seeds=ALL); P += pa
    Rb = None
    if "BHC" in PARTS.get(arm, ()):
        pb, Rb = CS.load("BHC", out_root, cur_root, usage_root, (42,), cur_seeds=ALL); P += pb
    return P, Rr, Ra, Rb


def tables(arm, Rr, Ra, Rb):
    f4 = lambda v: "-" if v is None else f"{v:.4f}"; d4 = lambda v: "-" if v is None else f"{v:+.4f}"
    L, J = [], {}
    for g in GROUPS:
        n = CS.CHK.GROUPS[g]; J[g] = {}
        hb = " | BHC s42" if Rb else ""; hi = " | interaction (RBH - RLA) - (BHC - CURRENT)" if Rb else ""
        L += ["", f"## {g}", "", f"| reading | CURRENT s42 | RLA s42 [42-44 range]{hb} | {arm} s42 | {arm} - RLA s42 | inside the RLA range{hi} |",
              "|---" * (6 + (2 if Rb else 0)) + "|"]
        rows = [(nm, f) for nm, f in readings()] + [("codon-stage share of lost unique codes", None)]
        for nm, f in rows:
            if f is None:
                cur = stage_share(Rr[g]["rawC"][42], n); rl = [stage_share(Rr[g]["rawA"][s], n) for s in ALL]
                a = stage_share(Ra[g]["rawA"][42], n); bh = stage_share(Rb[g]["rawA"][42], n) if Rb else None
            else:
                cur = f(Rr[g]["C"][42]); rl = [f(Rr[g]["A"][s]) for s in ALL]; a = f(Ra[g]["A"][42]); bh = f(Rb[g]["A"][42]) if Rb else None
            # (2026-11-18, audit_v8_combo_launch) an undefined value (e.g. no unique code lost: U_final = N) stays None and is shown '-';
            # every difference, range test and interaction that needs it is None too (never replaced by 0).
            ok_rl = all(x is not None for x in rl)
            lo, hi = (min(rl), max(rl)) if ok_rl else (None, None)
            dif = (a - rl[0]) if (a is not None and rl[0] is not None) else None
            inside = (lo <= a <= hi) if (ok_rl and a is not None) else None
            inter = (dif - (bh - cur)) if (Rb and dif is not None and bh is not None and cur is not None) else None
            J[g][nm] = {"CURRENT": cur, "RLA": rl, "BHC": bh, arm: a, "minus_RLA": dif, "inside_RLA_range": inside, "interaction": inter}
            L.append(f"| {nm} | {f4(cur)} | {f4(rl[0])} [{f4(lo)}-{f4(hi)}]" + (f" | {f4(bh)}" if Rb else "") + f" | {f4(a)} | {d4(dif)} | {'-' if inside is None else 'yes' if inside else 'no'}"
                     + (f" | {d4(inter)}" if Rb else "") + " |")
        sl = lambda raw: " / ".join(str(raw["slots"][str(m)]["codons_used"]) for m in range(5))
        L.append(f"| distinct RAW codons per slot 0-4 | {sl(Rr[g]['rawC'][42])} | {sl(Rr[g]['rawA'][42])}" + (f" | {sl(Rb[g]['rawA'][42])}" if Rb else "")
                 + f" | {sl(Ra[g]['rawA'][42])} | | |" + (" |" if Rb else ""))
    return L, J


def compare(arm, out_root=None, cur_root=None, usage_root=None, out_path=None):
    out_root, cur_root, usage_root = out_root or CS.OUT, cur_root or CS.CUR_OUT, usage_root or CS.OUT
    mp = out_path or os.path.join(CS.OUT, f"COMBO_{arm}.md"); jp = mp[:-3] + ".json"
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: written once"); return 2
    head = [f"# Stage V8 round 3 — {arm} against RLA (PREREGISTRATION_R3_COMBO.md 3.5; reported, not a verdict)", "",
            "One seed per combination (42). The verdict is the compare_step.py screen against CURRENT. 'inside the RLA range' uses RLA seeds 42-44; "
            "a value outside it is a description, not statistical significance." + (" The interaction column is (RBH - RLA) - (BHC - CURRENT) at seed 42." if arm == "RBH" else
            (" RLO - RLA is the effect of removing the four local instance NT-Xent terms on top of RLA (PREREGISTRATION_R3_RLO.md)." if arm == "RLO" else
            " CIR - RLA = moving the same relation term from the pre-VQ tokens (cosine) to the local codon probabilities (expected Hamming): "
            "position AND similarity change together; CIR is not RLA plus a term (PREREGISTRATION_R4_CIR.md)." if arm == "CIR" else
            " RLX - RLA is the increment of the exclusion on top of RLA; there is no exclusion-alone arm.")), ""]
    P, Rr, Ra, Rb = build(arm, out_root, cur_root, usage_root)
    if P:
        L = head + ["INCOMPLETE: a required input is missing, malformed or breaks the count contract. Nothing is interpreted.", ""] + [f"- {p}" for p in P[:40]]
        json.dump({"arm": arm, "state": "INCOMPLETE", "problems": P}, open(jp, "w"), indent=1); open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 1
    L, J = tables(arm, Rr, Ra, Rb)
    json.dump({"arm": arm, "state": "COMPLETE", "tables": J}, open(jp, "w"), indent=1, default=str); open(mp, "w").write("\n".join(head + L) + "\n"); print("\n".join(head + L)); return 0


def control():
    ok = {}; buf = io.StringIO()
    with tempfile.TemporaryDirectory() as d:
        o = CS.OUT
        for sub in ("RLA", "R3_RLA", "CURRENT"):
            shutil.copytree(os.path.join(o, sub), os.path.join(d, sub), ignore=shutil.ignore_patterns("run"))
        shutil.copytree(os.path.join(d, "RLA"), os.path.join(d, "RLX"))                 # a stand-in combination equal to RLA seed 42
        for k in ("usage",):
            for f in os.listdir(os.path.join(d, "RLX", k)):
                if f.endswith(".json"):
                    p = os.path.join(d, "RLX", k, f); j = json.load(open(p)); j["run"] = j["run"].replace("PSLT10W15RLA_", "PSLT10W15RLX_").replace("PSRLA_", "PSRLX_")
                    json.dump(j, open(p, "w"))
        with contextlib.redirect_stdout(buf):
            r = compare("RLX", d, CS.CUR_OUT, d, os.path.join(d, "c1.md"))
        js = json.load(open(os.path.join(d, "c1.json")))
        ok["RLA copied as the combination: COMPLETE, every difference 0, every value inside the RLA range"] = r == 0 and js["state"] == "COMPLETE" and all(
            v["minus_RLA"] == 0 and v["inside_RLA_range"] for t in js["tables"].values() for v in t.values())
        with contextlib.redirect_stdout(buf):
            r2 = compare("RLX", d, CS.CUR_OUT, d, os.path.join(d, "c1.md"))
        ok["a second call is refused"] = r2 == 2
        shutil.rmtree(os.path.join(d, "RLX", "near"))
        with contextlib.redirect_stdout(buf):
            r3 = compare("RLX", d, CS.CUR_OUT, d, os.path.join(d, "c2.md"))
        js3 = json.load(open(os.path.join(d, "c2.json")))
        ok["a missing reading -> rc 1, INCOMPLETE, no table"] = r3 == 1 and js3["state"] == "INCOMPLETE" and "tables" not in js3
        with contextlib.redirect_stdout(buf):
            r4 = compare("RBH", d, CS.CUR_OUT, d, os.path.join(d, "c3.md"))
        ok["RBH before its cells (and BHC) exist -> rc 1, INCOMPLETE"] = r4 == 1
        shutil.rmtree(os.path.join(d, "RLX")); shutil.copytree(os.path.join(o, "RLB"), os.path.join(d, "RLX"), ignore=shutil.ignore_patterns("run"))
        for f in os.listdir(os.path.join(d, "RLX", "usage")):                       # a stand-in combination equal to RLB seed 42 (known numbers)
            if f.endswith(".json"):
                p = os.path.join(d, "RLX", "usage", f); j = json.load(open(p)); j["run"] = j["run"].replace("PSLT10W15RLB_", "PSLT10W15RLX_").replace("PSRLB_", "PSRLX_")
                json.dump(j, open(p, "w"))
        with contextlib.redirect_stdout(buf):
            r5 = compare("RLX", d, CS.CUR_OUT, d, os.path.join(d, "c4.md"))
        js5 = json.load(open(os.path.join(d, "c4.json")))
        t = js5.get("tables", {})
        ok["RLB copied as the combination: COMPLETE, NUS mAP@R difference = RLB - RLA (.6814 - .7027) and outside the RLA range, Flickr -.0312"] = r5 == 0 \
            and abs(t["nus_base"]["mAP@R"]["minus_RLA"] - (-0.0213)) < 6e-4 and not t["nus_base"]["mAP@R"]["inside_RLA_range"] \
            and abs(t["flickr25k_base"]["mAP@R"]["minus_RLA"] - (-0.0312)) < 6e-4
        p = os.path.join(d, "RLX", "collision", "nus_base_s42.json"); j = json.load(open(p)); n = j["N"]   # no unique code lost: U = N at every stage
        for st in ("K", "RAW", "BIOG"):
            j[st]["U"] = n; j[st]["U_over_N"] = 1.0
        j["decomposition"] = dict(j.get("decomposition") or {}, N_minus_UK=0, UK_minus_UR=0, UR_minus_UB=0); json.dump(j, open(p, "w"))
        with contextlib.redirect_stdout(buf):
            r6 = compare("RLX", d, CS.CUR_OUT, d, os.path.join(d, "c5.md"))
        js6 = json.load(open(os.path.join(d, "c5.json"))); v = js6.get("tables", {}).get("nus_base", {}).get("codon-stage share of lost unique codes", {})
        md6 = open(os.path.join(d, "c5.md")).read()
        ok["U_final = N: COMPLETE; the undefined share and its difference / range test are None (shown '-'), not 0; other readings intact"] = r6 == 0 \
            and v.get(arm_key := "RLX") is None and v.get("minus_RLA") is None and v.get("inside_RLA_range") is None \
            and js6["tables"]["nus_base"]["mAP@R"]["minus_RLA"] is not None and "| codon-stage share of lost unique codes |" in md6
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    good = all(ok.values()); print("CONTROL", "PASS" if good else "FAIL"); return 0 if good else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--control"]:
        sys.exit(control())
    if len(a) == 1 and a[0] in PARTS:
        sys.exit(compare(a[0]))
    print(__doc__); sys.exit(2)
