"""T2CT command generator (2026-11-29; PREREGISTRATION_T2CT.md 74d5679a + AMEND1 05b334da). Builds, from the verified CURRENT / CPD
seed commands that stageTCX/gen_tcx.py already reads (stage V8 gen_step / gen_seeds), the two gate cells and the 27 training cells:

  gate  goff : CPD(flickr, s42) epochs 0-4, flag OMITTED          tag td1_flickr_V6fK64apG0PSCPDT2OFF_N4_s42
  gate  gmech: CPD(flickr, s42) epochs 0-4 + --codon_input_mix top2_weighted   tag td1_flickr_V6fK64apG0PSCPDT2MECH_N4_s42
  cells CURB / CURT2 / CPDT2 (ds in coco, nus, flickr; s in 42, 43, 44), stop 59 (lr horizon end; everything else = the short recipe)
        CURB  = CURRENT(ds, s)                       CURT2 = CURB + flag        CPDT2 = CPD(ds, s) + flag (CPD = CURRENT + detach)

  gen_t2ct.py --write   writes stageT2CT/cmds/*.cmd (refuses to change an existing file)
  gen_t2ct.py --check   rebuilds everything and checks the construction against the sources (exit 0 only if every item passes)
No command is run by this file."""
import importlib.util
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"   # absolute: copies (mutants) read the real sources
CMDS = os.path.join(HERE, "cmds")


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = _mod("gen_tcx_for_t2ct", os.path.join(TD, "stageTCX", "gen_tcx.py"))
FLAG = ["--codon_input_mix", "top2_weighted"]
STOP = 59
GATE_STOP = 4
ARMS = ("CURB", "CURT2", "CPDT2")
GATE = {"goff": ("flickr", 42, "CPD", [], "td1_flickr_V6fK64apG0PSCPDT2OFF_N4_s42"),
        "gmech": ("flickr", 42, "CPD", FLAG, "td1_flickr_V6fK64apG0PSCPDT2MECH_N4_s42")}
REF_CPD_FLICKR_CMD = os.path.join(TD, "stageV8", "cmds", "td1_flickr_V6fK64apG0PSCPD_N9_s42.cmd")   # the 11-24 CPD Flickr s42 command


def tag(ds, arm, s):
    assert arm in ARMS, arm
    return f"td1_{ds}_{G.RECIPE[ds]}{arm}_N{STOP}_s{s}"


def _build(ds, s, base, extra, t, stop):
    flags = (list(G.CPD_FLAG) if base == "CPD" else []) + list(extra)
    return G.GS.build(G.checked(ds, s), t, flags, stop=stop, arm="CPD")      # arm "CPD" = the stage V8 round-7 entry + route


def commands():
    out = {}
    for k, (ds, s, base, extra, t) in GATE.items():
        out[t] = _build(ds, s, base, extra, t, GATE_STOP)
    for ds in G.DATASETS:
        for s in G.SEEDS:
            out[tag(ds, "CURB", s)] = _build(ds, s, "CUR", [], tag(ds, "CURB", s), STOP)
            out[tag(ds, "CURT2", s)] = _build(ds, s, "CUR", FLAG, tag(ds, "CURT2", s), STOP)
            out[tag(ds, "CPDT2", s)] = _build(ds, s, "CPD", FLAG, tag(ds, "CPDT2", s), STOP)
    return out


def _tok(cmd):
    return shlex.split(cmd.strip())


def _set(tok, key, val):
    t = list(tok)
    t[t.index(key) + 1] = val
    return t


def check(cmds, verbose=True):
    sys.path.insert(0, "/home/yschoi/gdna_textdiag")
    from config import Config                                             # the applied tree's parser
    p = Config.build_parser()
    ok = {}
    pre = ["python", G.GS.ENTRY_R7, "--route", G.GS.ROUTE_R7, "--", "train_siglip2.py"]
    goff_t, gmech_t = GATE["goff"][4], GATE["gmech"][4]
    goff, gmech = _tok(cmds[goff_t]), _tok(cmds[gmech_t])
    ref = _tok(open(REF_CPD_FLICKR_CMD).read())
    ok["goff = the 11-24 CPD Flickr s42 command except tag and --stop_after_epoch 4"] = \
        _set(_set(goff, "--tag", ref[ref.index("--tag") + 1]), "--stop_after_epoch", "9") == ref and \
        goff[goff.index("--stop_after_epoch") + 1] == "4"
    ok["goff has no --codon_input_mix token"] = "--codon_input_mix" not in goff
    ok["gmech = goff + --codon_input_mix top2_weighted except the tag"] = _set(gmech, "--tag", goff_t) == goff + FLAG
    for ds in G.DATASETS:
        for s in G.SEEDS:
            src = G.checked(ds, s)
            xb = _tok(open(os.path.join(TD, "stageTCX", "cmds", G.tag(ds, "XB", s) + ".cmd")).read())
            b, ct, pt = (_tok(cmds[tag(ds, a, s)]) for a in ARMS)
            ok[f"{ds} s{s} CURB prefix = round-7 entry + route"] = b[:6] == pre
            bb = _set(_set(b[6:], "--tag", src[src.index("--tag") + 1]), "--stop_after_epoch", str(G.PRIMARY[ds]))
            ok[f"{ds} s{s} CURB = CURRENT except tag and stop"] = bb == src[2:]
            ok[f"{ds} s{s} CURB has no CPD flag and no mix flag"] = G.CPD_FLAG[0] not in b and "--codon_input_mix" not in b
            ok[f"{ds} s{s} CURB stop = {STOP}"] = b[b.index("--stop_after_epoch") + 1] == str(STOP)
            ok[f"{ds} s{s} CURT2 = CURB + flag except the tag"] = _set(ct, "--tag", tag(ds, "CURB", s)) == b + FLAG
            ok[f"{ds} s{s} CPDT2 = TCX BASE (XB) + flag except the tag"] = _set(pt, "--tag", G.tag(ds, "XB", s)) == xb + FLAG
            for a, tk in zip(ARMS, (b, ct, pt)):
                ns = p.parse_args(tk[6:])
                ok[f"{ds} s{s} {a} parses: random_seed {s}, val_split_seed 42, mix {'top2_weighted' if a != 'CURB' else 'top1'}"] = \
                    ns.random_seed == s and ns.val_split_seed == 42 and \
                    ns.codon_input_mix == ("top1" if a == "CURB" else "top2_weighted")
    for k in ("goff", "gmech"):
        ns = p.parse_args(_tok(cmds[GATE[k][4]])[6:])
        ok[f"{k} parses: random_seed 42, val_split_seed 42, stop 4, mix {'top1' if k == 'goff' else 'top2_weighted'}"] = \
            ns.random_seed == 42 and ns.val_split_seed == 42 and ns.stop_after_epoch == 4 and \
            ns.codon_input_mix == ("top1" if k == "goff" else "top2_weighted")
    for k, v in sorted(cmds.items()):
        f = os.path.join(CMDS, k + ".cmd")
        ok[f"{k}.cmd content = generator output"] = os.path.isfile(f) and open(f).read() == v + "\n"
    ok["exactly the 29 generated command files in cmds/"] = os.path.isdir(CMDS) and \
        sorted(os.listdir(CMDS)) == sorted(k + ".cmd" for k in cmds) and len(cmds) == 29
    if verbose:
        for k, v in ok.items():
            print(f"[{'PASS' if v else 'FAIL'}] {k}")
    return 0 if ok and all(ok.values()) else 1


def main(argv):
    cmds = commands()
    if argv == ["--write"]:
        os.makedirs(CMDS, exist_ok=True)
        for k, v in sorted(cmds.items()):
            f = os.path.join(CMDS, k + ".cmd")
            if os.path.exists(f):
                assert open(f).read() == v + "\n", f"{f} exists with different content"
                continue
            with open(f, "w") as fh:
                fh.write(v + "\n")
        print(f"wrote {len(cmds)} command files to {CMDS}")
        return 0
    if argv == ["--check"]:
        return check(cmds)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
