"""SIB commands (2026-11-03; directive_sib_pev_20261103.txt section 1) = the selected parents' exact commands, entry
sib_entry.py --sib b0|b01 --graph stageSIB/graph/graph_<ds>_s42.npz --, new tag; nothing else changed (all coefficients, epochs, horizons,
caches, split, seed as the parent). Smoke: Flickr 1 epoch for off (default-off parity) / b0 / b01."""
import os, shlex
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); ENTRY = os.path.join(HERE, "sib_entry.py")
PAR = {"coco": ("stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "td1_coco_V6c1fK64apG0PSLT10W15{arm}_N44_s42"),
       "nus": ("stageV6/cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "td1_nus_V6fK64apG0PS{arm}_N9_s42"),
       "flickr25k": ("stageV6/cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd", "td1_flickr_V6fK64apG0PS{arm}_N9_s42")}
ARMS = {"b0": "SIB0", "b01": "SIBb01"}


def edit(tok, tag, mode, graph, stop=None):
    assert tok[:2] == ["python", "train_siglip2.py"]
    out = ["python", ENTRY, "--sib", mode, "--graph", graph, "--", "train_siglip2.py"]; i = 2
    while i < len(tok):
        if tok[i] == "--tag":
            out += ["--tag", tag]; i += 2; continue
        if stop is not None and tok[i] == "--stop_after_epoch":
            out += ["--stop_after_epoch", str(stop)]; i += 2; continue
        out.append(tok[i]); i += 1
    return out


for ds, (p, tpl) in PAR.items():
    tok = shlex.split(open(os.path.join(TD, p)).read()); graph = os.path.join(HERE, "graph", f"graph_{ds}_s42.npz")
    for mode, arm in ARMS.items():
        tag = tpl.format(arm=arm); open(os.path.join(HERE, "cmds", tag + ".cmd"), "w").write(" ".join(edit(tok, tag, mode, graph)) + "\n")
    if ds == "flickr25k":
        for mode, name in (("off", "td1_flickr_SIBoffSMK1_s42"), ("b0", "td1_flickr_SIB0SMK1_s42"), ("b01", "td1_flickr_SIBb01SMK1_s42")):
            open(os.path.join(HERE, "smoke", name + ".cmd"), "w").write(" ".join(edit(tok, name, mode, graph if mode != "off" else "none", stop=1)) + "\n")
print("ok")
