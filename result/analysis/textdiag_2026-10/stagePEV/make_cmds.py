"""PEV commands (2026-11-03; directive_sib_pev_20261103.txt section 2) = the selected parents' exact commands with only: a new tag and the
entry pev_entry.py --pev mean|lse. Nothing else (seed, epochs, horizons, caches, split, every loss weight) changes. Also writes the smoke
commands: Flickr 1-epoch --pev off (default-off parity), mean and lse (--stop_after_epoch 1)."""
import os, shlex

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
ENTRY = os.path.join(HERE, "pev_entry.py")
PAR = {"coco": ("stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "td1_coco_V6c1fK64apG0PSLT10W15{}_N44_s42"),
       "nus": ("stageV6/cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "td1_nus_V6fK64apG0PS{}_N9_s42"),
       "flickr25k": ("stageV6/cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd", "td1_flickr_V6fK64apG0PS{}_N9_s42")}
ARM = {"mean": "PEVM", "lse": "PEVL"}


def edit(tokens, tag, mode):
    assert tokens[:2] == ["python", "train_siglip2.py"], tokens[:2]
    out, i = ["python", ENTRY, "--pev", mode, "--", "train_siglip2.py"], 2
    while i < len(tokens):
        if tokens[i] == "--tag":
            out += ["--tag", tag]; i += 2; continue
        out.append(tokens[i]); i += 1
    return out


os.makedirs(os.path.join(HERE, "cmds"), exist_ok=True); os.makedirs(os.path.join(HERE, "smoke"), exist_ok=True)
for ds, (p, t) in PAR.items():
    tok = shlex.split(open(os.path.join(TD, p)).read())
    for mode, arm in ARM.items():
        tag = t.format(arm)
        open(os.path.join(HERE, "cmds", tag + ".cmd"), "w").write(" ".join(edit(tok, tag, mode)) + "\n")
    if ds == "flickr25k":
        for mode, name in (("off", "td1_flickr_PEV0SMK1_s42"), ("mean", "td1_flickr_PEVMSMK1_s42"), ("lse", "td1_flickr_PEVLSMK1_s42")):
            x = edit(tok, name, mode); j = x.index("--stop_after_epoch"); x[j + 1] = "1"
            open(os.path.join(HERE, "smoke", name + ".cmd"), "w").write(" ".join(x) + "\n")
print("ok")
