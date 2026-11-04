"""FNE-LEO commands (2026-11-03; decision_fne_leo_screen_20261103) = the selected parents' exact commands with the entry
fne_entry.py --fne on --relation stageFNE/relation/rel_<ds>.npz -- prepended and a new tag; nothing else changed (all coefficients,
epochs, horizons, caches, split, seed as the parent). Smokes (Flickr, --stop_after_epoch 1): P4 pinned (pinned_entry.py, compact_save
only) vs P4 off (fne_entry --fne off) for flag-off parity; P6 on; P6b on with --eval_every 1."""
import os, shlex
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
PAR = {"coco": ("stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "td1_coco_V6c1fK64apG0PSLT10W15FNELEO_N44_s42"),
       "nus": ("stageV6/cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "td1_nus_V6fK64apG0PSFNELEO_N9_s42"),
       "flickr25k": ("stageV6/cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd", "td1_flickr_V6fK64apG0PSFNELEO_N9_s42")}


def edit(tok, tag, pre, stop=None):
    assert tok[:2] == ["python", "train_siglip2.py"]
    out = ["python"] + pre + ["train_siglip2.py"]; i = 2; seen = False
    while i < len(tok):
        if tok[i] == "--tag":
            out += ["--tag", tag]; i += 2; seen = True; continue
        if stop is not None and tok[i] == "--stop_after_epoch":
            out += ["--stop_after_epoch", str(stop)]; i += 2; continue
        out.append(tok[i]); i += 1
    assert seen
    return out


for ds, (p, tag) in PAR.items():
    tok = shlex.split(open(os.path.join(TD, p)).read()); rel = os.path.join(HERE, "relation", f"rel_{ds}.npz")
    on = [os.path.join(HERE, "fne_entry.py"), "--fne", "on", "--relation", rel, "--"]
    open(os.path.join(HERE, "cmds", tag + ".cmd"), "w").write(" ".join(edit(tok, tag, on)) + "\n")
    if ds == "flickr25k":
        for name, pre in (("td1_flickr_FNEP4pinSMK1_s42", [os.path.join(HERE, "pinned_entry.py"), "--"]),
                          ("td1_flickr_FNEP4offSMK1_s42", [os.path.join(HERE, "fne_entry.py"), "--fne", "off", "--relation", "none", "--"]),
                          ("td1_flickr_FNEP6onSMK1_s42", on)):
            open(os.path.join(HERE, "smoke", name + ".cmd"), "w").write(" ".join(edit(tok, name, pre, stop=1)) + "\n")
        # P6b (added after P6: eval_every 5 means a 1-epoch smoke never evaluates): FNE on with --eval_every 1 so the mid-eval path runs.
        open(os.path.join(HERE, "smoke", "td1_flickr_FNEP6bevalSMK1_s42.cmd"), "w").write(" ".join(edit(tok, "td1_flickr_FNEP6bevalSMK1_s42", on, stop=1) + ["--eval_every", "1"]) + "\n")
print("ok")
