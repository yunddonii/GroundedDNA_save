"""Stage K1' command files (rules: stageK1/PREREGISTRATION.md). Each cell = a base command of Stage S1v (td1_coco_S1v_N39_s<seed>)
or Stage S2 (td1_coco_S2c_N39_s<seed>) with ONLY the tag changed and the arm's flags appended:
  G0    : --disable_global_gate
  K1t   : --text_code_kl_share 0.5 --text_code_kl_share_tau 0.025
  K1tG0 : K1t + --disable_global_gate
  K1d   : K1t + --text_code_kl_path notext
  K1dG0 : K1d + --disable_global_gate
Gate: the Stage S1v Flickr seed-42 command unchanged (tag td1_flickr_K1gate_s42) -> log.csv must be byte-identical to
td1_flickr_S1v_N4_s42. Smoke: S1v base, K1dG0, --stop_after_epoch 1 (tag td1_coco_K1smoke_s42)."""
import os, re

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
OUT = os.path.join(TD, "stageK1", "cmds"); os.makedirs(OUT, exist_ok=True)
SHARE = ["--text_code_kl_share", "0.5", "--text_code_kl_share_tau", "0.025"]
ARMS = {"G0": ["--disable_global_gate"], "K1t": SHARE, "K1tG0": SHARE + ["--disable_global_gate"],
        "K1d": SHARE + ["--text_code_kl_path", "notext"], "K1dG0": SHARE + ["--text_code_kl_path", "notext", "--disable_global_gate"]}
BASES = {"S1v": f"{TD}/stageS1v/cmds/td1_coco_S1v_N39_s{{s}}.cmd", "S2c": f"{TD}/stageS2/cmds/td1_coco_S2c_N39_s{{s}}.cmd"}


def retag(cmd, old, new):
    assert cmd.count(f"--tag {old} ") == 1
    return cmd.replace(f"--tag {old} ", f"--tag {new} ", 1)


n = 0
for base, pat in BASES.items():
    for s in (42, 43, 44):
        cmd = open(pat.format(s=s)).read().strip()
        for arm, flags in ARMS.items():
            tag = f"td1_coco_{base}{arm}_N39_s{s}"
            new = retag(cmd, f"td1_coco_{base}_N39_s{s}", tag) + " " + " ".join(flags)
            open(os.path.join(OUT, tag + ".cmd"), "w").write(new + "\n"); n += 1
gate = open(f"{TD}/stageS1v/cmds/td1_flickr_S1v_N4_s42.cmd").read().strip()
open(os.path.join(OUT, "td1_flickr_K1gate_s42.cmd"), "w").write(retag(gate, "td1_flickr_S1v_N4_s42", "td1_flickr_K1gate_s42") + "\n")
smoke = open(BASES["S1v"].format(s=42)).read().strip()
smoke = retag(smoke, "td1_coco_S1v_N39_s42", "td1_coco_K1smoke_s42") + " " + " ".join(ARMS["K1dG0"])
smoke = re.sub(r"--stop_after_epoch \d+", "--stop_after_epoch 1", smoke); assert "--stop_after_epoch 1 " in smoke + " "
open(os.path.join(OUT, "td1_coco_K1smoke_s42.cmd"), "w").write(smoke + "\n")
print(n, "cells + gate + smoke written to", OUT)
