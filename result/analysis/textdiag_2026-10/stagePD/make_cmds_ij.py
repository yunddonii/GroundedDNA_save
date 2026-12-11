"""Stage PD addenda I/J commands: K64ap (K64m + anchor term), K64b (K64 + bijection), K64mb (K64m + bijection); gate; smoke."""
import os
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; G = os.path.join(TD, "stagePD", "cmds_g")
OUT = os.path.join(TD, "stagePD", "cmds_ij"); os.makedirs(OUT, exist_ok=True)
ANC = ["--lambda_anchor_distill", "1.0"]; BIJ = ["--lambda_codeword_codon_sinkhorn", "0.1"]


def retag(c, o, n):
    assert c.count(f"--tag {o} ") == 1; return c.replace(f"--tag {o} ", f"--tag {n} ", 1)


def g(arm, s):
    c = open(f"{G}/td1_coco_S2c{arm}_N44_s{s}.cmd").read().strip()
    assert "--lambda_anchor_distill" not in c and "--lambda_codeword_codon_sinkhorn" not in c and "--codebook_size 64 " in c
    return c


for s in (42, 43, 44):
    for new, src, extra in (("K64ap", "K64m", ANC), ("K64b", "K64", BIJ), ("K64mb", "K64m", BIJ)):
        c = retag(g(src, s), f"td1_coco_S2c{src}_N44_s{s}", f"td1_coco_S2c{new}_N44_s{s}") + " " + " ".join(extra)
        open(f"{OUT}/td1_coco_S2c{new}_N44_s{s}.cmd", "w").write(c + "\n")
gate = open(f"{TD}/stageS1v/cmds/td1_flickr_S1v_N4_s42.cmd").read().strip()
open(f"{OUT}/td1_flickr_PDgate8_s42.cmd", "w").write(retag(gate, "td1_flickr_S1v_N4_s42", "td1_flickr_PDgate8_s42") + "\n")
sm = open(f"{G}/td1_flickr_PDGsmoke_s42.cmd").read().strip()
assert "--free_router_freeze_epoch" not in sm
open(f"{OUT}/td1_flickr_PDIJsmoke_s42.cmd", "w").write(
    retag(sm, "td1_flickr_PDGsmoke_s42", "td1_flickr_PDIJsmoke_s42") + " " + " ".join(ANC + BIJ + ["--free_router_freeze_epoch", "2"]) + "\n")
print("9 cells + gate + smoke")
