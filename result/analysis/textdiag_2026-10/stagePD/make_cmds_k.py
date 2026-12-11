"""Stage PD addendum K commands: on K64ap, G0 (global codeword removed), PS (per-position codon classifiers), TR (tree codon head),
TRG0 (tree + G0); gate (S1v Flickr s42) and smoke (Flickr N4 s42 K64 + PD1m + anchor term + tree + G0 + epoch checkpoints)."""
import os
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; IJ = os.path.join(TD, "stagePD", "cmds_ij"); G = os.path.join(TD, "stagePD", "cmds_g")
OUT = os.path.join(TD, "stagePD", "cmds_k"); os.makedirs(OUT, exist_ok=True)
G0 = ["--disable_global_gate"]; PS = ["--codon_head_structure", "per_position"]; TR = ["--codon_head_structure", "tree"]


def retag(c, o, n):
    assert c.count(f"--tag {o} ") == 1; return c.replace(f"--tag {o} ", f"--tag {n} ", 1)


for s in (42, 43, 44):
    base = open(f"{IJ}/td1_coco_S2cK64ap_N44_s{s}.cmd").read().strip()
    assert "--disable_global_gate" not in base and "--codon_head_structure" not in base and "--lambda_anchor_distill 1.0" in base
    for arm, extra in (("G0", G0), ("PS", PS), ("TR", TR), ("TRG0", TR + G0)):
        c = retag(base, f"td1_coco_S2cK64ap_N44_s{s}", f"td1_coco_S2cK64ap{arm}_N44_s{s}") + " " + " ".join(extra)
        open(f"{OUT}/td1_coco_S2cK64ap{arm}_N44_s{s}.cmd", "w").write(c + "\n")
gate = open(f"{TD}/stageS1v/cmds/td1_flickr_S1v_N4_s42.cmd").read().strip()
open(f"{OUT}/td1_flickr_PDgate9_s42.cmd", "w").write(retag(gate, "td1_flickr_S1v_N4_s42", "td1_flickr_PDgate9_s42") + "\n")
sm = open(f"{G}/td1_flickr_PDGsmoke_s42.cmd").read().strip()
open(f"{OUT}/td1_flickr_PDKHsmoke_s42.cmd", "w").write(
    retag(sm, "td1_flickr_PDGsmoke_s42", "td1_flickr_PDKHsmoke_s42") + " " + " ".join(["--lambda_anchor_distill", "1.0"] + TR + G0) + "\n")
print("12 cells + gate + smoke")
