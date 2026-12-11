"""Addendum CB (2026-10-30; copy of make_cmds_pds.py), no source change: four cause-separation arms on MS-COCO N44, s42-44, plus one 5-epoch
smoke (s42) per arm.
  S   V6c1fK64apG0PSLA2      = cmds_c1f base, --sinkhorn_lambda_a 1.0 -> 0.2
  SN  V6c1fK64apG0PSLA2NP    = S without --routing_adaptive_topp (no per-patch top-p mask; plan_distill_target premask = postmask without a mask)
  SG  V6c1fK64apG0PSAe15LA02 = cmds_aa2 Ae15, --sinkhorn_lambda_a 1.0 -> 0.02
  P   V6c1fK64apG0PSKN       = cmds_c1f base + --text_code_kl_path notext
Usage: make_cmds_cb.py -> cmds_cb/"""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"
OUT = f"{V}/cmds_cb"


def la(c, old, new):
    assert c.count(f"--sinkhorn_lambda_a {old} ") == 1, old
    return c.replace(f"--sinkhorn_lambda_a {old} ", f"--sinkhorn_lambda_a {new} ")


def no_topp(c):
    # without a routing mask the post-mask plan IS the pre-mask plan; the validator refuses the inert "postmask" spelling (smoke 21:26)
    c2 = re.sub(r"--routing_adaptive_topp (?=--)", "", c).replace("--plan_distill_target postmask ", "--plan_distill_target premask ")
    assert c.count("--routing_adaptive_topp ") == 1 and "--routing_adaptive_topp " not in c2 and "--routing_adaptive_topp_min 0.6 " in c2
    assert c.count("--plan_distill_target postmask ") == 1 and c2.count("--plan_distill_target premask ") == 1
    return c2


ARMS = [  # (base cmd dir, base arm, new arm suffix/name, transform)
    ("cmds_c1f", "V6c1fK64apG0PS", "V6c1fK64apG0PSLA2", lambda c: la(c, "1.0", "0.2")),
    ("cmds_c1f", "V6c1fK64apG0PS", "V6c1fK64apG0PSLA2NP", lambda c: no_topp(la(c, "1.0", "0.2"))),
    ("cmds_aa2", "V6c1fK64apG0PSAe15", "V6c1fK64apG0PSAe15LA02", lambda c: la(c, "1.0", "0.02")),
    ("cmds_c1f", "V6c1fK64apG0PS", "V6c1fK64apG0PSKN", lambda c: c.rstrip("\n") + " --text_code_kl_path notext\n"),
]


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for cdir, base, arm, f in ARMS:
        for s in (42, 43, 44):
            t0 = f"td1_coco_{base}_N44_s{s}"; c = open(f"{V}/{cdir}/{t0}.cmd").read()
            assert c.count(f"--tag {t0} ") == 1 and c.count("\n") <= 1 and c.count("--stop_after_epoch 44 ") == 1
            assert "--hash_target_mode siglip_cos" in c and "--no_gumbel_softmax" in c and "--num_semantic_parts 5" in c and "--num_codebooks 5" in c
            assert "--free_router anchors" in c and "--text_code_kl_path" not in c and "--disable_global_gate" in c
            t = f"td1_coco_{arm}_N44_s{s}"; a = f(c).replace(f"--tag {t0} ", f"--tag {t} ")
            assert a.count(f"--tag {t} ") == 1 and a != c
            open(f"{OUT}/{t}.cmd", "w").write(a); n += 1
            if s == 42:
                sm = a.replace(f"--tag {t} ", f"--tag td1_coco_{arm}_smoke5_s42 ").replace("--stop_after_epoch 44 ", "--stop_after_epoch 5 ")
                assert "_smoke5_s42 " in sm and "--stop_after_epoch 5 " in sm
                open(f"{OUT}/td1_coco_{arm}_smoke5_s42.cmd", "w").write(sm); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
