"""Addendum CB extension to NUS-WIDE / Flickr25K (prepared 2026-10-30, launched only by a later decision): the CB arms on the v6 base N9
(cmds_v6f), seeds 42-44, plus one 5-epoch smoke (s42) per arm and dataset. AA2 on these datasets (never run) = the COCO AA2 transform:
--routing_space clip_dense with both epsilons x .15 (NUS .5/.1 -> .075/.015, Flickr 1.0/.1 -> .15/.015); SG = that + lambda_a x .1.
  S  V6fK64apG0PSLA2       lambda_a 1.0 -> 0.2
  SN V6fK64apG0PSLA2NP     S, no adaptive top-p, plan_distill_target premask
  G  V6fK64apG0PSAe15      AA2 transform
  SG V6fK64apG0PSAe15LA02  G + lambda_a 0.02
  P  V6fK64apG0PSKN        --text_code_kl_path notext"""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; OUT = f"{V}/cmds_cb_nf"


def la(c, new):
    assert c.count("--sinkhorn_lambda_a 1.0 ") == 1; return c.replace("--sinkhorn_lambda_a 1.0 ", f"--sinkhorn_lambda_a {new} ")


def nop(c):
    c2 = re.sub(r"--routing_adaptive_topp (?=--)", "", c).replace("--plan_distill_target postmask ", "--plan_distill_target premask ")
    assert "--routing_adaptive_topp " not in c2 and c2.count("--plan_distill_target premask ") == 1; return c2


def aa2(c):
    ei = re.search(r"--sinkhorn_epsilon_init ([0-9.]+) ", c).group(1); ef = re.search(r"--sinkhorn_epsilon_final ([0-9.]+) ", c).group(1)
    c = c.replace(f"--sinkhorn_epsilon_init {ei} ", f"--sinkhorn_epsilon_init {round(float(ei) * 0.15, 6)} ").replace(
        f"--sinkhorn_epsilon_final {ef} ", f"--sinkhorn_epsilon_final {round(float(ef) * 0.15, 6)} ")
    assert "--routing_space" not in c and "--axis_center none" in c; return c.rstrip("\n") + " --routing_space clip_dense\n"


ARMS = {"V6fK64apG0PSLA2": lambda c: la(c, "0.2"), "V6fK64apG0PSLA2NP": lambda c: nop(la(c, "0.2")), "V6fK64apG0PSAe15": aa2,
        "V6fK64apG0PSAe15LA02": lambda c: la(aa2(c), "0.02"), "V6fK64apG0PSKN": lambda c: c.rstrip("\n") + " --text_code_kl_path notext\n"}


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for ds in ("nus", "flickr"):
        for arm, f in ARMS.items():
            for s in (42, 43, 44):
                t0 = f"td1_{ds}_V6fK64apG0PS_N9_s{s}"; c = open(f"{V}/cmds_v6f/{t0}.cmd").read()
                assert c.count(f"--tag {t0} ") == 1 and c.count("--stop_after_epoch 9 ") == 1 and "--text_code_kl_path" not in c
                assert "--hash_target_mode siglip_cos" in c and "--no_gumbel_softmax" in c and "--num_semantic_parts 5" in c and "--free_router anchors" in c
                t = f"td1_{ds}_{arm}_N9_s{s}"; a = f(c).replace(f"--tag {t0} ", f"--tag {t} "); assert a != c
                open(f"{OUT}/{t}.cmd", "w").write(a); n += 1
                if s == 42:
                    sm = a.replace(f"--tag {t} ", f"--tag td1_{ds}_{arm}_smoke5_s42 ").replace("--stop_after_epoch 9 ", "--stop_after_epoch 5 ")
                    open(f"{OUT}/td1_{ds}_{arm}_smoke5_s42.cmd", "w").write(sm); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
