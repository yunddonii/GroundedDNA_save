"""Addendum DV (2026-10-28): dense slot values on the v6 COCO recipe.
  V6c1fK64apG0PSDV     = base (cmds_c1f V6c1fK64apG0PS N44) with --routing_key_source packed_dense + --patch_value_source dense
  V6c1fK64apG0PSAe15DV = AA2-015 (cmds_aa2 V6c1fK64apG0PSAe15 N44) + --patch_value_source dense
seeds 42-44 (6 cells) + one 5-epoch smoke per arm (s42; the N44 command with --stop_after_epoch 5, as the base smoke).
The DV-TV commands are written later (their lambda is measured on the DV s42 final)."""
import os

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; OUT = f"{V}/cmds_dv"
SRC = {"V6c1fK64apG0PSDV": (f"{V}/cmds_c1f", "V6c1fK64apG0PS"), "V6c1fK64apG0PSAe15DV": (f"{V}/cmds_aa2", "V6c1fK64apG0PSAe15")}


def make(arm, c):
    if arm == "V6c1fK64apG0PSDV":
        assert c.count("--routing_key_source packed_residual") == 1 and "--routing_space" not in c
        c = c.replace("--routing_key_source packed_residual", "--routing_key_source packed_dense")
    else:
        assert "--routing_space clip_dense" in c and "--sinkhorn_epsilon_final 0.015 " in c and "--sinkhorn_epsilon_init 0.15 " in c
    assert "--patch_value_source" not in c and c.count("\n") <= 1
    return c.rstrip("\n") + " --patch_value_source dense\n"


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for arm, (cdir, src) in SRC.items():
        for s in (42, 43, 44):
            t0 = f"td1_coco_{src}_N44_s{s}"; c = open(f"{cdir}/{t0}.cmd").read()
            assert c.count(f"--tag {t0} ") == 1 and c.count("--stop_after_epoch 44 ") == 1 and "--hash_target_mode siglip_cos" in c
            assert "--no_gumbel_softmax" in c and "--num_semantic_parts 5" in c and "--num_codebooks 5" in c
            c = make(arm, c).replace(f"--tag {t0} ", f"--tag td1_coco_{arm}_N44_s{s} ")
            open(f"{OUT}/td1_coco_{arm}_N44_s{s}.cmd", "w").write(c); n += 1
            if s == 42:
                sm = c.replace(f"--tag td1_coco_{arm}_N44_s42 ", f"--tag td1_coco_{arm}_smoke5_s42 ").replace("--stop_after_epoch 44 ", "--stop_after_epoch 5 ")
                assert f"{arm}_smoke5_s42 " in sm and "--stop_after_epoch 5 " in sm
                open(f"{OUT}/td1_coco_{arm}_smoke5_s42.cmd", "w").write(sm); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
