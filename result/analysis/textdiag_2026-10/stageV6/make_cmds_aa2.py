"""Addendum AA2 (2026-10-26): the addendum-AA commands (cmds_ab, V6c1fK64apG0PSA N44, --routing_space clip_dense) with the epsilon schedule changed:
  V6c1fK64apG0PSAe15: --sinkhorn_epsilon_init 0.15 --sinkhorn_epsilon_final 0.015
  V6c1fK64apG0PSAe10: --sinkhorn_epsilon_init 0.1  --sinkhorn_epsilon_final 0.01
seeds 42-44 (6 cells)."""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; C = f"{V}/cmds_ab"; OUT = f"{V}/cmds_aa2"
ARMS = {"V6c1fK64apG0PSAe15": ("0.15", "0.015"), "V6c1fK64apG0PSAe10": ("0.1", "0.01")}


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for arm, (ei, ef) in ARMS.items():
        for s in (42, 43, 44):
            t = f"td1_coco_V6c1fK64apG0PSA_N44_s{s}"; c = open(f"{C}/{t}.cmd").read()
            assert c.count("--sinkhorn_epsilon_init 1.0 ") == 1 and c.count("--sinkhorn_epsilon_final 0.1 ") == 1 and "--routing_space clip_dense" in c
            c = c.replace("--sinkhorn_epsilon_init 1.0 ", f"--sinkhorn_epsilon_init {ei} ").replace("--sinkhorn_epsilon_final 0.1 ", f"--sinkhorn_epsilon_final {ef} ")
            c = c.replace(f"--tag {t} ", f"--tag td1_coco_{arm}_N44_s{s} ")
            assert f"{arm}_N44_s{s} " in c and f"--sinkhorn_epsilon_final {ef} " in c
            open(f"{OUT}/td1_coco_{arm}_N44_s{s}.cmd", "w").write(c); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
