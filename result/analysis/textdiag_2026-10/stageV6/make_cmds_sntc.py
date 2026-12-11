"""Addenda SN / TC (2026-10-28): the base commands (cmds_c1f V6c1fK64apG0PS N44) + ONE change each, no new term:
  NEG (V6c1fK64apG0PSNEG): --cibhash_slot_negatives local          (B1: other local slots of every image as extra candidates)
  TC  (V6c1fK64apG0PSTC):  --cibhash_dynamic_tau_space centered    (dynamic tau on per-slot-centred raw caption features)
plus the G1 gate (the unchanged base command, stop after epoch 1) and one 5-epoch smoke per arm (s42).
Usage: make_cmds_sntc.py  -> cmds_sntc/ (N44 s42-44 x 2 arms + 2 smokes + 1 gate)."""
import os, re

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; C = f"{V}/cmds_c1f"; OUT = f"{V}/cmds_sntc"
ARMS = {"NEG": "--cibhash_slot_negatives local", "TC": "--cibhash_dynamic_tau_space centered"}


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for s in (42, 43, 44):
        t0 = f"td1_coco_V6c1fK64apG0PS_N44_s{s}"; c = open(f"{C}/{t0}.cmd").read()
        assert c.count(f"--tag {t0} ") == 1 and c.count("\n") <= 1
        assert "--cibhash_slot_negatives" not in c and "--cibhash_dynamic_tau_space" not in c
        assert c.count("--cibhash_dynamic_tau ") == 1 and "--cibhash_ntxent_source visual_token" in c and "--lambda_cibhash_ntxent 1.5" in c
        assert "--text_embed_transform partial_whiten" in c and "--text_whiten_per_slot" in c
        assert c.count("--routing_key_source packed_residual") == 1 and "--patch_value_source" not in c and "--routing_space" not in c
        assert "--hash_target_mode siglip_cos" in c and "--no_gumbel_softmax" in c and "--num_semantic_parts 5" in c and "--num_codebooks 5" in c
        assert c.count("--stop_after_epoch 44 ") == 1
        if s == 42:
            g1 = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 1 ", c).replace(f"--tag {t0} ", "--tag td1_coco_V6c1fK64apG0PS_gateSN1_s42 ")
            assert "gateSN1" in g1 and "--stop_after_epoch 1 " in g1
            open(f"{OUT}/td1_coco_V6c1fK64apG0PS_gateSN1_s42.cmd", "w").write(g1); n += 1
        for arm, flag in ARMS.items():
            t = f"td1_coco_V6c1fK64apG0PS{arm}_N44_s{s}"
            a = c.rstrip("\n").replace(f"--tag {t0} ", f"--tag {t} ") + f" {flag}\n"
            open(f"{OUT}/{t}.cmd", "w").write(a); n += 1
            if s == 42:
                sm = a.replace(f"--tag {t} ", f"--tag td1_coco_V6c1fK64apG0PS{arm}_smoke5_s42 ").replace("--stop_after_epoch 44 ", "--stop_after_epoch 5 ")
                assert f"{arm}_smoke5_s42 " in sm and "--stop_after_epoch 5 " in sm
                open(f"{OUT}/td1_coco_V6c1fK64apG0PS{arm}_smoke5_s42.cmd", "w").write(sm); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
