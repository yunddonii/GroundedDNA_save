"""Addendum X (2026-10-22): MS-COCO with the chosen C1 slot 2 on the FILLED cache (mscoco_clip_tokens_s1_v6c1f, has_text 10,000 / 10,000), adopted v6
recipe. Commands = the addendum-P COCO commands (N44, N39, permutation N44) through make_cmds_coco_v6.swap(..., "c1") and then the v6c1 -> v6c1f cache:
  V6c1fK64apG0PS_N44 / _N39 and V6c1fK64apG0PSP_N44 (--text_slot_permutation 1,2,3,0), seeds 42-44 (9 cells);
  smokes: the COCO text-OFF smoke on the v6c1f cache (must equal td1_coco_S2cK64G0OFF_N44_s42 epochs 0-1) and a C1 5-epoch ON smoke.
"""
import os, re, sys

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; PD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePD"
OUT = f"{V}/cmds_c1f"
sys.path.insert(0, V)
import make_cmds_coco_v6 as M  # noqa: E402


def to_f(c):
    c = c.replace("mscoco_clip_tokens_s1_v6c1/", "mscoco_clip_tokens_s1_v6c1f/").replace("mscoco_clip_tokens_s1_v6c1 ", "mscoco_clip_tokens_s1_v6c1f ")
    c = c.replace("/text_whiten_v6c1_perSlot_optTrain.npz", "/text_whiten_v6c1f_perSlot_optTrain.npz").replace("/text_whiten_v6c1_optTrain_localOnly.npz", "/text_whiten_v6c1f_optTrain_localOnly.npz")
    assert "mscoco_clip_tokens_s1_v6c1/" not in c and "mscoco_clip_tokens_s1_v6c1 " not in c and "text_whiten_v6c1_" not in c
    for p in re.findall(r"/home/yschoi/gdna_cache_dense/\S+", c):
        assert os.path.exists(p), p
    return c


def main():
    os.makedirs(OUT, exist_ok=True); n = 0
    for s in (42, 43, 44):
        for src_tag, new_tag in ((f"S2listK64apG0_N44_s{s}", f"V6c1fK64apG0PS_N44_s{s}"), (f"S2listK64apG0_N39_s{s}", f"V6c1fK64apG0PS_N39_s{s}"),
                                 (f"S2listK64apG0P_N44_s{s}", f"V6c1fK64apG0PSP_N44_s{s}")):
            c = to_f(M.swap(open(f"{PD}/cmds_p_coco/td1_coco_{src_tag}.cmd").read(), "c1", check=False))
            c = c.replace(f"--tag td1_coco_{src_tag} ", f"--tag td1_coco_{new_tag} "); assert f"--tag td1_coco_{new_tag} " in c
            if "P_N44" in new_tag:
                assert re.search(r"--text_slot_permutation 1,2,3,0(\s|$)", c)
            open(f"{OUT}/td1_coco_{new_tag}.cmd", "w").write(c); n += 1
    off = to_f(M.swap(open(f"{PD}/cmds_p_smoke/td1_coco_S2listK64G0OFF_smoke_s42.cmd").read(), "c1", on=False, check=False))
    off = off.replace("--tag td1_coco_S2listK64G0OFF_smoke_s42 ", "--tag td1_coco_V6c1fK64G0OFF_smoke_s42 "); assert "V6c1fK64G0OFF_smoke" in off
    open(f"{OUT}/td1_coco_V6c1fK64G0OFF_smoke_s42.cmd", "w").write(off); n += 1
    on = open(f"{OUT}/td1_coco_V6c1fK64apG0PS_N44_s42.cmd").read()
    on = re.sub(r"--stop_after_epoch \d+ ", "--stop_after_epoch 5 ", on).replace("V6c1fK64apG0PS_N44_s42", "V6c1fK64apG0PS_smoke5_s42")
    assert "--stop_after_epoch 5 " in on; open(f"{OUT}/td1_coco_V6c1fK64apG0PS_smoke5_s42.cmd", "w").write(on); n += 1
    print(n, "commands in", OUT)


if __name__ == "__main__":
    main()
