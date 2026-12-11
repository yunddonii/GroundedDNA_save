"""Addendum DV, arm DV-TV (2026-10-28): the DV commands (cmds_dv V6c1fK64apG0PSDV N44) + the per-slot t<->v contrastive as one extra term:
  --lambda_text_preq_contrastive <lambda_TV> --text_preq_contrastive_skip_global   (tau .07 default)
lambda_TV comes from stageRA/tv_step0.py on the DV N44 s42 final, training rows (rule fixed in addendum DV; `ab_rule.lambda_tv_rule` of the json).
Usage: make_cmds_dvtv.py <tv_step0 train json>  -> cmds_dvtv/ (N44 s42-44 + smoke5 s42)."""
import json, os, sys

V = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV6"; C = f"{V}/cmds_dv"; OUT = f"{V}/cmds_dvtv"


def main():
    j = json.load(open(sys.argv[1]))
    assert j["rows"] == "train" and j["rows_used"] == 640 and j["sum_check_rel_error"] < 1e-4, (j["rows"], j["rows_used"], j["sum_check_rel_error"])
    assert "V6c1fK64apG0PSDV_N44_s42" in j["run"] and j["ckpt"].endswith("/model_state_dict.pth"), j["ckpt"]
    lam = j["ab_rule"]["lambda_tv_rule"]; assert lam and 0 < lam <= 10, lam
    flag = f"--lambda_text_preq_contrastive {lam} --text_preq_contrastive_skip_global"
    os.makedirs(OUT, exist_ok=True); n = 0
    for s in (42, 43, 44):
        t0 = f"td1_coco_V6c1fK64apG0PSDV_N44_s{s}"; c = open(f"{C}/{t0}.cmd").read()
        assert c.count(f"--tag {t0} ") == 1 and "--lambda_text_preq_contrastive" not in c and c.count("\n") <= 1
        c = c.rstrip("\n").replace(f"--tag {t0} ", f"--tag td1_coco_V6c1fK64apG0PSDVTV_N44_s{s} ") + f" {flag}\n"
        open(f"{OUT}/td1_coco_V6c1fK64apG0PSDVTV_N44_s{s}.cmd", "w").write(c); n += 1
        if s == 42:
            sm = c.replace(f"--tag td1_coco_V6c1fK64apG0PSDVTV_N44_s42 ", "--tag td1_coco_V6c1fK64apG0PSDVTV_smoke5_s42 ").replace("--stop_after_epoch 44 ", "--stop_after_epoch 5 ")
            assert "DVTV_smoke5_s42 " in sm and "--stop_after_epoch 5 " in sm
            open(f"{OUT}/td1_coco_V6c1fK64apG0PSDVTV_smoke5_s42.cmd", "w").write(sm); n += 1
    json.dump({"lambda_tv": lam, "source": os.path.abspath(sys.argv[1]), "ratio": j["ab_rule"]}, open(f"{OUT}/LAMBDA_TV.json", "w"), indent=1)
    print(n, "commands in", OUT, "lambda_TV", lam)


if __name__ == "__main__":
    main()
