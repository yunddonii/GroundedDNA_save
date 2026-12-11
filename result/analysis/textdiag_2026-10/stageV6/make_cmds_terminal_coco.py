"""Terminal evaluation r1 (2026-11-02; terminal_evaluation_plan_20261102.txt r1 after review_terminal_plan_20261102.txt): full-train refit commands
for the COCO working recipe (ON = V6c1fK64apG0PSLT10W15 N44) and its canonical system control (OFF = S2cK64G0OFFW15 N44), seeds 42-44, plus one
1-epoch refit smoke per arm (s42). Neutral builder: the refit transform of make_cmds_refit_off.refit() (tag +RF, " --eval " removed,
--selection_mode select -> refit, --val_split_ratio 0.1 -> 0.0, + --final_epoch_eval) WITHOUT its OFF-only assert; the text arm is checked
per arm (ON: no --disable_text_supervision; OFF: present) and nothing is added to make an arm pass. Command check: undoing exactly the allowed
replacements must give the source command byte for byte. Writes commands only; runs nothing."""
import hashlib, os, sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; OUT = f"{TD}/stageV6/cmds_terminal_coco"
ARMS = [("on", "V6c1fK64apG0PSLT10W15", f"{TD}/stageV6/cmds_lam", False), ("off", "S2cK64G0OFFW15", f"{TD}/stageV6/cmds_ctlw", True)]
COMMON = ("--hash_target_mode siglip_cos ", "--no_gumbel_softmax", "--num_semantic_parts 5", "--num_codebooks 5", "--lambda_wasserstein 0.15 ",
          "--stop_after_epoch 44 ")


def refit(c, t0, t, text_off):
    assert c.count(f"--tag {t0} ") == 1 and c.count(" --eval ") == 1 and c.count("--selection_mode select ") == 1 and c.count("--val_split_ratio 0.1 ") == 1
    assert "--final_epoch_eval" not in c and all(x in c for x in COMMON), "common recipe flags"
    assert ("--disable_text_supervision" in c) == text_off, "text arm"
    a = (c.rstrip("\n").replace(f"--tag {t0} ", f"--tag {t} ").replace(" --eval ", " ").replace("--selection_mode select ", "--selection_mode refit ")
         .replace("--val_split_ratio 0.1 ", "--val_split_ratio 0.0 ") + " --final_epoch_eval\n")
    back = (a.rstrip("\n")[: -len(" --final_epoch_eval")].replace(f"--tag {t} ", f"--tag {t0} ").replace("--selection_mode refit ", "--selection_mode select ")
            .replace("--val_split_ratio 0.0 ", "--val_split_ratio 0.1 "))
    i = c.index(" --eval "); back = back[:i] + " --eval " + back[i + 1:]
    assert back == c.rstrip("\n"), "only the allowed refit replacements may differ"
    assert ("--disable_text_supervision" in a) == text_off
    return a


def main():
    os.makedirs(OUT, exist_ok=True); rows = []
    for arm, name, src, off in ARMS:
        for s in (42, 43, 44):
            t0 = f"td1_coco_{name}_N44_s{s}"; t = f"td1_coco_{name}RF_N44_s{s}"; p = f"{src}/{t0}.cmd"; c = open(p).read()
            a = refit(c, t0, t, off); open(f"{OUT}/{t}.cmd", "w").write(a)
            rows.append((t, hashlib.sha256(c.encode()).hexdigest()[:16], hashlib.sha256(a.encode()).hexdigest()[:16]))
            if s == 42:
                sm = a.replace(f"--tag {t} ", f"--tag td1_coco_{name}RF_smoke1_s42 ").replace("--stop_after_epoch 44 ", "--stop_after_epoch 1 ")
                assert sm.count("--stop_after_epoch 1 ") == 1; open(f"{OUT}/td1_coco_{name}RF_smoke1_s42.cmd", "w").write(sm)
                rows.append((f"td1_coco_{name}RF_smoke1_s42", "-", hashlib.sha256(sm.encode()).hexdigest()[:16]))
    with open(f"{OUT}/MANIFEST.txt", "w") as f:
        f.write("# command  source_sha256[:16]  written_sha256[:16]\n" + "".join(f"{a} {b} {c}\n" for a, b, c in rows))
    print(len(rows), "commands in", OUT); return 0


if __name__ == "__main__":
    sys.exit(main())
