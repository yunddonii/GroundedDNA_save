"""(2026-11-30 user order item 2b "VB2D0 COCO seed 43/44 재현") commands of the VB2D0 / FZ COCO seed replication, long-length form.
Source = the seed-42 COCO commands that ran on 11-27 (VB2D0, d0/cmds, pinned in d0/PINS_BB_VB2D0_v3.txt) and 11-25 (FZ, stageBB/cmds,
pinned in stageBB/PINS_BB_FZ.txt). New command = source with exactly three tokens replaced:
  --tag            arm token VB2D0 -> VB2D0L / FZ -> FZL, N44 -> N59, _s42 -> _s<seed>
  --random_seed    42 -> seed       (stageTCX CPDXB s42/s43/s44 commands differ in exactly these two tokens: same seed rule)
  --stop_after_epoch 44 -> 59        (standing order 11-28: long endpoint e059; -e 60, lr horizon 60, Sinkhorn horizon 45 unchanged)
Seeds 42, 43, 44 for both arms. The seed-42 runs are the nesting gate: log.csv rows 0..44 and epoch_ckpt/e004..e044 must equal the
11-27 / 11-25 runs bit for bit. Usage: gen_s4344.py [--check]"""
import hashlib, os, shlex, sys
BB = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB"
OUT = os.path.join(BB, "s4344", "cmds")
SRC = {"VB2D0": (os.path.join(BB, "d0/cmds/td1_coco_V6c1fK64apG0PSLT10W15VB2D0_N44_s42.cmd"), os.path.join(BB, "d0/PINS_BB_VB2D0_v3.txt")),
       "FZ": (os.path.join(BB, "cmds/td1_coco_V6c1fK64apG0PSLT10W15FZ_N44_s42.cmd"), os.path.join(BB, "PINS_BB_FZ.txt"))}
SEEDS = (42, 43, 44)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pinned_sha(cmd, pins):
    for line in open(pins):
        h, p = line.split(None, 1)
        if os.path.basename(p.strip()) == os.path.basename(cmd):
            return h
    raise SystemExit(f"{cmd} not in {pins}")


def build(arm, seed):
    cmd, pins = SRC[arm]
    assert sha(cmd) == pinned_sha(cmd, pins), f"{cmd} differs from {pins}"
    t = shlex.split(open(cmd).read().strip())
    i = t.index("--tag"); old = t[i + 1]
    assert old.count(arm + "_N44_s42") == 1, old
    t[i + 1] = old.replace(arm + "_N44_s42", f"{arm}L_N59_s{seed}")
    j = t.index("--random_seed"); assert t[j + 1] == "42"; t[j + 1] = str(seed)
    k = t.index("--stop_after_epoch"); assert t[k + 1] == "44"; t[k + 1] = "59"
    assert t[t.index("--epoch") + 1] == "60" and t[t.index("--lr_schedule_horizon") + 1] == "60" and t[t.index("--sinkhorn_schedule_horizon") + 1] == "45"
    src = shlex.split(open(cmd).read().strip())
    diff = [n for n, (a, b) in enumerate(zip(src, t)) if a != b]
    assert len(src) == len(t) and diff == sorted([i + 1, j + 1, k + 1]) if seed != 42 else diff == sorted([i + 1, k + 1]), (arm, seed, diff)
    return t[i + 1], " ".join(t) + "\n"


def main(argv):
    os.makedirs(OUT, exist_ok=True); bad = 0
    for arm in SRC:
        for s in SEEDS:
            tag, c = build(arm, s); p = os.path.join(OUT, tag + ".cmd")
            if argv[1:] == ["--check"]:
                ok = os.path.isfile(p) and open(p).read() == c; bad += not ok; print(f"[{'PASS' if ok else 'FAIL'}] {tag}")
                continue
            if os.path.exists(p) and open(p).read() != c:
                print(f"{p} exists with different content"); return 1
            open(p, "w").write(c); print(f"{tag}  sha {sha(p)[:12]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
