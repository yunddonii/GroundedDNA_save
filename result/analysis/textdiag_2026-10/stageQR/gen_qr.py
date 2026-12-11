"""QR command generator (2026-12-06; PREREGISTRATION_QR.md). Two one-weight-removal arms from CURRENT-BU0, built from the BU0 command
files of stageLRM (pinned in stageLRM/PINS_LRM.txt). Every derived command = the BU0 command of the same dataset / seed with only:
  BU0QU0 cells : --tag replaced, '--lambda_quant 0.0' appended (BU0 runs with the parser default .05; the flag is absent from them)
  BU0DN0 cells : --tag replaced, '--lambda_dna 0.0' appended   (default .05; removes the whole dna term = entropy + eta x base balance)
  smokes       : the Flickr s42 arm command with --tag replaced and --stop_after_epoch 59 -> 1
  gen_qr.py --write   writes cmds/<tag>.cmd (refuses an existing file)
  gen_qr.py --check   regenerates in memory; every file in cmds/ must equal it byte for byte, BU0 sources = their pinned sha, the
                      token diff vs BU0 must be exactly the allowed one and no flag may repeat. Exit 0 only if all hold."""
import hashlib
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LRM = os.path.join(os.path.dirname(HERE), "stageLRM")
LRM_PINS = os.path.join(LRM, "PINS_LRM.txt")
STEM = {"coco": "td1_coco_V6c1fK64apG0PSLT10W15", "nus": "td1_nus_V6fK64apG0PS", "flickr": "td1_flickr_V6fK64apG0PS"}
SEEDS = (42, 43, 44)
ARMS = {"BU0QU0": "--lambda_quant", "BU0DN0": "--lambda_dna"}
REMOVED_COLS = {"BU0QU0": ["loss_quant"], "BU0DN0": ["loss_dna", "loss_entropy", "loss_base_balance"]}
BASE_VAL = "0.05"     # args.txt value of both weights in every BU0 run (parser default; checked by check_qr against args.txt)
ARM_VAL = "0.0"


def bu0_tag(ds, s):
    return f"{STEM[ds]}BU0_N59_s{s}"


def arm_tag(arm, ds, s):
    return f"{STEM[ds]}{arm}_N59_s{s}"


def smoke_tag(arm):
    return f"{STEM['flickr']}{arm}_smoke1_s42"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pinned():
    d = {}
    for line in open(LRM_PINS):
        h, p = line.rstrip("\n").split("  ", 1)
        d[p] = h
    return d


def _set(tok, key, val):
    i = [j for j, t in enumerate(tok) if t == key]
    assert len(i) == 1, (key, i)
    tok[i[0] + 1] = val


def build():
    pins, out = pinned(), {}
    for ds in STEM:
        for s in SEEDS:
            p = os.path.join(LRM, "cmds", bu0_tag(ds, s) + ".cmd")
            assert pins.get(p) == sha(p), f"BU0 command not its pinned bytes: {p}"
            tok = shlex.split(open(p).read().strip())
            assert tok[tok.index("--tag") + 1] == bu0_tag(ds, s) and tok[tok.index("--stop_after_epoch") + 1] == "59"
            assert tok[tok.index("--random_seed") + 1] == str(s)
            assert tok.count("--lambda_bu") == 1 and tok[tok.index("--lambda_bu") + 1] == "0.0", p
            for arm, key in ARMS.items():
                assert tok.count(key) == 0, (p, key, "already present")
                t = list(tok)
                _set(t, "--tag", arm_tag(arm, ds, s))
                t += [key, ARM_VAL]
                out[arm_tag(arm, ds, s)] = (shlex.join(t), p, {"tag", key})
                if ds == "flickr" and s == 42:
                    t2 = list(t)
                    _set(t2, "--tag", smoke_tag(arm))
                    _set(t2, "--stop_after_epoch", "1")
                    out[smoke_tag(arm)] = (shlex.join(t2), p, {"tag", "stop_after_epoch", key})
    return out


def flags(tok):
    """--key -> value ('' for a bare flag); a repeated key is refused."""
    d, i = {}, 0
    while i < len(tok):
        if tok[i].startswith("--"):
            k = tok[i]
            v = tok[i + 1] if i + 1 < len(tok) and not tok[i + 1].startswith("--") else ""
            assert k not in d, f"repeated {k}"
            d[k] = v
            i += 2 if v != "" else 1
        else:
            i += 1
    return d


def check():
    ok = True
    gen = build()
    files = sorted(f[:-4] for f in os.listdir(os.path.join(HERE, "cmds")) if f.endswith(".cmd"))
    if files != sorted(gen):
        print("cmd set differs:", sorted(set(files) ^ set(gen)))
        ok = False
    for tag, (txt, src, allowed) in gen.items():
        p = os.path.join(HERE, "cmds", tag + ".cmd")
        if not os.path.isfile(p) or open(p).read() != txt + "\n":
            print("differs from the generator:", tag)
            ok = False
            continue
        a, b = flags(shlex.split(txt)[3:]), flags(shlex.split(open(src).read())[3:])
        changed = {k.lstrip("-") for k in set(a) | set(b) if a.get(k) != b.get(k)}
        if changed != {x.lstrip("-") for x in allowed}:
            print("token diff not the allowed one:", tag, sorted(changed))
            ok = False
        if shlex.split(txt)[:4] != shlex.split(open(src).read())[:4]:
            print("entry route differs:", tag)
            ok = False
    print("check", "OK" if ok else "FAILED", len(gen), "commands")
    return 0 if ok else 1


def write():
    os.makedirs(os.path.join(HERE, "cmds"), exist_ok=True)
    for tag, (txt, *_r) in build().items():
        p = os.path.join(HERE, "cmds", tag + ".cmd")
        with open(p, "x") as f:
            f.write(txt + "\n")
    return check()


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        sys.exit(write())
    if sys.argv[1:] == ["--check"]:
        sys.exit(check())
    print(__doc__)
    sys.exit(2)
