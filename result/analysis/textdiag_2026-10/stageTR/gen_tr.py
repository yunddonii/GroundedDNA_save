"""TR command generator (2026-12-09; PREREGISTRATION_TR.md; derived from stageTK/gen_tk.py). One arm from CURRENT-BU0, built from the BU0 command files of stageLRM
(pinned in stageLRM/PINS_LRM.txt). Every derived command = the BU0 command of the same dataset / seed with only:
  BU0TPR cells : --tag replaced, '--routing_adaptive_topp_full_range' appended (one bare flag; the top-p mask and its window stay)
  smoke        : the Flickr s42 arm command with --tag replaced and --stop_after_epoch 59 -> 1
  replay       : the BU0 Flickr s42 command with --tag replaced (BU0RPLTR) and --stop_after_epoch 59 -> 9 (Gate R2, new flag off)
  gen_tr.py --write   writes cmds/<tag>.cmd (refuses an existing file)
  gen_tr.py --check   regenerates in memory; every file in cmds/ must equal it byte for byte, BU0 sources = their pinned sha, the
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
ARM = "BU0TPR"
ARM_FLAGS = ("--routing_adaptive_topp_full_range",)
# the declared top-p window of each dataset (BU0 command values; unchanged by the arm)
WINDOW = {"coco": ("0.6", "0.95"), "nus": ("0.4", "0.8"), "flickr": ("0.6", "0.95")}
# args.txt keys absent from the BU0 runs (parser keys added after 12-05): value for the replay / for the arm
NEW_KEYS = {"dna_entropy_weight": ("1.0", "1.0"), "text_code_kl_geometry": ("cosine", "cosine"),
            "routing_entropy_adaptive_topk": ("False", "False"), "routing_adaptive_topp_full_range": ("False", "True")}
# shared args.txt keys allowed to differ from BU0 (besides paths / date / tag / stop): value in BU0, value in the arm
ARM_SHARED_CHANGE = {}
REPLAY = STEM["flickr"] + "BU0RPLTR_N9_s42"


def bu0_tag(ds, s):
    return f"{STEM[ds]}BU0_N59_s{s}"


def arm_tag(ds, s):
    return f"{STEM[ds]}{ARM}_N59_s{s}"


def smoke_tag():
    return f"{STEM['flickr']}{ARM}_smoke1_s42"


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
            assert tok.count("--routing_adaptive_topp") == 1, (p, "BU0 must carry the top-p mask")
            assert all(tok.count(k) == 0 for k in ARM_FLAGS), (p, "a TR flag already present")
            assert all(tok.count(k) == 0 for k in ("--no_routing_adaptive_topp", "--routing_adaptive_topp_entropy",
                                                    "--routing_entropy_adaptive_topk")), (p, "BU0 must use the max-probability top-p mask")
            assert (tok[tok.index("--routing_adaptive_topp_min") + 1], tok[tok.index("--routing_adaptive_topp_max") + 1]) == WINDOW[ds], p
            t = list(tok)
            _set(t, "--tag", arm_tag(ds, s))
            t += list(ARM_FLAGS)
            allowed = {"tag"} | {k.lstrip("-") for k in ARM_FLAGS}
            out[arm_tag(ds, s)] = (shlex.join(t), p, allowed)
            if ds == "flickr" and s == 42:
                t2 = list(t)
                _set(t2, "--tag", smoke_tag())
                _set(t2, "--stop_after_epoch", "1")
                out[smoke_tag()] = (shlex.join(t2), p, allowed | {"stop_after_epoch"})
                t3 = list(tok)
                _set(t3, "--tag", REPLAY)
                _set(t3, "--stop_after_epoch", "9")
                out[REPLAY] = (shlex.join(t3), p, {"tag", "stop_after_epoch"})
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
