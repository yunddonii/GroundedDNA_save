"""TE command generator (2026-12-12; PREREGISTRATION_TE.md; derived from stageTF/gen_tf.py, diff kept in gen_te_vs_tf.diff). Four arms
from CURRENT-BU0, built from the BU0 command files of stageLRM (pinned in stageLRM/PINS_LRM.txt). Every derived command = the BU0 command
of the same dataset / seed with only:
  BU0TEAD / BU0TEAU / BU0TEBD / BU0TEBU cells : --tag replaced; ONE end of the window replaced (a = --routing_adaptive_topp_min down / up
                          .05, or b = --routing_adaptive_topp_max down / up .05; COCO / Flickr b-up is .99 because the mask needs
                          tau_max < 1); the other end stays BU0's. No flag is added or removed: the TR full-range flag stays absent,
                          entropy signal off, text_code_kl cosine.
  smoke (one per arm)   : the Flickr s42 arm command with --tag replaced and --stop_after_epoch 59 -> 1
  gen_te.py --write   writes cmds/<tag>.cmd (refuses an existing file)
  gen_te.py --check   regenerates in memory; every file in cmds/ must equal it byte for byte, BU0 sources = their pinned sha, the token
                      diff vs BU0 must be exactly the allowed one (tag + the arm's ONE window end), no flag may repeat, every arm window
                      has 0 < min <= max < 1 and differs from BU0 in exactly one end.
                      Exit 0 only if all hold."""
import hashlib
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LRM = os.path.join(os.path.dirname(HERE), "stageLRM")
LRM_PINS = os.path.join(LRM, "PINS_LRM.txt")
STEM = {"coco": "td1_coco_V6c1fK64apG0PSLT10W15", "nus": "td1_nus_V6fK64apG0PS", "flickr": "td1_flickr_V6fK64apG0PS"}
SEEDS = (42, 43, 44)
ARMS = ("BU0TEAD", "BU0TEAU", "BU0TEBD", "BU0TEBU")
# the top-p window of each dataset in the BU0 command, and the window of each arm (fixed in PREREGISTRATION_TE.md before any run)
WINDOW = {"coco": ("0.6", "0.95"), "nus": ("0.4", "0.8"), "flickr": ("0.6", "0.95")}
ARM_WINDOW = {"BU0TEAD": {"coco": ("0.55", "0.95"), "nus": ("0.35", "0.8"), "flickr": ("0.55", "0.95")},
              "BU0TEAU": {"coco": ("0.65", "0.95"), "nus": ("0.45", "0.8"), "flickr": ("0.65", "0.95")},
              "BU0TEBD": {"coco": ("0.6", "0.9"), "nus": ("0.4", "0.75"), "flickr": ("0.6", "0.9")},
              "BU0TEBU": {"coco": ("0.6", "0.99"), "nus": ("0.4", "0.85"), "flickr": ("0.6", "0.99")}}
# which end each arm moves (the other end must equal BU0's)
ARM_END = {"BU0TEAD": "min", "BU0TEAU": "min", "BU0TEBD": "max", "BU0TEBU": "max"}
# args.txt keys absent from the BU0 runs (parser keys added after 12-05): value for the arm (same as stage TW)
NEW_KEYS = {"dna_entropy_weight": ("1.0", "1.0"), "text_code_kl_geometry": ("cosine", "cosine"),
            "routing_entropy_adaptive_topk": ("False", "False"), "routing_adaptive_topp_full_range": ("False", "False")}


def arm_shared_change(arm, ds):
    """shared args.txt keys allowed to differ from BU0 (besides paths / date / tag / stop): key -> (value in BU0, value in the arm).
    Only the arm's ONE moved end."""
    i = 0 if ARM_END[arm] == "min" else 1
    return {f"routing_adaptive_topp_{ARM_END[arm]}": (WINDOW[ds][i], ARM_WINDOW[arm][ds][i])}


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


def window_ok(w):
    lo, hi = float(w[0]), float(w[1])
    return 0.0 < lo <= hi < 1.0


def one_end(arm, ds):
    """True iff the arm window differs from BU0's in exactly its declared end."""
    w, b = ARM_WINDOW[arm][ds], WINDOW[ds]
    diff = tuple(float(w[i]) != float(b[i]) for i in (0, 1))
    return diff == ((True, False) if ARM_END[arm] == "min" else (False, True))


def build():
    pins, out = pinned(), {}
    for arm in ARMS:
        for ds in STEM:
            assert window_ok(ARM_WINDOW[arm][ds]), (arm, ds, "the mask needs 0 < min <= max < 1")
            assert one_end(arm, ds), (arm, ds, "an arm moves exactly its declared end")
    for ds in STEM:
        for s in SEEDS:
            p = os.path.join(LRM, "cmds", bu0_tag(ds, s) + ".cmd")
            assert pins.get(p) == sha(p), f"BU0 command not its pinned bytes: {p}"
            tok = shlex.split(open(p).read().strip())
            assert tok[tok.index("--tag") + 1] == bu0_tag(ds, s) and tok[tok.index("--stop_after_epoch") + 1] == "59"
            assert tok[tok.index("--random_seed") + 1] == str(s)
            assert tok.count("--lambda_bu") == 1 and tok[tok.index("--lambda_bu") + 1] == "0.0", p
            assert tok.count("--routing_adaptive_topp") == 1, (p, "BU0 must carry the top-p mask")
            assert all(tok.count(k) == 0 for k in ("--no_routing_adaptive_topp", "--routing_adaptive_topp_entropy",
                                                    "--routing_entropy_adaptive_topk", "--routing_adaptive_topp_full_range")), \
                (p, "BU0 must use the max-probability top-p mask without the TR flag")
            assert tok.count("--routing_adaptive_topp_min") == 1 and tok.count("--routing_adaptive_topp_max") == 1, p
            assert (tok[tok.index("--routing_adaptive_topp_min") + 1], tok[tok.index("--routing_adaptive_topp_max") + 1]) == WINDOW[ds], p
            for arm in ARMS:
                t = list(tok)
                _set(t, "--tag", arm_tag(arm, ds, s))
                _set(t, "--routing_adaptive_topp_min", ARM_WINDOW[arm][ds][0])
                _set(t, "--routing_adaptive_topp_max", ARM_WINDOW[arm][ds][1])
                allowed = {"tag", f"routing_adaptive_topp_{ARM_END[arm]}"}
                out[arm_tag(arm, ds, s)] = (shlex.join(t), p, allowed)
                if ds == "flickr" and s == 42:
                    t2 = list(t)
                    _set(t2, "--tag", smoke_tag(arm))
                    _set(t2, "--stop_after_epoch", "1")
                    out[smoke_tag(arm)] = (shlex.join(t2), p, allowed | {"stop_after_epoch"})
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
        if not window_ok((a["--routing_adaptive_topp_min"], a["--routing_adaptive_topp_max"])):
            print("window would switch the mask off:", tag)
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
