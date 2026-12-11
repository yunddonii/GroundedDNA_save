"""Stage V8 round 3 (2026-11-18; PREREGISTRATION_R3.md section 1): an existing arm at seeds 43 and 44. Each cell = the frozen CURRENT
command of that dataset AND seed + the arm's flags from gen_step.ARMS (unchanged), every other token byte-identical. The CURRENT seed-43 / 44
commands must differ from the seed-42 command only in --tag and --random_seed (checked). Smoke = Flickr seed 43, epochs 0-1. Nothing is run here.
Usage: gen_seeds.py ARM   -> cmds/<tag>.cmd (refuses to overwrite a command file with different content)."""
import hashlib, os, shlex, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gen_step as G

SEEDS = (43, 44)
ALLOWED = {"RLA"}                                     # arms pre-registered for seeds 43 / 44 (PREREGISTRATION_R3.md)
SHA = {("coco", 43): "df80079c", ("coco", 44): "911d22e1", ("nus", 43): "647b4434", ("nus", 44): "20e3631b",
       ("flickr", 43): "dd0971f9", ("flickr", 44): "bd52117c"}
SMOKE_SEED = 43


def src_path(ds, s):
    p, _, _ = G.SRC[ds]
    return os.path.join(G.V6, p.replace("_s42.cmd", f"_s{s}.cmd"))


def tag(ds, arm, s):
    return G.SRC[ds][2].format(a=arm).replace("_s42", f"_s{s}")


def smoke_tag(arm):
    return f"td1_flickr_V6fK64apG0PS{arm}R3SMK_s{SMOKE_SEED}"


def load(ds, s):
    """CURRENT tokens of dataset ds at seed s, checked against its digest and against the seed-42 command (only --tag and --random_seed differ)."""
    f = src_path(ds, s)
    assert hashlib.sha256(open(f, "rb").read()).hexdigest().startswith(SHA[(ds, s)]), f
    tok = shlex.split(open(f).read().strip()); ref, tmpl = G.load(ds)
    assert len(tok) == len(ref) and tok[:2] == ["python", "train_siglip2.py"], f
    diff = [i for i, (x, y) in enumerate(zip(tok, ref)) if x != y]
    want = {tok.index("--tag") + 1, tok.index("--random_seed") + 1}
    assert set(diff) == want and tok[tok.index("--random_seed") + 1] == str(s) and tok[tok.index("--tag") + 1] == tmpl.format(a="").replace("_s42", f"_s{s}"), (f, diff)
    return tok


def extra(arm, ds):
    return G.ARMS[arm][ds] if isinstance(G.ARMS[arm], dict) else G.ARMS[arm]


def main(arm):
    assert arm in ALLOWED, f"{arm} is not pre-registered for seeds 43 / 44"
    os.makedirs(G.OUT, exist_ok=True); written = []
    for ds in G.SRC:
        for s in SEEDS:
            tok = load(ds, s); ex = extra(arm, ds)
            assert {x for x in ex if x.startswith("--") and x in tok} == G.OVERRIDES.get(arm, set()), (ds, s)
            jobs = [(tag(ds, arm, s), None)] + ([(smoke_tag(arm), G.SMOKE_STOP)] if ds == "flickr" and s == SMOKE_SEED else [])
            for t, stop in jobs:
                c = G.build(tok, t, ex, stop) + "\n"; p = os.path.join(G.OUT, t + ".cmd")
                assert not os.path.exists(p) or open(p).read() == c, f"{p} exists with different content"
                open(p, "w").write(c); written.append((ds, s, t, stop))
    for ds, s, t, stop in written:                   # re-read: differs from CURRENT seed s only by prefix, tag, stop (smoke) and the arm flags
        src = load(ds, s); got = shlex.split(open(os.path.join(G.OUT, t + ".cmd")).read())
        assert got[:5] == ["python", G.ENTRY, "--route", G.ROUTE, "--"], t
        body = got[5:]; n = len(src) - 1; a, b = body[:n], src[1:]
        diff = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
        allowed = {b.index("--tag") + 1} | ({b.index("--stop_after_epoch") + 1} if stop is not None else set())
        assert len(a) == len(b) and all(i in allowed for i, _, _ in diff) and body[n:] == extra(arm, ds) and b[b.index("--random_seed") + 1] == str(s), (t, diff)
        print(f"{t}: diffs {[(x, y) for _, x, y in diff]} + {body[n:]}")
    print(f"{len(written)} command files")


if __name__ == "__main__":
    assert len(sys.argv) == 2, "usage: gen_seeds.py ARM"
    main(sys.argv[1])
