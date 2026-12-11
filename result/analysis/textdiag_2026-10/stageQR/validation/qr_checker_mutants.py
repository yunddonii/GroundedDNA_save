"""Checker mutation test on COPIES of the real QR smoke outputs (args.txt / log.csv of both arm smokes). Each mutant must make
check_qr fail; the control must pass. Usage: qr_checker_mutants.py <workdir>  (workdir must not exist; removed at the end)"""
import csv, importlib.util, io, os, shutil, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
spec = importlib.util.spec_from_file_location("c", os.path.join(TD, "stageQR", "check_qr.py")); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
work = sys.argv[1]
assert not os.path.exists(work)
ref = c.bu0_dir("flickr", 42)
OTHER = {"BU0QU0": "lambda_dna", "BU0DN0": "lambda_quant"}


def evaluate(d, arm):
    try:
        a, _ = c.check_args(os.path.join(d, "args.txt"), os.path.join(ref, "args.txt"), arm, 1)
        l = c.check_log(os.path.join(d, "log.csv"), os.path.join(ref, "log.csv"), arm, 1)
        return all(a.values()) and all(l.values()), [k for k, v in {**a, **l}.items() if not v]
    except Exception as ex:
        return False, [f"exception {type(ex).__name__}"]


def edit(p, old, new):
    s = open(p).read()
    assert old in s, (p, old)
    t = s.replace(old, new, 1)
    assert t != s
    open(p, "w").write(t)
    assert open(p).read() == t


def args_line(d, key):
    return [l for l in open(os.path.join(d, "args.txt")) if l.startswith(key + "-")][0].rstrip("\n")


def set_arg(key, old, new):
    return lambda d, arm: edit(os.path.join(d, "args.txt"), args_line(d, key), args_line(d, key)[:-len(old)] + new) \
        if args_line(d, key).endswith(old) else (_ for _ in ()).throw(AssertionError((key, args_line(d, key))))


def keep_removed_column(d, arm):
    p = os.path.join(d, "log.csv")
    rows = list(csv.reader(open(p, newline="")))
    href = next(csv.reader(open(os.path.join(ref, "log.csv"), newline="")))
    col = "train_" + c.G.REMOVED_COLS[arm][0]
    assert col not in rows[0]
    i = href.index(col)
    rows[0].insert(i, col)
    for r in rows[1:]:
        r.insert(i, "0.0")
    buf = io.StringIO(); csv.writer(buf, lineterminator="\n").writerows(rows); open(p, "w").write(buf.getvalue())
    assert col in next(csv.reader(open(p, newline="")))


def nonfinite(d, arm):
    p = os.path.join(d, "log.csv")
    lines = open(p).read().splitlines(True)
    h = lines[0].rstrip("\n").split(",")
    i = h.index("train_loss_codon_joint")
    r = lines[1].rstrip("\n").split(",")
    assert r[i] != "nan"
    r[i] = "nan"
    lines[1] = ",".join(r) + "\n"
    open(p, "w").write("".join(lines))
    assert open(p).read().splitlines()[1].split(",")[i] == "nan"


MUT = {
    "control": lambda d, arm: None,
    "arm weight back to 0.05": lambda d, arm: set_arg(c.G.ARMS[arm].lstrip("-"), "0.0", "0.05")(d, arm),
    "other weight changed": lambda d, arm: set_arg(OTHER[arm], "0.05", "0.06")(d, arm),
    "lambda_bu .02": lambda d, arm: set_arg("lambda_bu", "0.0", "0.02")(d, arm),
    "extra key": lambda d, arm: open(os.path.join(d, "args.txt"), "a").write("zz_extra_key-------1\n"),
    "removed column kept": keep_removed_column,
    "log row 1 removed": lambda d, arm: edit(os.path.join(d, "log.csv"), open(os.path.join(d, "log.csv")).read().splitlines(True)[2], ""),
    "train value non-finite": nonfinite,
    "args.txt missing": lambda d, arm: os.remove(os.path.join(d, "args.txt")),
}
os.makedirs(work)
res = {}
for arm in sorted(c.G.ARMS):
    m, w = c.run_dirs("flickr", c.G.smoke_tag(arm))
    assert len(m) == 1 and not w
    for name, fn in MUT.items():
        d = os.path.join(work, arm, name.replace(" ", "_").replace("/", "_"))
        os.makedirs(d)
        for f in ("args.txt", "log.csv"):
            shutil.copy2(os.path.join(m[0], f), d)
        fn(d, arm)
        good, bad = evaluate(d, arm)
        expect = name == "control"
        res[(arm, name)] = (good == expect)
        print(f"{'OK ' if good == expect else 'BAD'} {arm} {name}: pass={good} failed={bad[:3]}")
n = sum(res.values())
print(f"{n}/{len(res)} as expected (2 controls pass + {len(res) - 2} mutants fail)")
shutil.rmtree(work)
sys.exit(0 if n == len(res) else 1)
