"""Checker mutation test on COPIES of the real EK smoke outputs (args.txt / log.csv of both arm smokes). Each mutant must make
check_ek fail on the intended item; the controls must pass. Derived from stageQR/validation/qr_checker_mutants.py.
Usage: ek_checker_mutants.py <workdir>   (workdir must not exist; removed at the end)"""
import csv, importlib.util, os, shutil, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
spec = importlib.util.spec_from_file_location("c", os.path.join(TD, "stageEK", "check_ek.py")); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
work = sys.argv[1]
assert not os.path.exists(work)
ref = c.bu0_dir("flickr", 42)


def evaluate(d, arm):
    try:
        a, _ = c.check_args(os.path.join(d, "args.txt"), os.path.join(ref, "args.txt"), arm, 1)
        eta = float(c.arg_values(os.path.join(d, "args.txt"))["eta_base_balance"])
        l, _ = c.check_log(os.path.join(d, "log.csv"), os.path.join(ref, "log.csv"), arm, 1, eta)
        return all(a.values()) and all(l.values()), [k for k, v in {**a, **l}.items() if not v]
    except Exception as ex:
        return False, [f"exception {type(ex).__name__}"]


def args_line(d, key):
    m = [l for l in open(os.path.join(d, "args.txt")) if l.startswith(key + "-")]
    assert len(m) == 1, (key, len(m))
    return m[0].rstrip("\n")


def set_arg(key, old, new):
    def f(d, arm):
        p = os.path.join(d, "args.txt"); line = args_line(d, key)
        assert line.endswith(old), (key, line)
        s = open(p).read(); t = s.replace(line + "\n", line[:-len(old)] + new + "\n", 1); assert t != s; open(p, "w").write(t)
    return f


def drop_arg(key):
    def f(d, arm):
        p = os.path.join(d, "args.txt"); line = args_line(d, key)
        s = open(p).read(); t = s.replace(line + "\n", "", 1); assert t != s; open(p, "w").write(t)
    return f


def edit_log(fn):
    def f(d, arm):
        p = os.path.join(d, "log.csv")
        rows = list(csv.reader(open(p, newline="")))
        new = fn(rows)
        assert new != rows
        csv.writer(open(p, "w", newline="")).writerows(new)
    return f


def set_cell(col, row, value_fn):
    def g(rows):
        out = [list(r) for r in rows]; i = out[0].index(col); out[1 + row][i] = value_fn(out[1 + row][i]); return out
    return g


def bu0_epoch0(col):
    rows = list(csv.DictReader(open(os.path.join(ref, "log.csv"), newline="")))
    return rows[0][col]


MUTANTS = [
    ("BU0DE0", "entropy weight back to default", set_arg("dna_entropy_weight", "0.0", "1.0")),
    ("BU0TKE", "geometry back to cosine", set_arg("text_code_kl_geometry", "euclidean", "cosine")),
    ("BU0DE0", "the other new key set off-default", set_arg("text_code_kl_geometry", "cosine", "euclidean")),
    ("BU0TKE", "a shared key changed (lambda_quant)", set_arg("lambda_quant", "0.05", "0.06")),
    ("BU0DE0", "a new key missing", drop_arg("dna_entropy_weight")),
    ("BU0TKE", "a log row missing", edit_log(lambda r: r[:-1])),
    ("BU0DE0", "a non-finite train value", edit_log(set_cell("train_loss_quant", 1, lambda v: "nan"))),
    ("BU0DE0", "dna identity broken (train row 0)", edit_log(set_cell("train_loss_dna", 0, lambda v: repr(float(v) + 0.01)))),
    ("BU0DE0", "dna identity broken (val row 1)", edit_log(set_cell("val_loss_dna", 1, lambda v: repr(float(v) * 1.001)))),
    ("BU0TKE", "text_code_kl epoch 0 equal to BU0's", edit_log(set_cell("train_loss_text_code_kl", 0, lambda v: bu0_epoch0("train_loss_text_code_kl")))),
]
os.makedirs(work)
src = {arm: c.run_dirs("flickr", c.G.smoke_tag(arm))[0] for arm in c.G.ARMS}
assert all(len(v) == 1 for v in src.values()), src
res, ok_all = [], True
for arm, (d,) in src.items():
    w = os.path.join(work, "control_" + arm); os.makedirs(w)
    for f in ("args.txt", "log.csv"):
        shutil.copy2(os.path.join(d, f), w)
    good, bad = evaluate(w, arm)
    res.append(("control", arm, good, bad)); ok_all &= good
for i, (arm, name, fn) in enumerate(MUTANTS):
    w = os.path.join(work, f"m{i:02d}"); os.makedirs(w)
    for f in ("args.txt", "log.csv"):
        shutil.copy2(os.path.join(src[arm][0], f), w)
    fn(w, arm)
    good, bad = evaluate(w, arm)
    res.append((name, arm, good, bad)); ok_all &= not good
for name, arm, good, bad in res:
    print(f"{'PASS' if good else 'FAIL'}  {arm}  {name}  {bad[:3]}")
det = sum(1 for n, a, g, b in res if n != "control" and not g)
print(f"controls pass: {all(g for n, a, g, b in res if n == 'control')}; mutants detected {det}/{len(MUTANTS)}")
shutil.rmtree(work)
sys.exit(0 if ok_all else 1)
