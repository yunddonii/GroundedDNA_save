"""Checker mutation test on COPIES of the real CJ smoke output (args.txt / log.csv). Each mutant must make check_cj fail; control must pass.
Usage: cj_checker_mutants.py <smoke_run_dir> <workdir>"""
import importlib.util, os, shutil, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
spec = importlib.util.spec_from_file_location("c", os.path.join(TD, "stageCJ", "check_cj.py")); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
run, work = sys.argv[1], sys.argv[2]
assert not os.path.exists(work)
ref = c.bu0_dir("flickr", 42)


def evaluate(d):
    try:
        a, _ = c.check_args(os.path.join(d, "args.txt"), os.path.join(ref, "args.txt"), "flickr", c.G.ARM_VAL["flickr"], 1)
        l = c.check_log(os.path.join(d, "log.csv"), os.path.join(ref, "log.csv"), 1)
        return all(a.values()) and all(l.values()), [k for k, v in {**a, **l}.items() if not v]
    except Exception as ex:
        return False, [f"exception {type(ex).__name__}"]


def edit(p, old, new):
    s = open(p).read()
    assert old in s, (p, old)
    t = s.replace(old, new, 1)
    assert t != s
    with open(p, "w") as f:
        f.write(t)
    assert open(p).read() == t


def args_line(d, key):
    return [l for l in open(os.path.join(d, "args.txt")) if l.startswith(key + "-")][0].rstrip("\n")


MUT = {
    "control": lambda d: None,
    "lambda_codon_joint .02 (BU0 value)": lambda d: edit(os.path.join(d, "args.txt"), args_line(d, "lambda_codon_joint"),
                                                         args_line(d, "lambda_codon_joint").replace("0.03", "0.02")),
    "lambda_dna changed": lambda d: edit(os.path.join(d, "args.txt"), args_line(d, "lambda_dna"), args_line(d, "lambda_dna").replace("0.05", "0.06")),
    "lambda_bu .02": lambda d: edit(os.path.join(d, "args.txt"), args_line(d, "lambda_bu"), args_line(d, "lambda_bu").replace("0.0", "0.02")),
    "extra key": lambda d: open(os.path.join(d, "args.txt"), "a").write("zz_extra_key-------1\n"),
    "log row 1 removed": lambda d: edit(os.path.join(d, "log.csv"), open(os.path.join(d, "log.csv")).read().splitlines(True)[2], ""),
    "train value non-finite": None,
    "args.txt missing": lambda d: os.remove(os.path.join(d, "args.txt")),
}


def nonfinite(d):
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


MUT["train value non-finite"] = nonfinite
os.makedirs(work)
res = {}
for name, fn in MUT.items():
    d = os.path.join(work, name.replace(" ", "_").replace("/", "_"))
    os.makedirs(d)
    for f in ("args.txt", "log.csv"):
        shutil.copy2(os.path.join(run, f), d)
    fn(d)
    good, bad = evaluate(d)
    expect = name == "control"
    res[name] = (good == expect)
    print(f"{'OK ' if good == expect else 'BAD'} {name}: pass={good} failed={bad[:3]}")
n = sum(res.values())
print(f"{n}/{len(res)} as expected (control pass + {len(res) - 1} mutants fail)")
shutil.rmtree(work)
sys.exit(0 if n == len(res) else 1)
