"""Checker mutation test on COPIES of the real TR smoke outputs (args.txt / log.csv of the BU0TPR smoke and of the BU0RPLTR replay).
Each mutant declares, before it is run, the checker item it must fail (a substring of the failed item name); it counts as detected
only if evaluation completes and that item is among the failed ones. The two controls must pass. Derived from
stageTK/validation/tk_checker_mutants.py. Usage: tr_checker_mutants.py <workdir>   (workdir must not exist; removed at the end)"""
import csv, importlib.util, os, shutil, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
spec = importlib.util.spec_from_file_location("c", os.path.join(TD, "stageTR", "check_tr.py")); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
work = sys.argv[1]
assert not os.path.exists(work)
ref = c.bu0_dir("flickr", 42)
STOP = {True: 1, False: 9}


def evaluate(d, is_arm):
    try:
        a, _ = c.check_args(os.path.join(d, "args.txt"), os.path.join(ref, "args.txt"), is_arm, STOP[is_arm])
        l, _ = c.check_log(os.path.join(d, "log.csv"), os.path.join(ref, "log.csv"), is_arm, STOP[is_arm])
        return all(a.values()) and all(l.values()), [k for k, v in {**a, **l}.items() if not v], None
    except Exception as ex:
        return False, [], f"exception {type(ex).__name__}: {ex}"


def args_line(d, key):
    m = [l for l in open(os.path.join(d, "args.txt")) if l.startswith(key + "-")]
    assert len(m) == 1, (key, len(m))
    return m[0].rstrip("\n")


def set_arg(key, old, new):
    def f(d):
        p = os.path.join(d, "args.txt"); line = args_line(d, key)
        assert line.endswith(old), (key, line)
        s = open(p).read(); t = s.replace(line + "\n", line[:-len(old)] + new + "\n", 1); assert t != s
        with open(p, "w") as fh:
            fh.write(t)
    return f


def drop_arg(key):
    def f(d):
        p = os.path.join(d, "args.txt"); line = args_line(d, key)
        s = open(p).read(); t = s.replace(line + "\n", "", 1); assert t != s
        with open(p, "w") as fh:
            fh.write(t)
    return f


def edit_log(fn):
    def f(d):
        p = os.path.join(d, "log.csv")
        with open(p, newline="") as fh:
            rows = list(csv.reader(fh))
        new = fn(rows)
        assert new != rows
        with open(p, "w", newline="") as fh:
            csv.writer(fh).writerows(new)
    return f


def set_cell(col, row, value_fn):
    def g(rows):
        out = [list(r) for r in rows]; i = out[0].index(col); out[1 + row][i] = value_fn(out[1 + row][i]); return out
    return g


def bu0_epoch0(col):
    with open(os.path.join(ref, "log.csv"), newline="") as fh:
        return list(csv.DictReader(fh))[0][col]


# (is_arm, name, mutation, expected failed item substring)
MUTANTS = [
    (True, "new flag off in the arm", set_arg("routing_adaptive_topp_full_range", "True", "False"), "routing_adaptive_topp_full_range = True"),
    (False, "new flag on in the replay", set_arg("routing_adaptive_topp_full_range", "False", "True"), "routing_adaptive_topp_full_range = False"),
    (True, "top-p mask off in the arm", set_arg("no_routing_adaptive_topp", "False", "True"), "shared keys equal"),
    (True, "routing_adaptive_topp False", set_arg("routing_adaptive_topp", "True", "False"), "routing_adaptive_topp True in run"),
    (True, "window changed (tau_max)", set_arg("routing_adaptive_topp_max", "0.95", "0.9"), "shared keys equal"),
    (True, "entropy signal on", set_arg("routing_adaptive_topp_entropy", "False", "True"), "shared keys equal"),
    (True, "TK mask key on", set_arg("routing_entropy_adaptive_topk", "False", "True"), "routing_entropy_adaptive_topk = False"),
    (True, "a shared key changed (lambda_quant)", set_arg("lambda_quant", "0.05", "0.06"), "shared keys equal"),
    (True, "a new key missing", drop_arg("dna_entropy_weight"), "key set = BU0 keys"),
    (True, "an EK key off-default", set_arg("text_code_kl_geometry", "cosine", "euclidean"), "text_code_kl_geometry = cosine"),
    (True, "plan distill target premask", set_arg("plan_distill_target", "postmask", "premask"), "plan_distill_target postmask"),
    (True, "stop changed", set_arg("stop_after_epoch", "1", "2"), "stop_after_epoch = 1"),
    (True, "a log row missing", edit_log(lambda r: r[:-1]), "rows = epochs"),
    (True, "a non-finite train value", edit_log(set_cell("train_loss_quant", 1, lambda v: "nan")), "every train_* value finite"),
    (True, "epoch-0 train effective k equal to BU0's",
     edit_log(set_cell("train_routing_mean_effective_k", 0, lambda v: bu0_epoch0("train_routing_mean_effective_k"))), "differs from BU0's"),
    (True, "epoch-0 train effective k above 4", edit_log(set_cell("train_routing_mean_effective_k", 0, lambda v: "4.5")),
     "epoch-0 train_routing_mean_effective_k finite and within"),
    (True, "val effective k non-finite in row 1", edit_log(set_cell("val_routing_mean_effective_k", 1, lambda v: "nan")),
     "val_routing_mean_effective_k finite"),
    (True, "val all-slots fraction above 1 in row 1", edit_log(set_cell("val_routing_fraction_all_slots", 1, lambda v: "1.5")),
     "val_routing_fraction_all_slots finite and within [0, 1]"),
    (True, "train all-slots fraction negative in row 0", edit_log(set_cell("train_routing_fraction_all_slots", 0, lambda v: "-0.1")),
     "train_routing_fraction_all_slots finite and within [0, 1]"),
    (True, "all-slots columns dropped from the arm log",
     edit_log(lambda r: [[x for j, x in enumerate(row) if not r[0][j].endswith("routing_fraction_all_slots")] for row in r]),
     "header = BU0 header + train_ / val_routing_fraction_all_slots"),
    (False, "an all-slots column in the replay log", edit_log(lambda r: [row + (["val_routing_fraction_all_slots"] if i == 0 else ["0.0"])
                                                                         for i, row in enumerate(r)]), "header = BU0 header"),
]
os.makedirs(work)
src = {}
for is_arm, tag in ((True, c.G.smoke_tag()), (False, c.G.REPLAY)):
    m, w = c.run_dirs("flickr", tag)
    assert len(m) == 1 and not w, (tag, m, w)
    src[is_arm] = m[0]
res, ok_all = [], True
for is_arm, d in src.items():
    w = os.path.join(work, "control_" + ("arm" if is_arm else "replay")); os.makedirs(w)
    for f in ("args.txt", "log.csv"):
        shutil.copy2(os.path.join(d, f), w)
    good, bad, err = evaluate(w, is_arm)
    res.append(("control", is_arm, good, bad, err, None)); ok_all &= good
for i, (is_arm, name, fn, want) in enumerate(MUTANTS):
    w = os.path.join(work, f"m{i:02d}"); os.makedirs(w)
    for f in ("args.txt", "log.csv"):
        shutil.copy2(os.path.join(src[is_arm], f), w)
    fn(w)
    good, bad, err = evaluate(w, is_arm)
    hit = err is None and not good and any(want in b for b in bad)
    res.append((name, is_arm, hit, bad, err, want)); ok_all &= hit
for name, is_arm, flag, bad, err, want in res:
    who = "arm" if is_arm else "replay"
    if name == "control":
        print(f"{'PASS' if flag else 'FAIL'}  control  {who}  failed={bad[:3]} err={err}")
    else:
        print(f"{'DETECTED' if flag else 'MISSED'}  {who}  {name}  want='{want}' failed={bad[:3]} err={err}")
det = sum(1 for r in res if r[0] != "control" and r[2])
print(f"controls pass: {all(r[2] for r in res if r[0] == 'control')}; mutants detected on the declared item {det}/{len(MUTANTS)}")
shutil.rmtree(work)
sys.exit(0 if ok_all else 1)
