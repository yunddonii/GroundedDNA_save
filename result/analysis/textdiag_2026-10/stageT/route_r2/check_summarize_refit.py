"""Synthetic check of summarize_refit.py (2026-11-05). Temporary tree only; no real run, no checkpoint. A complete tree passes; each single defect fails."""
import csv, importlib.util, io, contextlib, json, os, shutil, tempfile, sys
HERE = os.path.dirname(os.path.abspath(__file__)); s = importlib.util.spec_from_file_location("sr", os.path.join(HERE, "summarize_refit.py")); M = importlib.util.module_from_spec(s); s.loader.exec_module(M); M.pins = lambda: True
def build(t):
    B, R, Q = f"{t}/bundle", f"{t}/result", f"{t}/runs"; [os.makedirs(x) for x in (B, R, Q)]; cl = []
    for tag, seed, off, stop, n in [(f"{M.ON}_smoke1_s42", 42, False, 1, 2), (f"{M.OFF}_smoke1_s42", 42, True, 1, 2)] + [(f"{a}_N44_s{sd}", sd, a == M.OFF, 44, 45) for a in (M.ON, M.OFF) for sd in M.SEEDS]:
        d = f"{R}/261105+mscoco_setting1_{tag}{M.SUF}"; os.makedirs(f"{d}/epoch_ckpt/e{stop:03d}")
        kv = {"tag": f"['{tag}']", "random_seed": seed, "stop_after_epoch": stop, "val_split_ratio": "0.0", "selection_mode": "refit", "final_epoch_eval": "True", "evaluation": "False", "hash_target_mode": "siglip_cos", "use_gumbel_softmax": "False", "num_semantic_parts": 5, "num_codebooks": 5, "lambda_wasserstein": "0.15", "disable_text_supervision": off, "dataset": "MSCOCO"}
        tx = "".join(f"{k}{'-' * (60 - len(k))}{v}\n" for k, v in kv.items()); open(f"{d}/args.txt", "w").write(tx); open(f"{d}/epoch_ckpt/e{stop:03d}/args.txt", "w").write(tx)
        for f in (f"{d}/model_state_dict.pth", f"{d}/epoch_ckpt/e{stop:03d}/model_state_dict.pth"):
            open(f, "w").write("x")
        w = csv.writer(open(f"{d}/log.csv", "w")); w.writerow(["epoch", "train_loss", "eval_mAP"]); [w.writerow([e, 1.5, ""]) for e in range(n)]
        open(f"{B}/{tag}.log", "w").write("[entry_route] route=/data/x\n[p0-stage2] OFFICIAL TEST ISOLATED\nrc=0\n"); cl.append(f"0|{tag}|python x")
    open(f"{B}/cells.txt", "w").write("\n".join(cl) + "\n"); open(f"{Q}/terminal_refit.status", "w").write("rc=0\nseconds=1\n")
    for i in range(6):
        open(f"{Q}/rtc_20261105_q{i}.status", "w").write("rc=0\n")
    return B, R, Q
def run(t):
    B, R, Q = f"{t}/bundle", f"{t}/result", f"{t}/runs"; b = io.StringIO()
    with contextlib.redirect_stdout(b):
        return M.main(["--bundle", B, "--result", R, "--runs", Q, "--out", t])
fails = []
def ok(n, c):
    print(f"{'ok  ' if c else 'FAIL'} {n}"); (c) or fails.append(n)
c1 = f"{M.ON}_N44_s43"; dd = lambda t: f"{t}/result/261105+mscoco_setting1_{c1}{M.SUF}"
def edit(p, a, b):
    x = open(p).read(); assert a in x, a; open(p, "w").write(x.replace(a, b))
base = tempfile.mkdtemp(); t = f"{base}/g"; build(t); ok("a complete tree passes", run(t) == 0); ok("summary written, no official word beyond the statement", "All 2 smokes and 6 cells complete" in open(f"{t}/SUMMARY_REFIT.md").read())
CASES = [("non-zero rc", lambda t: edit(f"{t}/bundle/cells.txt", f"0|{c1}|", f"1|{c1}|")), ("rc recorded twice", lambda t: open(f"{t}/bundle/cells.txt", "a").write(f"0|{c1}|python x\n")), ("44 rows", lambda t: edit(f"{dd(t)}/log.csv", "44,1.5,\n", "")), ("non-finite train", lambda t: edit(f"{dd(t)}/log.csv", "7,1.5,", "7,nan,")), ("eval value present", lambda t: edit(f"{dd(t)}/log.csv", "7,1.5,", "7,1.5,.5")), ("no isolation line", lambda t: edit(f"{t}/bundle/{c1}.log", "[p0-stage2] OFFICIAL TEST ISOLATED\n", "")), ("extraction line", lambda t: open(f"{t}/bundle/{c1}.log", "a").write("[extraction]\n")), ("wrong seed in args", lambda t: edit(f"{dd(t)}/args.txt", "-43\n", "-42\n")), ("wrong text arm", lambda t: edit(f"{dd(t)}/args.txt", "disable_text_supervision" + "-" * 36 + "False", "disable_text_supervision" + "-" * 36 + "True")), ("missing e044 checkpoint", lambda t: os.remove(f"{dd(t)}/epoch_ckpt/e044/model_state_dict.pth")), ("missing final file", lambda t: os.remove(f"{dd(t)}/model_state_dict.pth")), ("a queue status failed", lambda t: open(f"{t}/runs/rtc_20261105_q2.status", "w").write("rc=1\n")), ("runner status failed", lambda t: open(f"{t}/runs/terminal_refit.status", "w").write("rc=1\n")), ("smoke with 3 rows", lambda t: open(f"{t}/result/261105+mscoco_setting1_{M.OFF}_smoke1_s42{M.SUF}/log.csv", "a").write("2,1.5,\n"))]
for i, (name, fn) in enumerate(CASES):
    t = f"{base}/c{i}"; build(t); fn(t); ok(f"fails on: {name}", run(t) == 1)
t = f"{base}/p"; build(t); M.pins = lambda: False; ok("fails when pins broke", run(t) == 1); shutil.rmtree(base); print(f"\n{'ALL EXPECTATIONS HELD' if not fails else 'FAILED: ' + str(fails)}"); sys.exit(1 if fails else 0)
