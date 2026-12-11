"""PCR launcher replay (2026-11-05). No GPU work, no model, no scorer: a COPY of run_pcr.sh runs its real `all` path (cell, xargs fan-out, counts, decoder budget, order) with the interpreter replaced by a recorder and every write redirected to a temporary directory. Bounded mutants on further copies prove that the replay can fail. The passed PCT smoke is the model / loss proof; this covers only the new launcher path. Exit 0 only if every expectation holds."""
import hashlib, os, re, shlex, shutil, stat, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = open(os.path.join(HERE, "run_pcr.sh")).read(); REAL_REPLY = "/home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt"; TD = os.path.dirname(HERE); REAL_STATE = os.path.join(TD, "STATE.md"); ROUTE = "/data/yschoi/gdna_fixedh_route/pcr"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
FAKE = r'''#!/bin/bash
# recorder standing in for the python interpreter
printf '%s\n' "$(printf '%q ' "$@")||GPU=${CUDA_VISIBLE_DEVICES-unset}||HASH=${PYTHONHASHSEED-unset}" >> "$FAKE_LOG"
if [ -n "${FAKE_FAIL:-}" ] && [[ "$*" == *"$FAKE_FAIL"* ]]; then exit 7; fi
prev=""
for a in "$@"; do
  case "$prev" in
    --out|--dist_out) mkdir -p "$(dirname "$a")"; echo '{}' > "$a";;
    --tag) mkdir -p "$FAKE_RR/261105+x_$a+bs+64+e+60+proj_lr+0.001";;
  esac; prev="$a"
done
if [[ "$*" == *codon_word_decoding.py* ]]; then echo "mode BIOG: deployment forwards 1"; fi
if [ -n "${FAKE_FAIL_AFTER:-}" ] && [[ "$*" == *"$FAKE_FAIL_AFTER"* ]]; then exit 9; fi
exit 0
'''
def rep(t, a, b, n=1):
    assert t.count(a) == n, (a[:90], t.count(a)); return t.replace(a, b)
def build(tmp, mut=None):
    t = SRC
    t = rep(t, 'PYB=/home/yschoi/.conda/envs/dna_hashing/bin;', f'PYB={tmp}/bin;'); t = rep(t, 'O=$TD/stagePCR; K=$O; RR=/data/yschoi/gdna_fixedh_route/pcr/result;', f'O={tmp}/O; K=$O; RR={tmp}/RR;')
    t = rep(t, f'REPLY={REAL_REPLY};', f'REPLY={tmp}/reply.txt;'); t = rep(t, 'STATE=$TD/STATE.md;', f'STATE={tmp}/state.md;'); t = rep(t, 'ST=/data/yschoi/gdna_p3exec_authority/runs/pcr_cells.status', f'ST={tmp}/st')
    assert REAL_REPLY not in t and "gdna_fixedh_route/pcr" not in t.split("# Run dirs on")[1].split("\n", 1)[1] and "pcr_cells.status" not in t and "$TD/STATE.md" not in t and "=/data/yschoi" not in t   # the only /data text left is a log path inside a status note
    if mut:
        t = mut(t)
    os.makedirs(f"{tmp}/bin"); os.makedirs(f"{tmp}/O/cmds"); os.makedirs(f"{tmp}/RR")
    open(f"{tmp}/bin/python", "w").write(FAKE); os.chmod(f"{tmp}/bin/python", 0o755)
    for f in os.listdir(os.path.join(HERE, "cmds")):
        shutil.copy(os.path.join(HERE, "cmds", f), f"{tmp}/O/cmds/{f}")
    shutil.copy(os.path.join(HERE, "refs.json"), f"{tmp}/O/refs.json"); open(f"{tmp}/O/dummy", "w").write("x"); open(f"{tmp}/O/PINS.txt", "w").write(f"{sha(f'{tmp}/O/dummy')}  dummy\n")
    open(f"{tmp}/run.sh", "w").write(t)
def run(tmp, mode, env_extra=None):
    env = dict(os.environ, FAKE_LOG=f"{tmp}/argv.log", FAKE_RR=f"{tmp}/RR", **(env_extra or {})); env.pop("PYTHONPATH", None)
    open(f"{tmp}/argv.log", "a").close()
    p = subprocess.run(["bash", f"{tmp}/run.sh"] + mode, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240); return p.returncode, p.stdout
def judge(tmp):
    """Everything the real command lines must satisfy. Returns a list of problems."""
    bad = []; ln = [x.rsplit("||", 2) for x in open(f"{tmp}/argv.log").read().splitlines()]; rows = [(shlex.split(a), g.split("=", 1)[1], h.split("=", 1)[1]) for a, g, h in ln]
    tr = [r for r in rows if os.path.basename(r[0][0]) == "pcr_entry.py"]; sc = [r for r in rows if r[0][0].startswith("stageRA/")]; su = [r for r in rows if r[0][0].endswith("summarize_pcr.py")]
    if len(tr) != 6: bad.append(f"trainers {len(tr)}")
    if len(sc) != 30: bad.append(f"scorer calls {len(sc)}")
    if sorted(r[1] for r in tr) != list("012345"): bad.append(f"trainer GPUs {[r[1] for r in tr]}")
    tags = []
    for a, g, h in tr:
        tag = a[a.index("--tag") + 1]; seed = a[a.index("--random_seed") + 1]; tags.append(tag)
        if not tag.endswith("_s" + seed) or seed not in ("43", "44"): bad.append(f"tag {tag} seed {seed}")
    if len(set(tags)) != 6: bad.append(f"tags {tags}")
    if [len(r[0]) > 1 and r[0][1] for r in su] != ["--check-cells", False]: bad.append(f"summary calls {[r[0][1:] for r in su]}")
    idx = {i: r for i, r in enumerate(rows)}; first_sc = min((i for i, r in idx.items() if r[0][0].startswith("stageRA/")), default=-1); chk = next((i for i, r in idx.items() if r[0][0].endswith("summarize_pcr.py")), -1)
    if not (max((i for i, r in idx.items() if os.path.basename(r[0][0]) == "pcr_entry.py"), default=99) < chk < first_sc): bad.append("order: cells, cell check, scorers")
    if rows and not rows[-1][0][0].endswith("summarize_pcr.py"): bad.append("summary is not last")
    outs = []; dec = 0; cur = 0
    for a, g, h in sc:
        s = " ".join(a); rd = a[a.index("--result_dir") + 1]
        for k in ("--out", "--dist_out"):
            if k in a: outs.append(a[a.index(k) + 1])
        if g != "": bad.append(f"scorer sees GPU {g!r}: {s[:80]}")
        if "_s42" in s or "/stageT/" in s or "route_r2" in s or "official" in s: bad.append(f"forbidden token: {s[:120]}")
        m = re.search(r"_s(4[34])\+", rd); o = a[a.index("--out") + 1]
        if not m or not re.search(rf"_s{m.group(1)}\.json$", o): bad.append(f"seed of result_dir and output differ: {rd} {o}")
        if not re.search(r"/epoch_ckpt/e0(44|09)$", rd): bad.append(f"epoch {rd}")
        isdec = "stagePD/codon_word_decoding.py" in a
        if isdec:
            dec += 1
            if h != "0": bad.append(f"decoder hash {h}")
        elif h != "unset": bad.append(f"non-decoder hash {h}: {s[:80]}")
        if rd.startswith("/home/yschoi/GroundedDNA/result/"):
            cur += 1
            if not isdec or "/O/out/hs0/CURRENT/decoding/" not in o or "PCT0" in rd: bad.append(f"CURRENT call {s[:120]}")
        elif "PCT0" not in rd or "/O/out/PCR/" not in o: bad.append(f"candidate call {s[:120]}")
    if dec != 12 or cur != 6: bad.append(f"decoders {dec}, CURRENT calls {cur}")
    if len(outs) != len(set(outs)): bad.append("duplicate output paths")
    if len(open(f"{tmp}/O/out/decoder_calls.txt").read().splitlines()) != 12 if os.path.exists(f"{tmp}/O/out/decoder_calls.txt") else True: bad.append("decoder_calls.txt is not 12 lines")
    return bad
fails = []
def ok(n, c, note=""):
    print(f"{'ok  ' if c else 'FAIL'} {n} {note}"); (c) or fails.append(n)
base = tempfile.mkdtemp(); before = (sha(REAL_REPLY), sha(REAL_STATE), os.path.exists(ROUTE))
GP = ["all", "0 1 2 3 4 5"]
t0 = os.path.join(base, "good"); os.makedirs(t0); build(t0); rc, o = run(t0, GP); pr = judge(t0)
ok("the unmodified launcher: rc 0, 6 cells, 30 scorers, 12 hash-0 decoders, distinct outputs, right order", rc == 0 and not pr, f"rc {rc} {pr[:4]}"); (rc == 0) or print(o[-1500:])
ok("statuses went to the temporary reply only", os.path.getsize(f"{t0}/reply.txt") > 0)
t1 = os.path.join(base, "pf"); os.makedirs(t1); build(t1); rc, o = run(t1, ["preflight", "0 1 2 3 4 5"]); ok("preflight refuses without a live monitor", rc == 1 and "monitor not running" in o, f"rc {rc}: {o.strip()[-90:]}")
rc, o = run(t1, ["preflight", "0 1 2"]); ok("preflight refuses fewer than 6 GPUs", rc == 2)
# mutants, each on its own copy, one condition at a time; markers read from the real output of this replay
MUT = [("one seed hard-coded in tag()", lambda t: rep(t, "nus) echo td1_nus_V6fK64apG0PSPCT0_N9_s$2;;", "nus) echo td1_nus_V6fK64apG0PSPCT0_N9_s43;;"), None),
       ("CURRENT decoder jobs dropped", lambda t: rep(t, "for k in mideval decoding near collision curdec; do", "for k in mideval decoding near collision; do"), None),
       ("hash 0 removed from the decoder", lambda t: rep(t, "env PYTHONHASHSEED=0 $ENVR", "env $ENVR"), None),
       ("a failing collision scorer", None, "collision_decomp.py --result_dir /x"),
       ("a failing trainer", None, "td1_flickr_V6fK64apG0PSPCT0_N9_s44"),
       ("a failing cell check", None, "--check-cells")]
for i, (name, mut, fail) in enumerate(MUT):
    t = os.path.join(base, f"m{i}"); os.makedirs(t); build(t, mut); e = {"FAKE_FAIL": fail} if fail else {}
    if name == "a failing collision scorer":
        e = {"FAKE_FAIL": "stageRA/collision_decomp.py"}
    rc, o = run(t, GP, e); pr = judge(t); det = rc != 0 or bool(pr)
    ok(f"mutant detected: {name}", det, f"rc {rc}; {pr[:2]}")
# a scorer that writes its output and then exits non-zero: the count check alone cannot see it, so the exit-status gate must; the same fault with that gate removed shows the gate is what catches it
t = os.path.join(base, "a0"); os.makedirs(t); build(t); rc, o = run(t, GP, {"FAKE_FAIL_AFTER": "stageRA/collision_decomp.py"}); ok("a scorer that wrote output but exited non-zero fails the unmodified launcher", rc != 0, f"rc {rc}")
XA = "xargs -P 12 -L 1 bash -c 'score \"$0\" \"$1\" \"$2\"' < $J"
t = os.path.join(base, "a1"); os.makedirs(t); build(t, lambda s: rep(s, XA + " || rc=1", XA)); rc, o = run(t, GP, {"FAKE_FAIL_AFTER": "stageRA/collision_decomp.py"}); ok("the same fault with the exit-status gate removed passes, so that gate is what catches it", rc == 0, f"rc {rc}")
after = (sha(REAL_REPLY), sha(REAL_STATE), os.path.exists(ROUTE)); ok("real reply, STATE and route untouched", before == after and after[2] is False, str(after[2]))
shutil.rmtree(base); print(f"\n{'ALL EXPECTATIONS HELD' if not fails else 'FAILED: ' + str(fails)}"); sys.exit(1 if fails else 0)
