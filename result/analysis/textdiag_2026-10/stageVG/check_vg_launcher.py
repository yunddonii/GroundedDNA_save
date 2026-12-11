"""VG launcher and summary replay (2026-11-05). No model, no scorer, no checkpoint load. A COPY of run_vg.sh runs its real `all` path with the interpreter replaced by a recorder and every write sent to a temporary directory; faults and mutants prove it can fail. The summary is replayed on files built from existing stored outputs under temporary paths. Exit 0 only if every expectation holds."""
import hashlib, importlib.util, json, os, shlex, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); SRC = open(os.path.join(HERE, "run_vg.sh")).read(); REAL_REPLY = "/home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt"; REAL_STATE = os.path.join(TD, "STATE.md")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
JOBS = open(os.path.join(HERE, "jobs.txt")).read()
FAKE = r'''#!/bin/bash
printf '%s\n' "$(printf '%q ' "$@")||GPU=${CUDA_VISIBLE_DEVICES-unset}||HASH=${PYTHONHASHSEED-unset}||OMP=${OMP_NUM_THREADS-unset}" >> "$FAKE_LOG"
if [ -n "${FAKE_FAIL:-}" ] && [[ "$*" == *"$FAKE_FAIL"* ]]; then exit 7; fi
prev=""; for a in "$@"; do [ "$prev" = "--out" ] && { mkdir -p "$(dirname "$a")"; echo '{}' > "$a"; }; prev="$a"; done
[[ "$*" == *postbio_score.py* ]] && echo "mode BIOG: deployment forwards 1"
if [ -n "${FAKE_FAIL_AFTER:-}" ] && [[ "$*" == *"$FAKE_FAIL_AFTER"* ]]; then exit 9; fi
exit 0
'''
def rep(t, a, b, n=1):
    assert t.count(a) == n, (a[:90], t.count(a)); return t.replace(a, b)
def build(tmp, mut=None):
    t = SRC; t = rep(t, "PYB=/home/yschoi/.conda/envs/dna_hashing/bin;", f"PYB={tmp}/bin;"); t = rep(t, "O=$TD/stageVG; K=$O;", f"O={tmp}/O; K=$O;"); t = rep(t, f"REPLY={REAL_REPLY};", f"REPLY={tmp}/reply.txt;"); t = rep(t, "STATE=$TD/STATE.md", f"STATE={tmp}/state.md")
    assert REAL_REPLY not in t and "$TD/STATE.md" not in t
    if mut:
        t = mut(t)
    os.makedirs(f"{tmp}/bin"); os.makedirs(f"{tmp}/O"); open(f"{tmp}/bin/python", "w").write(FAKE); os.chmod(f"{tmp}/bin/python", 0o755); open(f"{tmp}/O/jobs.txt", "w").write(JOBS); open(f"{tmp}/O/dummy", "w").write("x"); open(f"{tmp}/O/PINS.txt", "w").write(f"{sha(f'{tmp}/O/dummy')}  dummy\n"); open(f"{tmp}/run.sh", "w").write(t)
def run(tmp, mode, extra=None):
    env = dict(os.environ, FAKE_LOG=f"{tmp}/argv.log", **(extra or {})); env.pop("PYTHONPATH", None); open(f"{tmp}/argv.log", "a").close()
    p = subprocess.run(["bash", f"{tmp}/run.sh"] + mode, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=200); return p.returncode, p.stdout
def judge(tmp):
    bad = []; rows = []
    for x in open(f"{tmp}/argv.log").read().splitlines():
        a, g, h, o = x.rsplit("||", 3); rows.append((shlex.split(a), g.split("=", 1)[1], h.split("=", 1)[1], o.split("=", 1)[1]))
    sc = [r for r in rows if r[0][0].startswith("stageRA/")]; su = [r for r in rows if r[0][0].endswith("summarize_vg.py")]
    if len(sc) != 24: bad.append(f"scorers {len(sc)}")
    if [r[0][1:] for r in su] != [["--check-inputs"], []]: bad.append(f"summary calls {[r[0][1:] for r in su]}")
    if rows and not rows[-1][0][0].endswith("summarize_vg.py"): bad.append("summary is not last")
    if rows and not rows[0][0][0].endswith("summarize_vg.py"): bad.append("input check is not first")
    want = {}
    for j in JOBS.splitlines():
        k, g, s, d = j.split(); want[(k, g, s)] = d
    seen = {}; outs = []
    for a, gpu, h, omp in sc:
        o = a[a.index("--out") + 1]; d = a[a.index("--result_dir") + 1]; outs.append(o); s = " ".join(a)
        if "stageRA/collision_decomp.py" in a: k = "V1"
        elif "stagePD/offline_mideval.py" in a: k = "V2"
        elif "stagePD/codon_word_decoding.py" in a: k = "V3"
        else: bad.append(f"unknown call {s[:80]}"); continue
        name = os.path.basename(o)[:-5]; g = name.split("_OFF")[0].rsplit("_s", 1)[0]; sd = name.rsplit("_s", 1)[1]; seen[(k, g, sd)] = d
        if gpu != "" or omp != "4": bad.append(f"env {gpu!r} {omp}: {s[:60]}")
        if (k == "V3") != (h == "0"): bad.append(f"hash {h}: {s[:60]}")
        if want.get((k, g, sd)) != d: bad.append(f"input of {k} {g} {sd}: {d}")
        if "/stageT/" in s or "route_r2" in s or "RF_" in s: bad.append(f"forbidden token {s[:100]}")
        if k == "V3":
            f = {"coco_T10W15": ("C_other_object", "mscoco_clip_tokens_s1_v6c1f/captions_axes_v6r3a.jsonl"), "nus_base": ("C_condition", "nuswide_clip_tokens_s1_v6f/captions_axes_v6r1.jsonl"), "flickr25k_base": ("C_condition", "flickr25k_clip_tokens_s1_v6f/captions_axes_v6r1.jsonl")}[g]
            if a[a.index("--slot2_field") + 1] != f[0] or a[a.index("--slot3_field") + 1] != "C_action" or not a[a.index("--caption_file") + 1].endswith(f[1]): bad.append(f"decoder fields {s[:140]}")
    if seen != want: bad.append(f"jobs differ: {len(seen)} vs {len(want)}")
    if len(outs) != len(set(outs)): bad.append("duplicate outputs")
    return bad
fails = []
def ok(n, c, note=""):
    print(f"{'ok  ' if c else 'FAIL'} {n} {note}"); (c) or fails.append(n)
base = tempfile.mkdtemp(); before = (sha(REAL_REPLY), sha(REAL_STATE)); ALL = ["all"]
t0 = f"{base}/good"; os.makedirs(t0); build(t0); rc, o = run(t0, ALL); pr = judge(t0); ok("unmodified launcher: rc 0, exact 24 calls, 18 inputs, hash 0 on V3 only, GPU hidden, 4 threads, distinct outputs", rc == 0 and not pr, f"rc {rc} {pr[:3]}"); (rc == 0) or print(o[-900:])
ok("24 exit statuses recorded", len(open(f"{t0}/O/out/exit_status.txt").read().splitlines()) == 24)
t = f"{base}/rerun"; rc, o = run(t0, ALL); ok("a second run refuses on the earlier output", rc != 0 and "earlier stageVG" in o, f"rc {rc}")
for name, mut, env, must_rc in [("a failing decoder", None, {"FAKE_FAIL": "stagePD/codon_word_decoding.py"}, True), ("a failing collision call", None, {"FAKE_FAIL": "stageRA/collision_decomp.py"}, True), ("a scorer that wrote its output but exited non-zero", None, {"FAKE_FAIL_AFTER": "stagePD/offline_mideval.py"}, True), ("failed input check", None, {"FAKE_FAIL": "--check-inputs"}, True), ("/home floor: no call starts", lambda s: rep(s, '[ "$fm" -le 4100 ]', '[ "$fm" -le 99999999 ]'), None, True), ("past the 60-minute bound: no call starts", lambda s: rep(s, "export T0=$(date +%s)", "export T0=1000"), None, True), ("hash 0 removed", lambda s: rep(s, "env PYTHONHASHSEED=0 $ENVR", "env $ENVR"), None, False), ("seed ignored in the output name", lambda s: rep(s, "n=${g}_s$s;", "n=${g}_s42;"), None, False)]:
    t = f"{base}/m{abs(hash(name)) % 99999}"; os.makedirs(t); build(t, mut); rc, o = run(t, ALL, env); pr = judge(t); ok(f"detected: {name}", (rc != 0 if must_rc else (rc != 0 or bool(pr))), f"rc {rc} {pr[:1]}")
XA = "xargs -P 12 -L 1 bash -c 'job \"$0\" \"$1\" \"$2\" \"$3\"' < $O/jobs.txt"
t = f"{base}/a1"; os.makedirs(t); build(t, lambda s: rep(rep(s, XA + " || rc=1", XA), '[ "$n" -eq 24 ] && [ "$z" -eq 24 ] || rc=1', ":")); rc, o = run(t, ALL, {"FAKE_FAIL_AFTER": "stagePD/offline_mideval.py"}); ok("the same fault with both status gates removed passes, so those gates are what catch it", rc == 0, f"rc {rc}")
after = (sha(REAL_REPLY), sha(REAL_STATE)); ok("real reply and STATE untouched", before == after); shutil.rmtree(base)
# summary replay on temporary copies of existing stored outputs
s = importlib.util.spec_from_file_location("summarize_vg", os.path.join(HERE, "summarize_vg.py")); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
tmp = tempfile.mkdtemp(); M.HERE = tmp; M.OUT = f"{tmp}/out"; os.makedirs(M.OUT); Is, Rs = M.inputs.__wrapped__() if hasattr(M.inputs, "__wrapped__") else None, None
M_in = json.load(open(os.path.join(HERE, "inputs.json")))["pairs"]; Rs = json.load(open(os.path.join(TD, "stagePCR", "refs.json"))); M.inputs = lambda: M_in; M.refs = lambda: Rs
rows = []
for k, I in M_in.items():
    g, sd = k.split("|"); R = Rs[k]; os.makedirs(f"{tmp}/out/collision", exist_ok=True); os.makedirs(f"{tmp}/out/decoding_off", exist_ok=True); os.makedirs(f"{tmp}/out/mideval", exist_ok=True)
    c = json.load(open(R["endpoints"]["collision"]["path"])); c.update(result_dir=I["CURRENT"]["ckpt_dir"], BIOG_valid_fraction=1.0, BIOG_length=15); json.dump(c, open(f"{tmp}/{I['outputs']['V1']}", "w")); rows.append(f"0|V1|{g}|{sd}|t")
    d = json.load(open(I["stored_off_decoder"])); h = json.load(open(R["hash0_decoder"])); d.update({x: h.get(x) for x in M.IDENT}); d.update(result_dir=I["OFF"]["ckpt_dir"]); p3 = f"{tmp}/{I['outputs']['V3']}"; json.dump(d, open(p3, "w")); open(p3[:-5] + ".log", "w").write("[hash] PYTHONHASHSEED=0\nmode BIOG: deployment forwards 1\n"); rows.append(f"0|V3|{g}|{sd}|t")
    if "V2" in I["outputs"]:
        m = json.load(open(R["endpoints"]["mideval"]["path"])); m.update(result_dir=I["OFF"]["ckpt_dir"], eval_mAP_at_R=m["eval_mAP_at_R"] - .04); p2 = f"{tmp}/{I['outputs']['V2']}"; json.dump(m, open(p2, "w")); open(p2[:-5] + ".log", "w").write("mode BIOG: deployment forwards 1\n"); rows.append(f"0|V2|{g}|{sd}|t")
open(f"{tmp}/out/exit_status.txt", "w").write("\n".join(rows) + "\n")
import contextlib, io
def main():
    b = io.StringIO()
    try:
        with contextlib.redirect_stdout(b):
            M.main()
    except SystemExit as e:
        return e.code, open(f"{tmp}/SUMMARY_VG.md").read(), json.load(open(f"{tmp}/summary_vg.json"))
    raise AssertionError
rc, md, js = main(); ok("summary replay: complete, exit 0, all sections", rc == 0 and "INCOMPLETE" not in md and js["V1_closed"] and md.count("V1 closed") == 1 and md.count("V2 closed") == 1 and md.count("V3 closed") == 1, f"rc {rc}")
ok("V2 hand-known delta .04 with SD 0", all(abs(js["V2"][g]["delta_mean"] - .04) < 1e-9 and js["V2"][g]["delta_sd"] < 1e-9 for g in M.GROUPS[1:]))
ok("V1 parity exact on stored copies", all(r["parity_exact"] for r in js["V1"]))
p = f"{tmp}/out/collision/nus_base_s43.json"; j = json.load(open(p)); j["BIOG"]["pair_collision"] += 1e-6; json.dump(j, open(p, "w")); rc, md, js = main(); ok("a parity difference is reported, not hidden, and not INCOMPLETE", rc == 0 and "DIFFERS" in md and any(not r["parity_exact"] for r in js["V1"]), f"rc {rc}")
p = f"{tmp}/out/decoding_off/flickr25k_base_OFF_s44.json"; j = json.load(open(p)); j["caption_sha256"] = "x"; json.dump(j, open(p, "w")); rc, md, js = main(); ok("a caption identity mismatch on one pair is INCOMPLETE on V3", rc == 1 and "identity differs" in md and "V3 NOT closed" in md, f"rc {rc}")
os.remove(f"{tmp}/out/mideval/nus_base_OFF_s42.json"); rc, md, js = main(); ok("a missing V2 output is INCOMPLETE on that dataset", rc == 1 and "V2 NOT closed" in md and "delta_mean" not in js["V2"]["nus_base"] and "delta_mean" in js["V2"]["flickr25k_base"], f"rc {rc}")
p = f"{tmp}/out/collision/coco_T10W15_s42.json"; j = json.load(open(p)); del j["BIOG_valid_fraction"]; json.dump(j, open(p, "w")); rc, md, js = main(); ok("validity not recorded is INCOMPLETE, not assumed", rc == 1 and "validity or length not recorded" in md and "V1 NOT closed" in md, f"rc {rc}")
shutil.rmtree(tmp); print(f"\n{'ALL EXPECTATIONS HELD' if not fails else 'FAILED: ' + str(fails)}"); sys.exit(1 if fails else 0)
