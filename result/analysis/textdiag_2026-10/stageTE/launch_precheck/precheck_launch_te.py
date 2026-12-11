"""Precheck of launch_te.sh (2026-12-12; v2 00:4x: real-call replace target, PIN read from the tree; supervision findings TE-LAUNCH-PREFLIGHT / TE-PRESERVE-SR-LOG). Nothing is launched and the
real stageTE tree is never written: every case runs a SCRATCH COPY of launch_te.sh whose L points to a scratch stage dir (argv[1], must
not exist) holding copies of PINS_TE.txt and chain_te.sh; the run-dir checks still read the real result/ dirs (read-only). Fakes, only
where a state cannot be produced honestly: a fake nvidia-smi / df on PATH (busy GPU, query failure, low disk) and a fake tmux runner
(records its argv, prints STARTED or fails) for the non-dry path. The real launcher is also run once with --dry on the real tree.
Exit 0 only if every case gives its declared rc and marker."""
import json
import os
import shutil
import subprocess
import sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
L = os.path.join(TD, "stageTE")
SCR = sys.argv[1]
os.makedirs(SCR, exist_ok=False)
KEY = "TE_chain_once_20261212"
SRC = open(os.path.join(L, "launch_te.sh")).read()
res = []


def expect(name, cond):
    res.append(bool(cond))
    print(("OK  " if cond else "BAD ") + name, flush=True)


REAL_SMI = shutil.which("nvidia-smi")
REAL_DF = shutil.which("df")


def setup(name, fake_tmux=None, busy_uuid=None, smi_fail=False, df_kib=None):
    d = os.path.join(SCR, name)
    sl = os.path.join(d, "stageTE")
    os.makedirs(os.path.join(sl, "sr"))
    os.makedirs(os.path.join(sl, "tmux"))
    for f in ("PINS_TE.txt", "chain_te.sh"):
        shutil.copyfile(os.path.join(L, f), os.path.join(sl, f))
    src = SRC.replace("L=$TD/stageTE\n", f"L={sl}\n", 1)
    assert src != SRC
    if fake_tmux is not None:
        ft = os.path.join(d, "fake_tmux_run.sh")
        open(ft, "w").write("#!/usr/bin/env bash\necho \"$@\" > " + os.path.join(d, "tmux_argv.txt") + "\n"
                            + ("echo STARTED fake\nexit 0\n" if fake_tmux else "echo tmux failed\nexit 3\n"))
        os.chmod(ft, 0o755)
        tgt = '$TD/stageT2CT/tmux_local_run.sh $SESSION "${CMD[@]}"'   # the real call only (the dry echo line differs)
        n0 = src.count(tgt)
        src = src.replace(tgt, ft + ' $SESSION "${CMD[@]}"')
        assert n0 == 1, n0
    lp = os.path.join(d, "launch_te.sh")
    open(lp, "w").write(src)
    env = dict(os.environ)
    if busy_uuid or smi_fail or df_kib is not None:
        fb = os.path.join(d, "fakebin")
        os.makedirs(fb)
        if busy_uuid or smi_fail:
            body = ("#!/usr/bin/env bash\nexit 9\n" if smi_fail else
                    "#!/usr/bin/env bash\nif [[ \"$*\" == *query-compute-apps* ]]; then echo " + busy_uuid + "; exit 0; fi\n"
                    f"exec {REAL_SMI} \"$@\"\n")
            open(os.path.join(fb, "nvidia-smi"), "w").write(body)
            os.chmod(os.path.join(fb, "nvidia-smi"), 0o755)
        if df_kib is not None:
            open(os.path.join(fb, "df"), "w").write(f"#!/usr/bin/env bash\necho Avail\necho {df_kib}\n")
            os.chmod(os.path.join(fb, "df"), 0o755)
        env["PATH"] = fb + ":" + env["PATH"]
    return d, sl, lp, env


def run(lp, env, *args):
    r = subprocess.run(["bash", lp, *args], capture_output=True, text=True, timeout=1800, env=env)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()


GS, GC = "0 1 2 3", "0 1 2 3 4 5"
import hashlib
PIN_NOW = hashlib.sha256(open(os.path.join(L, "PINS_TE.txt"), "rb").read()).hexdigest()
PIN_IN_LAUNCHER = [x.split("=", 1)[1].strip() for x in SRC.splitlines() if x.startswith("PIN_SHA=")][0]
print(f"PINS_TE.txt sha256 {PIN_NOW}; launch_te.sh PIN_SHA {PIN_IN_LAUNCHER}")
uuid2 = subprocess.run([REAL_SMI, "--query-gpu=uuid", "--format=csv,noheader", "-i", "2"], capture_output=True, text=True).stdout.strip()

# real launcher, real tree, --dry
r = subprocess.run(["bash", os.path.join(L, "launch_te.sh"), KEY, GS, GC, "--dry"], capture_output=True, text=True, timeout=1800)
out = (r.stdout + r.stderr).strip().splitlines()
expect(f"L0 REAL launcher --dry on the real tree: rc {r.returncode}; {out[-1][:150] if out else ''}",
       r.returncode == 0 and any(x.startswith("[launch] dry: would consume") for x in out)
       and not os.path.exists(os.path.join(L, "launch")))

cases = []  # (name, setup kwargs, pre-action(sl), args, want_rc)
def touch(rel):
    return lambda sl: (os.makedirs(os.path.dirname(os.path.join(sl, rel)), exist_ok=True), open(os.path.join(sl, rel), "w").close())
def mkdir(rel):
    return lambda sl: os.makedirs(os.path.join(sl, rel))
def append(rel):
    return lambda sl: open(os.path.join(sl, rel), "a").write("\n")
cases += [("dry_positive", {}, None, (KEY, GS, GC, "--dry"), 0),
          ("wrong_key", {}, None, ("TE_chain_once_20261211", GS, GC, "--dry"), 2),
          ("two_args", {}, None, (KEY, GS), 2),
          ("bad_flag", {}, None, (KEY, GS, GC, "--wet"), 2),
          ("marker_exists", {}, touch("launch/TE_key_consumed.json"), (KEY, GS, GC, "--dry"), 7),
          ("pins_changed", {}, append("PINS_TE.txt"), (KEY, GS, GC, "--dry"), 3),
          ("chain_changed", {}, append("chain_te.sh"), (KEY, GS, GC, "--dry"), 3),
          ("smoke_3_gpus", {}, None, (KEY, "0 1 2", GC, "--dry"), 5),
          ("cells_dup_gpu", {}, None, (KEY, GS, "0 1 2 3 4 4", "--dry"), 5),
          ("invalid_gpu", {}, None, (KEY, "0 1 2 9", GC, "--dry"), 5),
          ("busy_gpu", {"busy_uuid": uuid2}, None, (KEY, GS, GC, "--dry"), 5),
          ("smi_fails", {"smi_fail": True}, None, (KEY, GS, GC, "--dry"), 5),
          ("low_disk", {"df_kib": 51199 * 1024}, None, (KEY, GS, GC, "--dry"), 4),
          ("disk_at_floor", {"df_kib": 51200 * 1024}, None, (KEY, GS, GC, "--dry"), 0)]
for rel in ("out/smoke", "sr/out", "sr/te_sr_manifest.json", "sr/te_sr_manifest.json.tmp", "sr/PINS_TESR.txt", "sr/PINS_TESR.json",
            "sr/PINS_TESR.json.tmp", "sr/run_te_sr.log", "sr/run_te_sr.rc", "sr/TE_RESULTS_20261212.md", "tmux/te_chain_20261212.log"):
    act = mkdir(rel) if rel in ("out/smoke", "sr/out") else touch(rel)
    cases.append((f"exists_{rel.replace('/', '_')}", {}, act, (KEY, GS, GC, "--dry"), 6))
for name, kw, act, args, want in cases:
    d, sl, lp, env = setup(name, **kw)
    if act:
        act(sl)
    rc, out = run(lp, env, *args)
    expect(f"D {name}: rc {rc} (want {want}); {out[-1][:110] if out else ''}", rc == want)

# non-dry path with a fake tmux runner: marker written once, the chain command passed through, second call refused
d, sl, lp, env = setup("nondry_ok", fake_tmux=True)
rc, out = run(lp, env, KEY, GS, GC)
mk = os.path.join(sl, "launch", "TE_key_consumed.json")
rec = json.load(open(mk)) if os.path.isfile(mk) else {}
argv = open(os.path.join(d, "tmux_argv.txt")).read().split() if os.path.isfile(os.path.join(d, "tmux_argv.txt")) else []
expect(f"N1 non-dry (fake tmux): rc {rc}; marker key {rec.get('key')}, GPUs {rec.get('smoke_gpus')} / {rec.get('cell_gpus')}, free "
       f"{rec.get('home_free_mib')} MiB; tmux argv starts {argv[:3]}",
       rc == 0 and rec.get("key") == KEY and rec.get("smoke_gpus") == GS.split() and rec.get("cell_gpus") == GC.split()
       and rec.get("pins_te_sha256") == PIN_NOW == PIN_IN_LAUNCHER and len(argv) >= 3 and argv[0].startswith("te_chain_")
       and argv[1] == "bash" and argv[2] == os.path.join(sl, "chain_te.sh") and argv[3:] == GS.split() + GC.split()
       and os.path.isfile(os.path.join(sl, "launch", "TE_launch_tmux.txt")))
rc2, out2 = run(lp, env, KEY, GS, GC)
expect(f"N2 a second non-dry call is refused on the marker: rc {rc2}", rc2 == 7)
d, sl, lp, env = setup("nondry_tmux_fail", fake_tmux=False)
rc, out = run(lp, env, KEY, GS, GC)
expect(f"N3 tmux failure: rc {rc} (want 8), the key is recorded as consumed", rc == 8 and os.path.isfile(os.path.join(sl, "launch", "TE_key_consumed.json")))
expect("N4 the real stageTE tree has no launch/ dir, no out/, no sr/out after the battery",
       not any(os.path.lexists(os.path.join(L, x)) for x in ("launch", "out", "sr/out", "sr/run_te_sr.log")))
print(f"[precheck-launch-te] {sum(res)}/{len(res)} cases hold")
sys.exit(0 if all(res) else 1)
