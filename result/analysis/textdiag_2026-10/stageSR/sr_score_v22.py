"""SR scorer entry point for contract v2.2 -- version 2 (2026-12-11). v1 (16d49cb0) is preserved as sr_score_v22_v1_16d49cb0.py.

Runs the frozen sr_score.py main() unchanged, after
  1. sr_contract_v22.apply()  -- Flickr v2.2 groups (ambiguous scored for report only), nothing provisional, graded over 3 axes;
  2. sr_axes_v22.install()    -- axes come from the train-only builder, admitted by train.txt identity; every official-split
                                 reader in sr_data (official_paths / official_query_paths / official_db_only_paths /
                                 _split_paths) raises in this process (finding SR22-TRAIN-ONLY-FULL-ENTRY).
Output provenance (finding SR22-OUTPUT-PROVENANCE):
  - argv is resolved once, strictly: only the exact options of sr_score.main (--dataset --codes --out --compat --expect --baseline
    --clip_kmeans, as "--opt VALUE" or "--opt=VALUE"); exactly one --out, ending in .json. Duplicates, abbreviations (--o, --ou, ...),
    help (-h, --help, ...), a bare "--", unknown options and stray tokens are refused before anything is read or written;
  - out, <out stem>_perquery.npz, out.contract.json and out.contract.json.tmp must not exist (os.path.lexists) -> refused before
    scoring;
  - out is claimed with O_CREAT|O_EXCL (0 bytes), so no other writer can create it after the check; the scorer writes into that inode.
    The claim stays open until the end of the run, so its inode number cannot be reused by a replacement file (a deleted-and-recreated
    out is detected: the held inode has no link left and the path names another inode);
  - the sidecar out.contract.json is written only if the scorer exited 0, out is still the claimed inode and non-empty, the output JSON
    names the requested dataset, the perquery file is a new regular file (scoring) or absent (compat), the contract state is v2.2 and
    the train-only builder is still installed. It is written to .tmp with mode "x" and published with os.link (never overwrites; a
    file that appeared at the sidecar path during the run is left alone and the entry exits 3);
  - on any failure no sidecar is written; a claim the scorer never wrote (still 0 bytes, same inode) is removed; anything the scorer
    did write is left in place as evidence.
Exit codes: scorer's own code on failure; 3 = scorer exited 0 but the output failed a provenance check; 4 = refused before scoring.
"""
import hashlib
import json
import os
import stat
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sr_contract_v22 as C  # noqa: E402
import sr_axes_v22 as AV     # noqa: E402
import sr_axes as AX         # noqa: E402
import sr_data as D          # noqa: E402

ENTRY_VERSION = "v2 2026-12-11"
VALUE_OPTS = ("--dataset", "--codes", "--out", "--expect", "--baseline", "--clip_kmeans")
FLAG_OPTS = ("--compat",)
TRAPPED = ("official_paths", "official_query_paths", "official_db_only_paths", "_split_paths")


class EntryRefused(Exception):
    pass


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve_args(argv):
    """-> (out, dataset, compat). Refuses anything sr_score.main's argparse could read differently from this scan."""
    outs, dss, compat = [], [], False
    i = 0
    while i < len(argv):
        x = argv[i]
        if x in VALUE_OPTS:
            if i + 1 >= len(argv) or argv[i + 1].startswith("-"):
                raise EntryRefused(f"{x} needs a value")
            opt, val, i = x, argv[i + 1], i + 2
        elif x.startswith("--") and "=" in x and x.split("=", 1)[0] in VALUE_OPTS:
            (opt, val), i = x.split("=", 1), i + 1
        elif x in FLAG_OPTS:
            compat, i = True, i + 1
            continue
        else:
            raise EntryRefused(f"token not accepted by the v2.2 entry: {x!r} (help, abbreviations, '--', unknown options and "
                               f"stray values are refused)")
        if opt == "--out":
            outs.append(val)
        elif opt == "--dataset":
            dss.append(val)
    if len(outs) != 1:
        raise EntryRefused(f"exactly one --out is required, got {len(outs)}")
    if len(dss) != 1:
        raise EntryRefused(f"exactly one --dataset is required, got {len(dss)}")
    if not outs[0].endswith(".json"):
        raise EntryRefused("--out must end in .json")
    return outs[0], dss[0], compat


def output_paths(out):
    perq = os.path.splitext(out)[0] + "_perquery.npz"   # the frozen scorer's own rule
    side = out + ".contract.json"
    return perq, side, side + ".tmp"


def _frozen_main():
    import sr_score as S
    return S.main


def _file_rec(p):
    st = os.lstat(p)
    return {"path": os.path.abspath(p), "sha256": _sha(p), "bytes": st.st_size, "dev": st.st_dev, "inode": st.st_ino}


def run(argv, score_main=None):
    """Return the process exit code. score_main replaces sr_score.main (tests only)."""
    out, ds, compat = resolve_args(list(argv))
    perq, side, tmp = output_paths(out)
    for p in (out, perq, side, tmp):
        if os.path.lexists(p):
            raise EntryRefused(f"output path already exists: {p}")
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        return _run_claimed(argv, score_main, out, ds, compat, perq, side, tmp, fd)
    finally:
        os.close(fd)


def _run_claimed(argv, score_main, out, ds, compat, perq, side, tmp, fd):
    st0 = os.fstat(fd)
    claim = (st0.st_dev, st0.st_ino)

    C.apply()
    AV.install()
    AV.LAST_ADMISSION.pop(ds, None)
    main = score_main if score_main is not None else _frozen_main()
    saved, rc, err = sys.argv, 0, None
    sys.argv = [os.path.abspath(__file__)] + list(argv)
    try:
        main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except Exception as e:  # noqa: BLE001 -- any scorer failure: no sidecar
        rc, err = 1, repr(e)
    finally:
        sys.argv = saved

    def _claim_untouched():
        try:
            s = os.lstat(out)
        except FileNotFoundError:
            return False
        return (s.st_dev, s.st_ino) == claim and os.fstat(fd).st_nlink >= 1 and stat.S_ISREG(s.st_mode) and s.st_size == 0

    if rc != 0:
        if _claim_untouched():
            os.unlink(out)
        print(f"sr_score_v22: scorer failed (rc {rc}{', ' + err if err else ''}); no sidecar written", file=sys.stderr)
        return rc

    problems = []
    try:
        s = os.lstat(out)
        if (s.st_dev, s.st_ino) != claim or os.fstat(fd).st_nlink < 1 or not stat.S_ISREG(s.st_mode) or s.st_size == 0:
            problems.append("out is not the claimed, non-empty regular file")
        with open(out) as f:
            res = json.load(f)
    except (OSError, ValueError) as e:
        problems.append(f"out unreadable: {e!r}")
        res = {}
    if res.get("dataset") != ds:
        problems.append(f"output dataset {res.get('dataset')!r} != requested {ds!r}")
    if compat:
        if "compat" not in res:
            problems.append("compat output has no compat record")
        if os.path.lexists(perq):
            problems.append("compat run left a perquery file")
    else:
        if "models" not in res:
            problems.append("output has no models")
        if not (os.path.lexists(perq) and stat.S_ISREG(os.lstat(perq).st_mode)):
            problems.append("perquery file missing or not a regular file")
        elif os.lstat(perq).st_mtime_ns < st0.st_mtime_ns:
            problems.append("perquery file is older than the claim")
    if C.state() != "v2.2":
        problems.append(f"contract state {C.state()} after scoring")
    if AX.build_axes is not AV.build_axes_train_only or any(getattr(D, n) is not AV._official_trap for n in TRAPPED):
        problems.append("train-only builder or official-split traps not installed after scoring")
    admission = AV.LAST_ADMISSION.get(ds)
    if compat:
        try:
            admission = AV.admit_train_split(ds)
        except Exception as e:  # noqa: BLE001
            problems.append(f"train admission failed: {e!r}")
    elif admission is None:
        problems.append("no train admission recorded for this dataset")
    if problems:
        print("sr_score_v22: output failed provenance checks, no sidecar: " + "; ".join(problems), file=sys.stderr)
        return 3

    import sr_score as S
    side_rec = {
        "sr_contract": C.VERSION, "decided": C.DECIDED, "contract_state": C.state(),
        "entry": {"path": os.path.abspath(__file__), "sha256": _sha(os.path.abspath(__file__)), "version": ENTRY_VERSION},
        "adapter": {"path": os.path.abspath(AV.__file__), "sha256": _sha(AV.__file__)},
        "contract_module": {"path": os.path.abspath(C.__file__), "sha256": _sha(C.__file__)},
        "frozen_scorer_sha256": {"sr_score": _sha(S.__file__), "sr_axes": _sha(AX.__file__), "sr_data": _sha(D.__file__),
                                 "sr_metrics": _sha(S.SM.__file__)},
        "scorer_main_replaced_for_test": score_main is not None,
        "argv": list(argv), "mode": "compat" if compat else "score", "dataset": ds,
        "train_admission": admission,
        "axis_builder": "sr_axes_v22.build_axes_train_only (frozen build_axes body without the official-overlap assertion)",
        "official_split_readers_trapped": list(TRAPPED),
        "output": _file_rec(out), "perquery": None if compat else _file_rec(perq),
        "inputs": res.get("inputs"), "flickr_own_slot": C.OWN_SLOT["flickr"],
    }
    with open(tmp, "x") as f:
        json.dump(side_rec, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, side)
    except FileExistsError:
        os.unlink(tmp)
        print(f"sr_score_v22: {side} appeared during the run; left untouched, no sidecar written", file=sys.stderr)
        return 3
    os.unlink(tmp)
    print(f"sr_score_v22: sidecar {side}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run(sys.argv[1:]))
    except EntryRefused as e:
        print(f"sr_score_v22: refused before scoring: {e}", file=sys.stderr)
        sys.exit(4)
