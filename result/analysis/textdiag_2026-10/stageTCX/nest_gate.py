"""TCX nest / reproduction gate (written before any TCX run). A stop-extended run must follow the short recipe's trajectory up to the
primary endpoint; this gate checks it on files only and writes OUT once.

  nest_gate.py --new RUN_DIR --ref RUN_DIR --upto P --out OUT.json        exit 0 pass, 1 fail, 2 refused

Checks (all must hold):
  N1 both log.csv files have the same header (same columns, same order);
  N2 the reference has exactly the rows for epochs 0..P and the new run has rows 0..P in order (it may have more);
  N3 for every epoch 0..P the new row equals the reference row as STRINGS in every column (no float parsing, no tolerance);
  N4 for every epoch checkpoint e004, e009, ... <= P: both files exist and compact_save.check_equal(new, ref) is True
     (same keys, bit-identical tensors); the two files are never required to share a serialization hash;
  N5 each NEW epoch checkpoint 0..P equals its own runtime sidecar sha (bytes hashed now). The reference files are identified by the
     PIN list, not by their sidecars; their sidecar match is recorded as information only.
"""
import argparse
import csv
import hashlib
import json
import os
import sys

sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCK")
import compact_save as CS  # noqa: E402  (check_equal only)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_log(p):
    with open(p, newline="") as f:
        r = csv.reader(f)
        rows = list(r)
    return (rows[0], rows[1:]) if rows else ([], [])


def sidecar_ok(p):
    rt = p + ".runtime.json"
    return os.path.isfile(p) and os.path.isfile(rt) and json.load(open(rt)).get("checkpoint_sha256") == sha(p)


def gate(new, ref, upto):
    ok, info = {}, {}
    hn, rn = read_log(os.path.join(new, "log.csv")) if os.path.isfile(os.path.join(new, "log.csv")) else ([], [])
    hr, rr = read_log(os.path.join(ref, "log.csv")) if os.path.isfile(os.path.join(ref, "log.csv")) else ([], [])
    ok["N1 same log.csv header"] = bool(hn) and hn == hr
    ei_n = hn.index("epoch") if "epoch" in hn else None
    ei_r = hr.index("epoch") if "epoch" in hr else None
    ok[f"N2 reference rows = epochs 0..{upto}"] = ei_r is not None and [r[ei_r] for r in rr] == [str(e) for e in range(upto + 1)]
    ok[f"N2 new rows start with epochs 0..{upto}"] = ei_n is not None and [r[ei_n] for r in rn[:upto + 1]] == [str(e) for e in range(upto + 1)]
    bad = [e for e in range(upto + 1) if not (e < len(rn) and e < len(rr) and rn[e] == rr[e])]
    ok[f"N3 rows 0..{upto} identical as strings in every column"] = ok["N1 same log.csv header"] and not bad
    if bad:
        info["differing_epochs"] = bad[:10]
        e = bad[0]
        if e < len(rn) and e < len(rr) and hn == hr:
            info["first_differing_columns"] = [hn[i] for i, (x, y) in enumerate(zip(rn[e], rr[e])) if x != y][:10]
    eps = list(range(4, upto + 1, 5))
    ok["N4 at least one epoch checkpoint to compare"] = bool(eps)
    for e in eps:
        pn = os.path.join(new, "epoch_ckpt", f"e{e:03d}", "model_state_dict.pth")
        pr = os.path.join(ref, "epoch_ckpt", f"e{e:03d}", "model_state_dict.pth")
        try:
            same = os.path.isfile(pn) and os.path.isfile(pr) and bool(CS.check_equal(pn, pr))
        except Exception as ex:                                 # unreadable = failed check
            info[f"e{e:03d}_error"] = repr(ex)
            same = False
        ok[f"N4 e{e:03d} same keys and bit-identical tensors (new vs reference)"] = same
        ok[f"N5 new e{e:03d} bytes = its runtime sidecar sha"] = sidecar_ok(pn)
        info[f"ref_e{e:03d}_sidecar_match"] = sidecar_ok(pr)
        info[f"ref_e{e:03d}_sha256"] = sha(pr) if os.path.isfile(pr) else None
    return ok, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--upto", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    if a.upto < 4 or not os.path.isdir(a.new) or not os.path.isdir(a.ref) or os.path.abspath(a.new) == os.path.abspath(a.ref):
        print("need two different run dirs and --upto >= 4")
        return 2
    ok, info = gate(a.new, a.ref, a.upto)
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    good = bool(ok) and all(ok.values())
    json.dump({"pass": good, "new_run": os.path.abspath(a.new), "ref_run": os.path.abspath(a.ref), "upto": a.upto,
               "checks": ok, "info": info}, open(a.out, "w"), indent=1)
    print("PASS" if good else "FAIL", a.out)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
