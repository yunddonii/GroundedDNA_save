"""stageSI/si_split_report.py -- reporting supplement (supervision groundeddna-27, 2026-12-06 item 3): per-split (val / opt-train DB)
changed counts, denominators and rates of the codeword tuple and the DNA (base-index) tuple, n vs 20, from the code arrays si_diag.py
already saved. No model forward, no new extraction. Does not touch the A20 gate (si_check.py). Writes out/SI_SPLIT.json + .md."""
import glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
for p in (os.path.join(OUT, "SI_SPLIT.json"), os.path.join(OUT, "SI_SPLIT.md")):
    if os.path.lexists(p):
        raise SystemExit(f"refusing to overwrite {p}")
res = {}
for od in sorted(glob.glob(os.path.join(OUT, "codes_*_s*_[PL]"))):
    k = os.path.basename(od)[len("codes_"):]
    z20 = np.load(os.path.join(od, "codes_n20.npz"))
    row = {}
    for n in ("10", "50", "200"):
        z = np.load(os.path.join(od, f"codes_n{n}.npz"))
        r = {}
        for sp in ("val", "db"):
            for what in ("cb", "base"):
                a, b = z[f"{sp}_{what}"], z20[f"{sp}_{what}"]
                assert a.shape == b.shape, (k, n, sp, what)
                ch = int((a != b).reshape(a.shape[0], -1).any(1).sum())
                r[f"{sp}_{what}"] = {"changed": ch, "n": int(a.shape[0]), "rate": ch / a.shape[0]}
        row[n] = r
    res[k] = row
json.dump(res, open(os.path.join(OUT, "SI_SPLIT.json"), "x"), indent=1, allow_nan=False)
L = ["# SI per-split code changes (n vs 20; from saved arrays; reporting only, the A20 gate is si_check.py)", "",
     "| ckpt | n | val codeword | val DNA | DB codeword | DB DNA |", "|---|---|---|---|---|---|"]
for k, row in res.items():
    for n, r in row.items():
        f = lambda x: f"{x['changed']}/{x['n']} ({x['rate']:.5f})"
        L.append(f"| {k} | {n} | {f(r['val_cb'])} | {f(r['val_base'])} | {f(r['db_cb'])} | {f(r['db_base'])} |")
open(os.path.join(OUT, "SI_SPLIT.md"), "x").write("\n".join(L) + "\n")
tot = {}
for row in res.values():
    for n, r in row.items():
        for kk, v in r.items():
            t = tot.setdefault((n, kk), [0, 0]); t[0] += v["changed"]; t[1] += v["n"]
for (n, kk), (c, m) in sorted(tot.items()):
    print(n, kk, f"{c}/{m}", f"{c/m:.6f}")
