"""(2026-12-01, user question 1) Flickr: which slot carries each of the 24 OFFICIAL labels (column names confirmed by
OFFICIAL_COLS_CHECK_20261201.json). Stored SR attempt-2 validation codes (final BIOG), CURRENT and text-OFF s42/43/44,
validation queries x opt_train gallery. Per label c and slot m: same = P(same slot-m codon | q and g both carry c);
base = P(same slot-m codon) over all pairs; lift = same / base. Also label frequency in the opt_train gallery.
Descriptive, no test. Usage: label_carriage.py OUT.json"""
import json, os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageSR"))
import sr_data as D  # noqa: E402
out = {}
for arm in ("CURRENT", "OFF"):
    for s in (42, 43, 44):
        z = np.load(os.path.join(TD, f"stageSR/out/codes_attempt2_20261125/{arm}_flickr_s{s}.npz"))
        ql, gl = z["q_labels"].astype(bool), z["g_labels"].astype(bool)
        r = {}
        for m in range(5):
            qs, gs = z["q_slot"][:, m], z["g_slot"][:, m]
            # base rate via codon histogram
            qk = qs[:, 0] * 16 + qs[:, 1] * 4 + qs[:, 2]; gk = gs[:, 0] * 16 + gs[:, 1] * 4 + gs[:, 2]
            hq = np.bincount(qk, minlength=64) / len(qk); hg = np.bincount(gk, minlength=64) / len(gk)
            base = float((hq * hg).sum())
            for c, n in enumerate(D.FLICKR_COLUMNS):
                qi, gi = np.flatnonzero(ql[:, c]), np.flatnonzero(gl[:, c])
                same = float((qk[qi][:, None] == gk[gi][None, :]).mean())
                r[f"{n}/slot{m}"] = {"same": round(same, 4), "base": round(base, 4), "lift": round(same / base, 3)}
        for c, n in enumerate(D.FLICKR_COLUMNS):
            r[f"{n}/freq_gallery"] = round(float(gl[:, c].mean()), 4)
        out[f"{arm}_s{s}"] = r
json.dump(out, open(sys.argv[1], "x"), indent=1)
print(f"{'label':11s} freq | CURRENT lift slot0..4 (mean of 3 seeds) | OFF lift slot0..4")
for n in D.FLICKR_COLUMNS:
    cur = [np.mean([out[f'CURRENT_s{s}'][f'{n}/slot{m}']['lift'] for s in (42, 43, 44)]) for m in range(5)]
    off = [np.mean([out[f'OFF_s{s}'][f'{n}/slot{m}']['lift'] for s in (42, 43, 44)]) for m in range(5)]
    print(f"{n:11s} {out['CURRENT_s42'][n + '/freq_gallery']:.3f} | " + " ".join(f"{x:5.2f}" for x in cur) + " | " + " ".join(f"{x:5.2f}" for x in off))
