"""Table of the VB2D0 / FZ COCO seed replication (2026-11-30 item 2b). Per seed (42 nested rerun, 43, 44) and epoch (e044 primary,
e059 long endpoint): VB2D0 - FZ with the image-bootstrap interval of sr_score (A layer AP per axis; own-slot B-layer AP slot1/O,
slot3/A, slot4/L), own-slot pair precision / recall, validation retrieval mAP@R (legacy, sr_codes sidecar), gallery U/N and
label-disjoint collision (ldc.stats). Also the 11-27 s42 SR values for the nesting check. Usage: s4344_table.py > TABLE.md"""
import json, os, sys
import numpy as np
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageLDC")
from ldc import stats, key  # noqa: E402
OLD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/vb2d0_score/sr/out/score/coco_VB2D0_vs_FZ_s42.json"
MET = [("A/O/ap", "A-layer AP O"), ("A/O-p/ap", "A-layer AP O-p"), ("A/A/ap", "A-layer AP A"), ("A/L/ap", "A-layer AP L"),
       ("B/slot1/O/ap", "own slot1/O AP"), ("B/slot3/A/ap", "own slot3/A AP"), ("B/slot4/L/ap", "own slot4/L AP")]
rows = []; signs = {}
for ep in ("e044", "e059"):
    rows.append(f"\n### {ep}{' (primary)' if ep == 'e044' else ' (long endpoint)'}\n")
    rows.append("| metric | " + " | ".join(f"s{s}: VB2D0 / FZ / diff [CI]" for s in (42, 43, 44)) + " | sign 3 seeds |")
    rows.append("|---|---|---|---|---|")
    J = {s: json.load(open(f"{O}/score/coco_VB2D0_vs_FZ_s{s}_{ep}.json")) for s in (42, 43, 44)}
    for k, nm in MET:
        cells = []; sg = []
        for s in (42, 43, 44):
            d = J[s]; b = d[f"bootstrap_vs_FZ_s{s}"][f"VB2D0_s{s}"][k]
            part = k.split("/"); sec = part[0]; ax = "/".join(part[1:-1])
            va = d["models"][f"VB2D0_s{s}"][sec][ax]["ap"]; vf = d["models"][f"FZ_s{s}"][sec][ax]["ap"]
            cells.append(f"{va:.4f} / {vf:.4f} / {b['diff']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]")
            sg.append("+" if b["lo"] > 0 else "-" if b["hi"] < 0 else "o")
        rows.append(f"| {nm} | " + " | ".join(cells) + f" | {''.join(sg)} |"); signs[(ep, nm)] = "".join(sg)
    for k, nm in (("slot1/O", "pairs slot1/O"), ("slot3/A", "pairs slot3/A"), ("slot4/L", "pairs slot4/L")):
        cells = []
        for s in (42, 43, 44):
            pa = J[s]["models"][f"VB2D0_s{s}"]["pairs"][k]; pf = J[s]["models"][f"FZ_s{s}"]["pairs"][k]
            cells.append(f"prec {pa['precision']:.3f} / {pf['precision']:.3f}, recall {pa['recall']:.3f} / {pf['recall']:.3f}")
        rows.append(f"| {nm} (VB2D0 / FZ) | " + " | ".join(cells) + " | |")
    cells = []
    for s in (42, 43, 44):
        a = json.load(open(f"{O}/codes/VB2D0L_s{s}_{ep}.json"))["legacy_mAP_at_R"]; f = json.load(open(f"{O}/codes/FZL_s{s}_{ep}.json"))["legacy_mAP_at_R"]
        cells.append(f"{a:.4f} / {f:.4f} / {a - f:+.4f}")
    rows.append("| validation mAP@R (legacy) | " + " | ".join(cells) + " | |")
    cells = []
    for s in (42, 43, 44):
        za = np.load(f"{O}/codes/VB2D0L_s{s}_{ep}.npz"); zf = np.load(f"{O}/codes/FZL_s{s}_{ep}.npz")
        sa, sf = stats(key(za["g_dna"]), za["g_labels"]), stats(key(zf["g_dna"]), zf["g_labels"])
        cells.append(f"U/N {sa['unique_over_N']:.3f} / {sf['unique_over_N']:.3f}; C_disjoint {sa['p_coll_disjoint']:.6f} / {sf['p_coll_disjoint']:.6f}")
    rows.append("| gallery U/N; label-disjoint collision | " + " | ".join(cells) + " | |")
old = json.load(open(OLD)); nest = json.load(open(f"{O}/nest_s42.json"))
new42 = json.load(open(f"{O}/score/coco_VB2D0_vs_FZ_s42_e044.json"))
same = all(abs(old["models"][f"{a}_s42"]["A"][x]["ap"] - new42["models"][f"{a}_s42"]["A"][x]["ap"]) < 1e-12 for a in ("VB2D0", "FZ") for x in ("O", "A", "L"))
print("# VB2D0 vs FZ, COCO seeds 42 / 43 / 44 (2026-11-30 user order item 2b)\n")
print(f"Nesting gate (s42 stop-59 run = 11-27 VB2D0 / 11-25 FZ stop-44 run, log rows 0..44 + e004..e044 tensors): pass = {nest['pass']}. "
      f"SR A-layer values of the new s42 e044 codes equal the 11-27 SR record: {same}.")
print("Signs: + interval above 0, - below, o includes 0 (uncorrected image-bootstrap intervals of sr_score; exploratory).")
print("\n".join(rows))
