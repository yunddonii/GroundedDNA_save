"""Delete the checkpoint files (*.pth, epoch_ckpt/) of text-path runs whose settings were discarded (verdicts recorded in
docs/MODI_PROJECT_LOG.md). Keeps args.txt, log.csv and sidecars. User order 2026-10-15 ("더이상 사용하지 않고 폐기된 세팅의 체크포인트를
정리"). Usage: prune_discarded_20261015.py [--delete]  (default: dry run, writes the manifest)."""
import os, re, sys, glob, json
R = "/home/yschoi/GroundedDNA/result"
OUT = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/disk/prune_discarded_20261015_manifest.tsv"
KEEP = re.compile(r"^(S2c|S2cPD1|S2cPD1m|S2cPD1mE|S2cK1d0|S2cK64|S2cK64m|S2cOS[A-Za-z0-9]+|B0|OFF|H2|S1b)_N\d+$|^(B0|OFF|H2)$")
DISCARD = re.compile(r"^(S1d|S1v|S1vG0|S1vK1d|S1vK1dG0|S1vK1t|S1vK1tG0|S20|S2n|S2nK1d|S2cG0|S2cK1d|S2cK1dG0|S2cK1t|S2cK1tG0|S2cK1dDV|S2cK1dT1b|"
                     r"S2cT1a|S2cT1b|S2cT2a|S2cT2b|S2cPD2|S2cPD2s35|S2cPD2s40|S2cPDK|B0|OFF)_N\d+$|^(H1|K1gate|K1smoke|Tgate|Tsmoke|S1gate|S1gateB1|"
                     r"S1vgB1|S1vgS1b|S1vgS1d|PDsmoke|PDMsmoke|PDKsmoke2|PDEsmoke|PDFsmoke|PDGsmoke|PDgate\d*)$")
rows = []; total = 0; kept = set(); odd = set()
for d in sorted(glob.glob(os.path.join(R, "*td[13]_*"))):
    b = os.path.basename(d); m = re.match(r"^\d+\+[a-z0-9]+_setting1_(td[13])_(?:[a-z]+_)?(.+?)(?:_s4[234])?\+", b)
    if not m:
        odd.add(b); continue
    kind, arm = m.group(1), m.group(2)
    if kind == "td3":
        # Stage 3 / 3-C / 4 / L arms (Flickr V4 era), all concluded; the COCO/NUS B1 (H2) baselines are kept
        discard = not (arm == "H2" and "_gate_" not in b)
    else:
        if arm in ("B0_N19", "OFF_N19"):
            discard = True      # Stage L length runs
        elif KEEP.match(arm):
            discard = False
        elif DISCARD.match(arm):
            discard = True
        else:
            odd.add(arm); continue
    if not discard:
        kept.add(arm); continue
    files = [p for p in glob.glob(os.path.join(d, "*.pth"))] + [p for p in glob.glob(os.path.join(d, "epoch_ckpt", "*", "*")) if os.path.isfile(p)]
    for p in files:
        s = os.path.getsize(p); total += s; rows.append((p, s, arm))
print(f"files {len(rows)}, {total / 1e9:.1f} GB, from {len(set(r[2] for r in rows))} arms; kept arms {len(kept)}; unclassified {sorted(odd)}")
with open(OUT, "w") as fh:
    fh.write("path\tbytes\tarm\n"); [fh.write(f"{p}\t{s}\t{a}\n") for p, s, a in rows]
if "--delete" in sys.argv:
    if odd:
        sys.exit("refusing: unclassified run dirs present (classify them first)")
    for p, s, a in rows:
        os.remove(p)
    for d in glob.glob(os.path.join(R, "*td[13]_*", "epoch_ckpt", "*")):
        if os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)
    print("deleted", len(rows), "files")
