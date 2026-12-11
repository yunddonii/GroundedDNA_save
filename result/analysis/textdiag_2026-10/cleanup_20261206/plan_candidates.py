"""2026-12-06 user order: delete ONLY checkpoints of certainly discarded runs; keep every folder and non-checkpoint file.
Dry run: lists candidate run dirs (fixed family list = failed pre-registered screens, lines closed by supervision), their checkpoint files,
sizes, and every text reference to the run dir name outside the run dir itself. Writes plan.json; deletes nothing."""
import os, re, json, glob, sys
R = "/home/yschoi/GroundedDNA/result"
FAMILIES = {  # tag stem (without seed) -> recorded verdict
    "td1_coco_V6c1fK64apG0PSLT10W15HPL_N44": "R7 HPL FAIL, closed 11-23", "td1_flickr_V6fK64apG0PSHPL_N9": "R7 HPL FAIL",
    "td1_nus_V6fK64apG0PSHPL_N9": "R7 HPL FAIL", "td1_flickr_V6fK64apG0PSHPLSMK": "R7 HPL smoke",
    "td1_coco_V6c1fK64apG0PSLT10W15SDC_N44": "R7 SDC FAIL, closed 11-23", "td1_flickr_V6fK64apG0PSSDC_N9": "R7 SDC FAIL",
    "td1_nus_V6fK64apG0PSSDC_N9": "R7 SDC FAIL", "td1_flickr_V6fK64apG0PSSDCSMK": "R7 SDC smoke",
    "td1_coco_V6c1fK64apG0PSLT10W15HPSD_N44": "R8 HPSD FAIL 0/3, closed 11-24", "td1_flickr_V6fK64apG0PSHPSD_N9": "R8 HPSD FAIL",
    "td1_nus_V6fK64apG0PSHPSD_N9": "R8 HPSD FAIL", "td1_flickr_V6fK64apG0PSHPSDSMK": "R8 HPSD smoke",
    "td1_coco_V6c1fK64apG0PSLT10W15WK3_N44": "WK3 0/3 not a candidate, closed 11-25", "td1_flickr_V6fK64apG0PSWK3_N9": "WK3",
    "td1_nus_V6fK64apG0PSWK3_N9": "WK3", "td1_flickr_V6fK64apG0PSWK3SMK": "WK3 smoke",
    "td1_coco_V6c1fK64apG0PSLT10W15CPDXT_N59": "TCX TC arm: both lengths not supported, v13 closed 11-29",
    "td1_flickr_V6fK64apG0PSCPDXT_N59": "TCX TC arm", "td1_nus_V6fK64apG0PSCPDXT_N59": "TCX TC arm",
    "td1_coco_V6c1fK64apG0PSLT10W15CPDXTSMK": "TCX TC smoke",
    "td1_coco_V6c1fK64apG0PSLT10W15CURT2_N59": "T2CT CUR-T2: not supported at P and L, closed 11-30",
    "td1_flickr_V6fK64apG0PSCURT2_N59": "T2CT CUR-T2", "td1_nus_V6fK64apG0PSCURT2_N59": "T2CT CUR-T2",
    "td1_coco_V6c1fK64apG0PSLT10W15CPDT2_N59": "T2CT CPD-T2: not supported at P and L, closed 11-30",
    "td1_flickr_V6fK64apG0PSCPDT2_N59": "T2CT CPD-T2", "td1_nus_V6fK64apG0PSCPDT2_N59": "T2CT CPD-T2",
}
CKPT = re.compile(r"(model_state_dict(_best)?\.pth|criterion_state_dict(_best)?\.pth)$")
runs = []
for d in sorted(os.listdir(R)):
    m = re.match(r"^\d+\+[a-z0-9]+_setting1_(.+?)\+bs\+64", d)
    if not m: continue
    tag = m.group(1); stem = re.sub(r"_s4[234]$", "", tag)
    if stem not in FAMILIES: continue
    p = os.path.join(R, d); files = []
    for root, _, fs in os.walk(p):
        for f in fs:
            fp = os.path.join(root, f)
            if CKPT.search(f) and not os.path.islink(fp): files.append([fp, os.path.getsize(fp)])
    runs.append({"dir": p, "tag": tag, "verdict": FAMILIES[stem], "ckpt_files": files, "bytes": sum(s for _, s in files)})
# references: every text-like file under the analysis tree, docs, supervision dirs (outside the run dirs)
roots = ["/home/yschoi/gdna_textdiag/result/analysis", "/home/yschoi/gdna_textdiag/docs", "/home/yschoi/GroundedDNA/docs",
         "/home/yschoi/GroundedDNA/result/research_supervision_20261113"]
names = {os.path.basename(r["dir"]): r for r in runs}
for r in runs: r["refs"] = []
EXT = (".txt", ".json", ".jsonl", ".md", ".tsv", ".csv", ".sh", ".py", ".cmd", ".log")
for root in roots:
    for dp, dn, fs in os.walk(root):
        for f in fs:
            if not f.endswith(EXT): continue
            fp = os.path.join(dp, f)
            try:
                if os.path.getsize(fp) > 300_000_000: continue
                s = open(fp, errors="ignore").read()
            except OSError: continue
            for n, r in names.items():
                if n in s: r["refs"].append(fp)
tot = sum(r["bytes"] for r in runs)
json.dump({"runs": runs, "total_bytes": tot}, open(sys.argv[1], "w"), indent=1)
print(f"candidate runs {len(runs)}, checkpoint files {sum(len(r['ckpt_files']) for r in runs)}, {tot/2**20:.0f} MiB")
for r in runs:
    pins = [x for x in r["refs"] if os.path.basename(x).startswith("PINS") or "manifest" in os.path.basename(x).lower()]
    print(f"{r['tag'][:52]:52s} {r['bytes']/2**20:7.0f} MiB  files {len(r['ckpt_files']):2d}  refs {len(r['refs']):3d}  pin/manifest refs {len(pins)}")
