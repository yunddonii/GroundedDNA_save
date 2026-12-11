"""2026-12-11 user order: "DISK 공간 확보를 위해서 완전 폐기된 실험들에 대한 Checkpoint와 더이상 완전 사용하지 않을 checkpoint들을 삭제해줘."
Dry run only (deletes nothing). Same method as cleanup_20261206: weight files only, every folder and every other file kept.
  D  discarded families (explicit user decision or closed stage), td1 runs: model_state_dict*.pth, criterion_state_dict*.pth
  N  NDB runs (/home/yschoi/gdna_ndb_runs; user excluded NDB 12-03): epoch_NNN.pth
  B  best copies (model_state_dict_best.pth, criterion_state_dict_best.pth) of every other td1 run; protocol endpoints are fixed (P / L)
Protected (refused): every path and every run-folder name in the open-stage pins (TF, TW, TWSR, SR attempt-2) and the PINS_BI cache paths.
Writes plan.json; prints totals and the closed-stage pin files that list a target (they will no longer verify)."""
import os, re, json, sys, glob, hashlib
R = "/home/yschoi/GroundedDNA/result"; TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
D_CODES = {}
def fam(verdict, *codes):
    for c in codes: D_CODES[c] = verdict
fam("LRM QU0: fails D1+D2 on NUS / Flickr; user made BU0 final 12-05",
    "V6c1fK64apG0PSLT10W15QU0_N59", "V6fK64apG0PSQU0_N59", "V6fK64apG0PSQU0_smoke1")
fam("EK BU0TKE: user 12-09 'cosine 유지', no Euclidean switch",
    "V6c1fK64apG0PSLT10W15BU0TKE_N59", "V6fK64apG0PSBU0TKE_N59", "V6fK64apG0PSBU0TKE_smoke1")
fam("TK BU0ETK: not adopted 12-09 (NUS P guard fail)",
    "V6c1fK64apG0PSLT10W15BU0ETK_N59", "V6fK64apG0PSBU0ETK_N59", "V6fK64apG0PSBU0ETK_smoke1")
fam("RO / TSOT student-router arms: user 12-03 'CURRENT final', CPD+RO expansion cancelled",
    *[f"V6c1fK64apG0PSLT10W15{a}_N59" for a in ("CPDXBRO", "CURBRO", "CPDXBTSOT", "CURBTSOT")],
    *[f"V6fK64apG0PS{a}_N59" for a in ("CPDXBRO", "CURBRO", "CPDXBTSOT", "CURBTSOT")],
    *[f"V6fK64apG0PS{a}SMK_N1" for a in ("CPDXBRO", "CURBRO", "CPDXBTSOT", "CURBTSOT")])
fam("CPD+RO refit: user 12-03 'CURRENT final', CPD+RO cancelled (official numbers stay recorded)",
    "V6c1fK64apG0PSLT10W15CPDRORF_N59", "V6fK64apG0PSCPDRORF_N59", "V6fK64apG0PSCPDRORF_smoke1")
fam("TCRT TC26 / B26: request closed by supervision 11-27 (c1901c6b); TC line closed by TCX 11-29; both bit-equal to the October runs",
    "V6c1fK64apG0PSTC26_N44", "V6c1fK64apG0PSB26_N44", "V6c1fK64apG0PSTC26SMK")
TD1 = re.compile(r"^\d+\+([a-z0-9]+)_setting1_td1_([a-z0-9]+)_(.+?)\+bs\+64")
W = re.compile(r"^(model_state_dict(_best)?\.pth|criterion_state_dict(_best)?\.pth)$")
BEST = re.compile(r"^(model|criterion)_state_dict_best\.pth$")
NDBW = re.compile(r"^epoch_\d{3}\.pth$")
# ---- protected set
OPEN = [f"{TD}/stageTF/PINS_TF.txt", f"{TD}/stageTW/PINS_TW.txt", f"{TD}/stageTW/sr/PINS_TWSR.txt", f"{TD}/stageTW/sr/PINS_TWSR.json",
        f"{TD}/stageSR/PINS_SR_attempt2_20261125.json"]
open_text = ""; open_sha = {}
for p in OPEN:
    b = open(p, "rb").read(); open_sha[p] = hashlib.sha256(b).hexdigest(); open_text += b.decode(errors="ignore") + "\n"
bi = json.load(open(f"{TD}/stageBI/PINS_BI.json")); bi_data = bi.get("data", {}) if isinstance(bi, dict) else {}
cache_paths = {p for p in bi_data if "/gdna_cache_dense/" in p}
open_sha[f"{TD}/stageBI/PINS_BI.json"] = hashlib.sha256(open(f"{TD}/stageBI/PINS_BI.json", "rb").read()).hexdigest()
def walk_files(d, rx):
    out = []
    for root, _, fs in os.walk(d):
        for f in fs:
            fp = os.path.join(root, f)
            if rx.search(f):
                st = os.lstat(fp)
                out.append({"path": fp, "bytes": st.st_size, "nlink": st.st_nlink, "symlink": os.path.islink(fp)})
    return out
runs, refused = [], []
for d in sorted(os.listdir(R)):
    m = TD1.match(d)
    if not m: continue
    tag = m.group(3); code = re.sub(r"_s4[234]$", "", tag); p = os.path.join(R, d)
    named_open = d in open_text
    if code in D_CODES:
        if named_open: refused.append({"dir": p, "why": "run folder named in an open-stage pin"}); continue
        runs.append({"part": "D", "root": p, "tag": tag, "verdict": D_CODES[code], "files": walk_files(p, W)})
    else:
        if named_open: continue          # active-stage inputs: untouched entirely
        fs = walk_files(p, BEST)
        if fs: runs.append({"part": "B", "root": p, "tag": tag, "verdict": "best copy; endpoints are fixed (P / L), never best", "files": fs})
missing = sorted(set(D_CODES) - {re.sub(r"_s4[234]$", "", r["tag"]) for r in runs if r["part"] == "D"})
for d in sorted(glob.glob("/home/yschoi/gdna_ndb_runs/*")):
    if not os.path.isdir(d): continue
    fs = walk_files(d, NDBW)
    if fs: runs.append({"part": "N", "root": d, "tag": os.path.basename(d), "verdict": "NDB 15x4 baselines: user excluded NDB 12-03", "files": fs})
# exact-path protection
bad = [f["path"] for r in runs for f in r["files"] if f["path"] in open_text or f["path"] in cache_paths or f["symlink"]]
if bad: sys.exit(f"protected or symlink targets in plan: {bad[:5]} ... ({len(bad)})")
# closed-stage pins that list a target (consequence only)
targets = {f["path"] for r in runs for f in r["files"]}
closed = {}
for p in glob.glob(f"{TD}/**/PINS*", recursive=True) + glob.glob(f"{TD}/**/*manifest*.json", recursive=True):
    if p in OPEN or not os.path.isfile(p) or os.path.getsize(p) > 50_000_000: continue
    s = open(p, errors="ignore").read(); hits = sum(1 for t in targets if t in s)
    if hits: closed[p] = hits
tot = {k: sum(f["bytes"] for r in runs if r["part"] == k for f in r["files"]) for k in "DNB"}
nf = {k: sum(len(r["files"]) for r in runs if r["part"] == k) for k in "DNB"}
multi = sum(1 for r in runs for f in r["files"] if f["nlink"] > 1)
plan = {"user_order": "2026-12-11 delete checkpoints of fully discarded experiments and checkpoints never used again",
        "open_pins_sha256": open_sha, "runs": runs, "refused": refused, "missing_codes": missing,
        "closed_stage_pins_listing_targets": closed, "bytes": tot, "files": nf, "nlink_gt1": multi}
json.dump(plan, open(sys.argv[1], "w"), indent=1)
for k in "DNB": print(f"part {k}: runs {sum(1 for r in runs if r['part']==k):4d}  files {nf[k]:5d}  {tot[k]/2**20:9.0f} MiB")
print(f"total {sum(tot.values())/2**20:.0f} MiB; refused {len(refused)}; codes with no run {missing}; files with nlink>1: {multi}")
print(f"closed-stage pin / manifest files listing a target: {len(closed)}")
for p, n in sorted(closed.items()): print(f"   {n:5d}  {p.replace(TD + '/', '')}")
