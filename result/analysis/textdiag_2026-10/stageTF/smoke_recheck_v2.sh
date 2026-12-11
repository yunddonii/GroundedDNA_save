#!/usr/bin/env bash
# TF smoke recheck v2 (2026-12-11; PREREGISTRATION_TF_AMEND2.md; supervision key TF_preserved_smoke_recheck_and_steps2_6_once_20261211).
# ONE recheck of the two PRESERVED stage-TF smokes (BU0TFS / BU0TFD Flickr s42, stop 1; run 19:45:11-19:46:11 KST) with the AMEND2
# checker, into the NEW directory out/smoke_recheck_v2/. No training, no GPU, no model forward. Never writes into out/smoke/ or a run dir;
# never overwrites; never deletes; runs once (refuses an existing output directory).
#   smoke_recheck_v2.sh            (no arguments)
# Steps (each must pass before the next; the gate record is written last):
#   a. the original evidence is unchanged: out/smoke/PINS_at_start.txt = 2ab7e622, smoke_check.json = 7d3010f4 (pass false; TFS all items
#      pass; TFD fails exactly the one original val item), cells.txt = both tags rc 0, timings.tsv = both rc 0, no SMOKE_OK.json in
#      out/smoke/ (orig_evidence.json)
#   b. the ORIGINAL PIN copy (out/smoke/PINS_at_start.txt, 884 paths) re-hashed now: every path present; the only differing paths are the
#      declared AMEND2 changes check_tf.py / run_tf.sh / make_pins_tf.sh (so model source, gen_tf.py, the 20 cmds and every input are
#      unchanged) (old_pin_diff.json)
#   c. the CURRENT PIN (PINS_TF.txt, rebuilt by make_pins_tf.sh v3) differs from the original, names this script, and verifies; a copy is
#      kept (PINS_at_start.txt)
#   d. check_tf.py smoke --logdir out/smoke --out out/smoke_recheck_v2/smoke_check.json (AMEND2 checker; reads the preserved logs / run dirs)
#   e. the 2 GiB size cap of each smoke run dir (skipped in the original run because the checker failed first) (sizes.tsv)
#   f. the PIN file and the checker did not change during the recheck; PINS_TF verifies again; step a holds again
#   g. SMOKE_OK_v2.json (version tf_smoke_ok_v2) binds the old / new PIN, the checker, the recheck JSON, the original FAIL JSON, the original
#      cells.txt / timings / logs, the run-dir args / log.csv, the caps and this script. run_tf.sh cells admits only this record.
# rc: 2 usage, 3 pins, 4 output exists, 12 pins / checker changed during the recheck, 13 size cap, 14 checker FAIL, 18 record not written,
#     20 original evidence changed, 21 original-PIN paths changed outside the declared AMEND2 files
set -u
L=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTF
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python
R=/home/yschoi/GroundedDNA/result
SUF=+bs+64+e+60+proj_lr+0.001
PINS=$L/PINS_TF.txt
SM=$L/out/smoke
OUT=$L/out/smoke_recheck_v2
CAP_RUN=2147483648
FF=td1_flickr_V6fK64apG0PS
TAGS=(${FF}BU0TFS_smoke1_s42 ${FF}BU0TFD_smoke1_s42)
[ $# -eq 0 ] || { echo "usage: smoke_recheck_v2.sh (no arguments)"; exit 2; }
[ ! -e $OUT ] || { echo "[rechk] $OUT exists; runs once"; exit 4; }
mkdir $OUT || exit 4
echo "[rechk] start $(date '+%F %T %Z'); script $(sha256sum $0 | cut -c1-64)"

orig() {  # orig <output json>
  timeout --kill-after=30 300 $PY -I - "$SM" "$1" <<'ORIGEOF'
import csv, hashlib, json, os, sys
sm, out = sys.argv[1:3]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
FF = "td1_flickr_V6fK64apG0PS"
S, D = FF + "BU0TFS_smoke1_s42", FF + "BU0TFD_smoke1_s42"
VAL_V1 = "log: mechanism: val_routing_mean_effective_k finite, >= 1 and < 4 in every row (mask active)"
ok = {}
ok["PINS_at_start.txt = 2ab7e622"] = sha(os.path.join(sm, "PINS_at_start.txt")) == \
    "2ab7e6226f734e1f8010e5134d1cc75d3b7e95de3285bf04d3800de651cd5645"
ok["smoke_check.json = 7d3010f4"] = sha(os.path.join(sm, "smoke_check.json")) == \
    "7d3010f46fe1f816d6f8baaceb35607f222d2ea6b3b1915d1456cd03c814deb6"
c = json.load(open(os.path.join(sm, "smoke_check.json")))
ok["original check: pass false, exactly the two entries"] = c["pass"] is False and sorted(c["entries"]) == sorted([S, D])
ok["original check: TFS every item true"] = bool(c["entries"][S]["checks"]) and all(c["entries"][S]["checks"].values())
ok["original check: TFD fails exactly the v1 val item"] = [k for k, v in c["entries"][D]["checks"].items() if not v] == [VAL_V1]
ok["cells.txt = 5279a211, both tags rc 0"] = sha(os.path.join(sm, "cells.txt")) == \
    "5279a211d9f1b70e964283c92e9f53cc127619cb358a3da9e2ea3ca07c3cdc70" and \
    open(os.path.join(sm, "cells.txt")).read() == f"0|{S}\n0|{D}\n"
tim = list(csv.DictReader(open(os.path.join(sm, "timings.tsv")), delimiter="\t"))
ok["timings.tsv = 093f5116, both rc 0"] = sha(os.path.join(sm, "timings.tsv")) == \
    "093f5116c72e52f1715defdb3b462fcf100b0c6e576d887976beaae44dfadf46" and [(t["tag"], t["rc"]) for t in tim] == [(S, "0"), (D, "0")]
ok["no SMOKE_OK.json in out/smoke"] = not os.path.lexists(os.path.join(sm, "SMOKE_OK.json"))
ok["not_started.txt empty"] = open(os.path.join(sm, "not_started.txt")).read() == ""
rec = {"pass": all(ok.values()), "checks": ok,
       "sha256": {f: sha(os.path.join(sm, f)) for f in sorted(os.listdir(sm)) if os.path.isfile(os.path.join(sm, f))}}
json.dump(rec, open(out, "x"), indent=1)
print("[rechk] original evidence", "unchanged" if rec["pass"] else f"CHANGED: {[k for k, v in ok.items() if not v]}")
sys.exit(0 if rec["pass"] else 1)
ORIGEOF
}

# a
orig $OUT/orig_evidence.json || exit 20
# b
timeout --kill-after=30 1800 $PY -I - "$SM/PINS_at_start.txt" "$L" "$OUT/old_pin_diff.json" <<'OLDEOF' || exit 21
import hashlib, json, os, sys
pin, L, out = sys.argv[1:4]
ALLOW = {os.path.join(L, f) for f in ("check_tf.py", "run_tf.sh", "make_pins_tf.sh")}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
n, diff, missing, links = 0, [], [], []
for line in open(pin):
    h, p = line.rstrip("\n").split("  ", 1)
    n += 1
    if os.path.islink(p):
        links.append(p)                          # followed, as sha256sum --check does (the HF snapshot files are links into blobs/)
    if not os.path.isfile(p):
        missing.append(p)
    elif sha(p) != h:
        diff.append(p)
must = [os.path.join(L, "gen_tf.py"), "/home/yschoi/gdna_textdiag/models/semantic_router.py", "/home/yschoi/gdna_textdiag/model_siglip2.py"]
pinned = {line.rstrip("\n").split("  ", 1)[1] for line in open(pin)}
ncmd = sum(1 for p in pinned if p.startswith(os.path.join(L, "cmds") + "/") and p.endswith(".cmd"))
rec = {"original_pin_paths": n, "differing": sorted(diff), "missing": sorted(missing), "allowed": sorted(ALLOW),
       "differing_outside_allowed": sorted(set(diff) - ALLOW), "symlinks_followed": sorted(links), "gen_and_model_source_pinned": all(p in pinned for p in must),
       "cmds_pinned": ncmd}
rec["pass"] = not missing and not rec["differing_outside_allowed"] and rec["gen_and_model_source_pinned"] and ncmd == 20
json.dump(rec, open(out, "x"), indent=1)
print(f"[rechk] original PIN: {n} paths, differing {[os.path.basename(p) for p in diff]}, missing {len(missing)}, cmds {ncmd}, pass {rec['pass']}")
sys.exit(0 if rec["pass"] else 1)
OLDEOF
# c
PIN_SHA=$(sha256sum $PINS | cut -c1-64) || exit 3
[ "$PIN_SHA" != "2ab7e6226f734e1f8010e5134d1cc75d3b7e95de3285bf04d3800de651cd5645" ] || { echo "[rechk] PINS_TF.txt is still the original PIN"; exit 3; }
grep -q "  $L/smoke_recheck_v2.sh\$" $PINS && grep -q "  $L/check_tf.py\$" $PINS || { echo "[rechk] PINS_TF.txt does not name this script / the checker"; exit 3; }
( cd / && timeout --kill-after=30 1800 sha256sum --check --strict --quiet $PINS ) || { echo "[rechk] current PIN broken"; exit 3; }
cp $PINS $OUT/PINS_at_start.txt || exit 4
CHK_SHA=$(sha256sum $L/check_tf.py | cut -c1-64)
echo "[rechk] current PIN $PIN_SHA verified; checker $CHK_SHA"
# d
timeout --kill-after=30 3600 $PY -B -I $L/check_tf.py smoke --logdir $SM --out $OUT/smoke_check.json > $OUT/smoke_check.log 2>&1 \
  || { echo "[rechk] check_tf smoke (AMEND2) FAILED: see $OUT/smoke_check.json / .log"; cat $OUT/smoke_check.log; exit 14; }
cat $OUT/smoke_check.log
# e
: > $OUT/sizes.tsv
for t in "${TAGS[@]}"; do
  mapfile -t m < <(ls -d $R/*_$t$SUF 2>/dev/null); [ ${#m[@]} -eq 1 ] || { echo "[rechk] run dir for $t: ${#m[@]}"; exit 13; }
  o=$(timeout --kill-after=30 300 du -sb -- "${m[0]}"); rc=$?; b=$(printf '%s' "$o" | cut -f1)
  [ $rc -eq 0 ] && [[ "$b" =~ ^[0-9]+$ ]] || { echo "[rechk] size of ${m[0]} not measurable (du rc $rc)"; exit 13; }
  printf '%s\t%s\n' "$b" "${m[0]}" >> $OUT/sizes.tsv
  [ "$b" -le $CAP_RUN ] || { echo "[rechk] ${m[0]} over the 2 GiB cap (kept)"; exit 13; }
done
echo "[rechk] caps ok: $(cut -f1 $OUT/sizes.tsv | tr '\n' ' ')bytes (cap $CAP_RUN each)"
# f
[ "$(sha256sum $PINS | cut -c1-64)" = "$PIN_SHA" ] && cmp -s $PINS $OUT/PINS_at_start.txt || { echo "[rechk] the PIN file changed during the recheck"; exit 12; }
[ "$(sha256sum $L/check_tf.py | cut -c1-64)" = "$CHK_SHA" ] || { echo "[rechk] the checker changed during the recheck"; exit 12; }
( cd / && timeout --kill-after=30 1800 sha256sum --check --strict --quiet $PINS ) || { echo "[rechk] current PIN broken after the recheck"; exit 12; }
orig $OUT/orig_evidence_after.json || exit 20
# g
timeout --kill-after=30 300 $PY -I - "$L" "$OUT" "$PIN_SHA" "$CHK_SHA" "$0" "$CAP_RUN" > $OUT/record.log 2>&1 <<'RECEOF' || { cat $OUT/record.log; echo "[rechk] record not written"; exit 18; }
import csv, hashlib, json, os, sys, time
L, out, pin, chk, script, cap = sys.argv[1:7]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
sm = os.path.join(L, "out", "smoke")
FF = "td1_flickr_V6fK64apG0PS"
tags = [FF + "BU0TFS_smoke1_s42", FF + "BU0TFD_smoke1_s42"]
c = json.load(open(os.path.join(out, "smoke_check.json")))
sizes = [line.rstrip("\n").split("\t") for line in open(os.path.join(out, "sizes.tsv"))]
runs = {}
for t in tags:
    d = c["entries"][t]["info"]["run_dir"]
    runs[t] = {"run_dir": d, "args_sha256": sha(os.path.join(d, "args.txt")), "log_csv_sha256": sha(os.path.join(d, "log.csv")),
               "cell_log_sha256": sha(os.path.join(sm, t + ".log")),
               "val_routing_mean_effective_k": c["entries"][t]["info"]["val_routing_mean_effective_k_report"]}
r = {"version": "tf_smoke_ok_v2", "pass": c["pass"] is True and len(sizes) == 2 and all(int(b) <= int(cap) for b, _ in sizes),
     "written_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
     "key": "TF_preserved_smoke_recheck_and_steps2_6_once_20261211",
     "new_pins_sha256": pin, "new_pins_copy_sha256": sha(os.path.join(out, "PINS_at_start.txt")),
     "original_pins_sha256": sha(os.path.join(sm, "PINS_at_start.txt")),
     "checker_sha256": chk, "recheck_check_sha256": sha(os.path.join(out, "smoke_check.json")),
     "original_fail_check_sha256": sha(os.path.join(sm, "smoke_check.json")),
     "original_cells_txt_sha256": sha(os.path.join(sm, "cells.txt")), "original_timings_sha256": sha(os.path.join(sm, "timings.tsv")),
     "original_gpu_map_sha256": sha(os.path.join(sm, "gpu_map.tsv")),
     "orig_evidence_sha256": sha(os.path.join(out, "orig_evidence.json")),
     "orig_evidence_after_sha256": sha(os.path.join(out, "orig_evidence_after.json")),
     "old_pin_diff_sha256": sha(os.path.join(out, "old_pin_diff.json")),
     "recheck_script_sha256": sha(script), "amend2_sha256": sha(os.path.join(L, "PREREGISTRATION_TF_AMEND2.md")),
     "tags": tags, "runs": runs, "cap_bytes": int(cap), "sizes": sizes}
assert r["pass"] and r["new_pins_copy_sha256"] == pin
assert r["original_pins_sha256"] == "2ab7e6226f734e1f8010e5134d1cc75d3b7e95de3285bf04d3800de651cd5645"
json.dump(r, open(os.path.join(out, "SMOKE_OK_v2.json"), "x"), indent=1)
print(json.dumps({k: r[k] for k in ("version", "pass", "new_pins_sha256", "checker_sha256", "recheck_check_sha256")}))
RECEOF
cat $OUT/record.log
echo "[rechk] ok $(date '+%F %T %Z') -> $OUT/SMOKE_OK_v2.json ($(sha256sum $OUT/SMOKE_OK_v2.json | cut -c1-64))"
exit 0
