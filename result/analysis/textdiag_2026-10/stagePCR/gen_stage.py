"""Generate stagePCR from stagePCT by exact replacements (2026-11-05; decision_pct_completed_repeat_20261105). The objective is NOT copied: the entry reads stagePCT/pct_core.py and stagePCT/overlay under their pinned digests; only seed, tags and output routes change. stagePCT is read only. Nothing is run here."""
import hashlib, json, os, shlex, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PT = os.path.join(TD, "stagePCT"); PM = os.path.join(TD, "stagePCM"); V6 = os.path.join(TD, "stageV6"); ROUTE = "/data/yschoi/gdna_fixedh_route/pcr"
def rep(t, a, b, n=1):
    assert t.count(a) == n, (a[:80], t.count(a)); return t.replace(a, b)
# entry: path-only changes
t = open(os.path.join(PT, "pct_entry.py")).read()
t = rep(t, '"""PCT entry (2026-11-05; stagePCM/pcm_entry.py pattern). pct_entry.py --relation REL.npz --route /data/... -- train_siglip2.py <args...>', '"""PCR entry (2026-11-05): stagePCT/pct_entry.py with path-only changes. Same pinned objective files, read from stagePCT; gamma files and run dirs in new locations. pcr_entry.py --relation REL.npz --route /data/... -- train_siglip2.py <args...>')
t = rep(t, 'HERE = os.path.dirname(os.path.abspath(__file__)); OVL = os.path.join(HERE, "overlay"); CK = os.path.join(os.path.dirname(HERE), "stageCK")', 'HERE = os.path.dirname(os.path.abspath(__file__)); PT = os.path.join(os.path.dirname(HERE), "stagePCT"); OVL = os.path.join(PT, "overlay"); CK = os.path.join(os.path.dirname(HERE), "stageCK")')
t = rep(t, 'for p in (os.path.join(WT, "scripts"), WT, CK, PM, HERE, OVL):\n    sys.path.insert(0, p)                                     # final order: OVL, HERE, PM, CK, WT, WT/scripts', 'for p in (os.path.join(WT, "scripts"), WT, CK, PM, PT, OVL):\n    sys.path.insert(0, p)                                     # final order: OVL, PT, PM, CK, WT, WT/scripts')
t = rep(t, 'assert pct_core.__file__ == os.path.join(HERE, "pct_core.py") and', 'assert pct_core.__file__ == os.path.join(PT, "pct_core.py") and')
open(os.path.join(HERE, "pcr_entry.py"), "w").write(t); compile(t, "e", "exec")
# probe not used: the passed PCT smoke is reused (decision section 3)
# commands: the seed's own CURRENT parent command + entry prefix + new tag
PAR = {"coco": ("cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s{s}.cmd", "td1_coco_V6c1fK64apG0PSLT10W15PCT0_N44_s{s}", "pcm_rel_coco.npz"), "nus": ("cmds_v6f/td1_nus_V6fK64apG0PS_N9_s{s}.cmd", "td1_nus_V6fK64apG0PSPCT0_N9_s{s}", "pcm_rel_nus.npz"), "flickr": ("cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s{s}.cmd", "td1_flickr_V6fK64apG0PSPCT0_N9_s{s}", "pcm_rel_flickr25k.npz")}
for ds, (rel, tag, r) in PAR.items():
    for s in (43, 44):
        tok = shlex.split(open(os.path.join(V6, rel.format(s=s))).read()); assert tok[:2] == ["python", "train_siglip2.py"] and tok[tok.index("--random_seed") + 1] == str(s), (ds, s)
        x = list(tok[2:]); x[x.index("--tag") + 1] = tag.format(s=s)
        n = ["python", os.path.join(HERE, "pcr_entry.py"), "--relation", os.path.join(PM, "relation", r), "--route", ROUTE, "--", "train_siglip2.py"] + x
        assert [i for i, (a, b) in enumerate(zip(tok[2:], x)) if a != b] == [tok[2:].index("--tag") + 1]
        open(os.path.join(HERE, "cmds", tag.format(s=s) + ".cmd"), "w").write(" ".join(n) + "\n")
# monitor
t = open(os.path.join(PT, "monitor_pct.sh")).read()
t = t.replace("# PCT resource monitor (copy of the PCS monitor; own alert 1800 / pause 2000 MiB on the /data route; /home thresholds unchanged).", "# PCR resource monitor (copy of the PCT monitor; own alert 2800 / pause 3200 MiB on the /data route; /home thresholds unchanged).").replace("footprint >= 1800 MiB", "footprint >= 2800 MiB").replace("footprint >= 2000 MiB", "footprint >= 3200 MiB")
t = rep(t, '-ge $((2000 * 1048576))', '-ge $((3200 * 1048576))'); t = rep(t, '-ge $((1800 * 1048576))', '-ge $((2800 * 1048576))')
t = t.replace("the /data pct route + stagePCT", "the /data pcr route + stagePCR").replace("PCT0 tags or stagePCT/out/", "PCT0 s43 / s44 tags or stagePCR/out/").replace("runs/pct_cells.status", "runs/pcr_cells.status").replace("/textdiag_2026-10/stagePCT;", "/textdiag_2026-10/stagePCR;").replace("du -sbc /data/yschoi/gdna_fixedh_route/pct $K", "du -sbc /data/yschoi/gdna_fixedh_route/pcr $K").replace('"python.*(PCT0|stagePCT/out/)"', '"python.*(PCT0_N[0-9]+_s4[34]|stagePCR/out/)"').replace("pct_cells finished", "pcr_cells finished")
assert "stagePCT" not in t and "pct_cells" not in t; open(os.path.join(HERE, "monitor_pcr.sh"), "w").write(t)
# runner: helper and scorer lines verbatim from the PCT runner; seed made a parameter
old = open(os.path.join(PT, "run_pct.sh")).read().split("\n")
def one(p):
    m = [l for l in old if l.startswith(p)]; assert len(m) == 1, p; return m[0]
cfg = [l for l in old if l.startswith("cfg() ") or l.startswith("  nus) REF=") or l.startswith("  flickr25k) REF=")]; assert len(cfg) == 3
body = r'''#!/usr/bin/env bash
# PCR: fixed-recipe PCT replication, seeds 43 and 44 (2026-11-05; decision_pct_completed_repeat_20261105; PREREGISTRATION.md here). Exits with the failing status.
#   run_pcr.sh preflight "<6 gpus>"   pins, references, no earlier status / run dir, monitor alive, GPUs idle, /home >= 4120 MiB, /data >= 5000 MiB, start deadline 2026-11-06 12:30 KST
#   run_pcr.sh all "<6 gpus>"         6 cells -> --check-cells -> 24 candidate scorers + 6 CURRENT hash-0 decoders -> summarize_pcr.py. The passed PCT smoke is reused; no new GPU smoke.
# Run dirs on /data/yschoi/gdna_fixedh_route/pcr/result. Decoding AP always PYTHONHASHSEED=0. Only admitted validation checkpoints. No test, terminal or pin access; nothing moved or deleted; one pass, no retry.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python; R=/home/yschoi/GroundedDNA/result; C=/home/yschoi/gdna_cache_dense; O=$TD/stagePCR; K=$O; RR=/data/yschoi/gdna_fixedh_route/pcr/result; mkdir -p $O/out
REPLY=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; STATE=$TD/STATE.md; ST=/data/yschoi/gdna_p3exec_authority/runs/pcr_cells.status
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stagePCR: %s ===\n' "$now" "$1" >> $REPLY; printf '%s\n' "- $now: stagePCR: $1" >> $STATE; }
@FLOOR@
@GPUFREE@
tag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15PCT0_N44_s$2;; nus) echo td1_nus_V6fK64apG0PSPCT0_N9_s$2;; flickr25k) echo td1_flickr_V6fK64apG0PSPCT0_N9_s$2;; esac; }
ptag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15_N44_s$2;; nus) echo td1_nus_V6fK64apG0PS_N9_s$2;; flickr25k) echo td1_flickr_V6fK64apG0PS_N9_s$2;; esac; }
@EP@
@GRP@
@RDIR@
curd() { local M; mapfile -t M < <(ls -d $R/*_$(ptag $1 $2)+bs+64+e+60+proj_lr+0.001 2>/dev/null); [ ${#M[@]} -eq 1 ] || { echo "parent $1 s$2: ${#M[@]} dirs" >&2; return 1; }; echo "${M[0]}/epoch_ckpt/$(ep $1)"; }
@CFG@
cell() { local g=$1 t=$2 tmo=$3 CMD rc; CMD=$(cat $O/cmds/$t.cmd)
  [ "$(ls -d $RR/*_$t+* /home/yschoi/gdna_textdiag/result/*_$t+* $R/*_$t+* 2>/dev/null | wc -l)" -eq 0 ] || { echo "$t: a run dir already exists"; return 1; }
  ( echo "GPU=$g"; echo "CMD=$CMD"; cd /home/yschoi/gdna_textdiag; echo "HEAD=$(git rev-parse --short HEAD)"; date
    timeout --kill-after=60 "$tmo" env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$g" GDNA_NUM_SEMANTIC_PARTS=5 $PYB/python ${CMD#python }; rc=$?; echo "rc=$rc"; date; exit "$rc" ) > $O/out/$t.log 2>&1; rc=$?
  echo "$rc|$t" >> $O/out/cells.txt; echo "=== $t rc=$rc $(date '+%F %T')"; return "$rc"; }
# one decoder call with PYTHONHASHSEED=0 on this command only; an existing output is reused only if its log starts with the hash line, otherwise refused
dec0() { local ds=$1 s=$2 d=$3 o=$4 n r; n=$(grp $ds)_s$s; cfg $ds; mkdir -p "$o"
  if [ -s "$o/$n.json" ]; then head -1 "$o/$n.log" 2>/dev/null | grep -qx "\[hash\] PYTHONHASHSEED=0" || { echo "refusing stale decoder output without hash 0: $o/$n.json"; return 1; }; return 0; fi
  echo "[hash] PYTHONHASHSEED=0" > "$o/$n.log"
  timeout 3600 nice -n 10 env PYTHONHASHSEED=0 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/codon_word_decoding.py --slot2_field $FIELD --slot3_field C_action --result_dir "$d" --caption_file $REF/$CAPF --out "$o/$n.json" >> "$o/$n.log" 2>&1; r=$?
  echo "0|$r|$d" >> "$O/out/decoder_calls.txt"; return $r; }
score() { local ds=$1 k=$2 s=$3 n d o; n=$(grp $ds)_s$s
  if [ "$k" = curdec ]; then d=$(curd $ds $s) || return 1; dec0 $ds $s "$d" $O/out/hs0/CURRENT/decoding; return $?; fi
  d=$(rdir $(tag $ds $s)) || return 1; d=$d/epoch_ckpt/$(ep $ds); cfg $ds; o=$O/out/PCR/$k; mkdir -p $o
  if [ "$k" = decoding ]; then dec0 $ds $s "$d" "$o"; return $?; fi
  [ -s $o/$n.json ] && return 0
  case $k in
@MIDEVAL@
@NEAR@
@COLLISION@
  esac; }
export -f tag ptag ep grp rdir curd cfg score dec0; export PY R RR C O ENVR TD
rc=0
case ${1:-} in
preflight)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }
  ( cd $K && sha256sum -c --quiet PINS.txt ) || { echo "pins broken"; exit 1; }
  [ -s $TD/stagePCT/out/smoke_ok.json ] || { echo "the PCT smoke record is missing"; exit 1; }
  [ -s $O/refs.json ] || { echo "reference manifest missing"; exit 1; }
  [ ! -e $ST ] || { echo "$ST already exists"; exit 1; }
  [ "$(ls -d $RR/*PCT0* 2>/dev/null | wc -l)" -eq 0 ] || { echo "a PCR run dir already exists"; exit 1; }
  [ ! -e $O/out/cells.txt ] || { echo "earlier stagePCR output exists"; exit 1; }
  pgrep -f "stagePCR/monitor_pcr.sh" > /dev/null || { echo "monitor not running"; exit 1; }
  floorm 4120 preflight || exit 1
  fd=$(( $(df -k --output=avail /data | tail -1) / 1024 )); [ "$fd" -ge 5000 ] || { echo "/data free $fd MiB < 5000"; exit 1; }
  gpufree "${G[@]}" || exit 1
  [ "$(date '+%Y%m%d%H%M')" -le 202611061230 ] || { echo "past the latest start 2026-11-06 12:30 KST"; exit 1; }
  echo "preflight ok: GPUs ${G[*]}; /home free $(( $(df -k --output=avail /home | tail -1) / 1024 )) MiB; /data free $fd MiB";;
all)
  read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }
  floorm 4100 launch || exit 1; gpufree "${G[@]}" || exit 1
  ( cd $K && sha256sum -c --quiet PINS.txt ) || { echo "pins broken"; exit 1; }
  note "launching 6 cells (seeds 43, 44) on GPUs ${G[*]}"
  i=0; pids=()
  for s in 43 44; do for ds in coco nus flickr25k; do tmo=3600; [ $ds = coco ] && tmo=10800; cell ${G[$i]} $(tag $ds $s) $tmo & pids+=($!); i=$((i + 1)); done; done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $O/summarize_pcr.py --check-cells || rc=1; fi
  if [ $rc -eq 0 ]; then floorm 4100 scoring || rc=1; fi
  if [ $rc -eq 0 ]; then
    J=$O/jobs_pcr.txt; : > $J
    for s in 43 44; do for ds in coco nus flickr25k; do for k in mideval decoding near collision curdec; do echo "$ds $k $s" >> $J; done; done; done
    xargs -P 12 -L 1 bash -c 'score "$0" "$1" "$2"' < $J || rc=1
    for k in mideval decoding near collision; do n=0; for s in 43 44; do for ds in coco nus flickr25k; do [ -s $O/out/PCR/$k/$(grp $ds)_s$s.json ] && n=$((n + 1)); done; done; echo "scored $k: $n of 6"; [ $n -eq 6 ] || rc=1; done
    n=0; for s in 43 44; do for ds in coco nus flickr25k; do [ -s $O/out/hs0/CURRENT/decoding/$(grp $ds)_s$s.json ] && n=$((n + 1)); done; done; echo "CURRENT decoder hash 0: $n of 6"; [ $n -eq 6 ] || rc=1
    n=$(wc -l < $O/out/decoder_calls.txt); echo "decoder calls: $n (budget 12)"; [ "$n" -eq 12 ] || rc=1
  fi
  if [ $rc -eq 0 ]; then floorm 4100 summary || rc=1; fi
  if [ $rc -eq 0 ]; then env -u PYTHONPATH $PY $O/summarize_pcr.py || rc=1; fi
  note "runner finished rc=$rc; summary (if rc 0): stagePCR/SUMMARY_PCR.md; log /data/yschoi/gdna_p3exec_authority/runs/pcr_cells.log";;
*) echo "usage: run_pcr.sh preflight \"<6 gpus>\" | all \"<6 gpus>\""; exit 2;;
esac
echo "run_pcr ${1:-} rc=$rc $(date '+%F %T')"; exit "$rc"
'''
for k, v in (("@FLOOR@", one("floorm() ")), ("@GPUFREE@", one("gpufree() ")), ("@EP@", one("ep() ")), ("@GRP@", one("grp() ")), ("@RDIR@", one("rdir() ")), ("@CFG@", "\n".join(cfg)), ("@MIDEVAL@", one("    mideval) ")), ("@NEAR@", one("    near) ")), ("@COLLISION@", one("    collision) "))):
    assert body.count(k) == 1, k; body = body.replace(k, v)
open(os.path.join(HERE, "run_pcr.sh"), "w").write(body)
chain = r'''#!/usr/bin/env bash
# PCR orchestration: preflight -> 6 cells and scoring ONLY if preflight exits 0. Exits with the failing status.
#   run_pcr_chain.sh "<6 gpus>"
set -u
K=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stagePCR
read -ra G <<< "${1:-}"; [ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }
bash $K/run_pcr.sh preflight "${G[*]}"; rc=$?
if [ $rc -ne 0 ]; then now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stagePCR: preflight FAILED rc=%s; nothing launched; log /data/yschoi/gdna_p3exec_authority/runs/pcr_cells.log ===\n' "$now" "$rc" >> /home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; exit "$rc"; fi
bash $K/run_pcr.sh all "${G[*]}"; exit $?
'''
open(os.path.join(HERE, "run_pcr_chain.sh"), "w").write(chain)
print("generated")
