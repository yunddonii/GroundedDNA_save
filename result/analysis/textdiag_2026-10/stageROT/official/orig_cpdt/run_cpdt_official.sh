#!/usr/bin/env bash
# (2026-11-30) CPDT official step runner. PREPARED; runs only after the supervision release for this exact file. Phases run in order,
# each once (its output must be absent), each starts with the entry gate (manifest sha + every listed file rehashed + PINS_CPDT verify)
# and requires the previous phase's <phase>_ok.json. No retry, no overwrite; the first failure stops the chain with its rc.
#   run_cpdt_official.sh all "G1 G2 G3"   ctrl (2 GPUs: G1 NUS, G2 Flickr) -> encode (3 GPUs: G1 COCO, G2 NUS, G3 Flickr) -> score (CPU)
#                                          -> compare (CPU) -> table
# rc: 2 usage, 3 gate, 4 output exists, 6 disk, 7 GPU, 20 ctrl, 21 encode, 22 score, 23 compare, 24 table
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCPDT; ST=$T/../stageT; WT=/home/yschoi/gdna_textdiag
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; MAN=$T/out/official_manifest.json
MAN_SHA=cea0a0f37f2757cfd9e2497524743d13e7f845e67b27a9bd8323fddd8807e75b
OFF=$T/out/official; KA=120
EV="env -u PYTHONPATH GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8"
cd $WT || exit 90
mf() { $PY -I -c 'import json,sys; m=json.load(open(sys.argv[1])); exec(sys.argv[2])' $MAN "$1"; }
gate() { $PY -I $T/cpdt_verify.py entry $MAN $MAN_SHA > /dev/null || { echo "[cpdt] gate: manifest/files changed"; exit 3; }
  ( cd / && sha256sum -c --quiet $T/PINS_CPDT.txt ) || { echo "[cpdt] gate: PIN broken"; exit 3; }; echo "[cpdt] gate OK $(date '+%F %T') ($1)"; }
floor() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge 22528 ] || { echo "[cpdt] /home free $fm MiB < 22528"; exit 6; }; }
gpufree() { local g u apps; apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[cpdt] GPU query failed"; exit 7; }
  for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[cpdt] GPU $g query failed"; exit 7; }
    echo "$apps" | grep -q "$u" && { echo "[cpdt] GPU $g busy"; exit 7; }; done; }
waitall() { local rc=0 p; for p in "$@"; do wait $p || rc=1; done; return $rc; }
[ "$MAN_SHA" != __FILL__ ] || { echo "[cpdt] MAN_SHA not filled"; exit 3; }
ctrl() { gate ctrl; [ ! -e $OFF/ctrl ] || { echo "[cpdt] $OFF/ctrl exists"; exit 4; }; floor; gpufree $1 $2; mkdir -p $OFF/ctrl $OFF/logs; local pids=() k g lim ep
  for x in "nuswide $1 2100" "flickr25k $2 2000"; do set -- $x; k=$1; g=$2; lim=$3
    ep=$(mf "print([r['endpoint'] for r in m['controls']['$k'] if r['seed'] == 42][0])") || exit 20
    $EV CUDA_VISIBLE_DEVICES=$g timeout -k $KA 3600 $PY $T/remote_test_codes.py --mode encode --runs $ep --out_dir $OFF/ctrl/$k --limit $lim > $OFF/logs/ctrl_$k.log 2>&1 & pids+=($!); done
  waitall "${pids[@]}" || { echo "[cpdt] ctrl encode failed"; exit 20; }
  $PY -I $T/cpdt_verify.py ctrl $MAN $MAN_SHA > $OFF/logs/ctrl_verify.log 2>&1 || { echo "[cpdt] ctrl verify FAILED"; exit 20; }; echo "[cpdt] ctrl OK $(date '+%F %T')"; }
encode() { gate encode; [ -f $OFF/ctrl_ok.json ] || exit 21; [ ! -e $OFF/codes ] || { echo "[cpdt] $OFF/codes exists"; exit 4; }; floor; gpufree $1 $2 $3; mkdir -p $OFF/codes; local pids=() i=0 k
  local G=($1 $2 $3) TO=(14400 18000 7200)
  for k in mscoco nuswide flickr25k; do
    mapfile -t EPS < <(mf "print('\n'.join(r['endpoint'] for r in m['targets']['$k']['runs']))")
    $EV CUDA_VISIBLE_DEVICES=${G[$i]} timeout -k $KA ${TO[$i]} $PY $T/remote_test_codes.py --mode encode --runs "${EPS[@]}" --out_dir $OFF/codes/$k > $OFF/logs/encode_$k.log 2>&1 & pids+=($!)
    echo "[cpdt] encode $k -> GPU ${G[$i]} pid $! ($(date '+%F %T'))"; i=$((i + 1)); done
  waitall "${pids[@]}" || { echo "[cpdt] encode failed"; exit 21; }
  $PY -I $T/cpdt_verify.py encode $MAN $MAN_SHA > $OFF/logs/encode_verify.log 2>&1 || { echo "[cpdt] encode verify FAILED"; exit 21; }; echo "[cpdt] encode OK $(date '+%F %T')"; }
score() { gate score; [ -f $OFF/encode_ok.json ] || exit 22; [ ! -e $OFF/score ] || { echo "[cpdt] $OFF/score exists"; exit 4; }; mkdir -p $OFF/score; local pids=() k
  for k in nuswide flickr25k; do   # CURRENT stored codes: the two npz only, into new dirs next to the CPD codes; bytes checked by the manifest sha
    mapfile -t CS < <(mf "print('\n'.join(r['stored_codes'] + ' ' + r['code_name'] for r in m['controls']['$k']))")
    for l in "${CS[@]}"; do set -- $l; mkdir $OFF/codes/$k/$2 || exit 22; cp $1/extract_query.npz $1/extract_db.npz $OFF/codes/$k/$2/ || exit 22
      for s in query db; do [ "$(sha256sum < $OFF/codes/$k/$2/extract_$s.npz | cut -d' ' -f1)" = "$(mf "print(m['files']['$1/extract_$s.npz'])")" ] || { echo "[cpdt] copy differs $2 $s"; exit 22; }; done; done; done
  for k in mscoco nuswide flickr25k; do
    mapfile -t EPS < <(mf "print('\n'.join([r['endpoint'] for r in m['targets']['$k']['runs']] + [r['endpoint'] for r in m['controls'].get('$k', [])]))")
    $EV timeout -k $KA 10800 $PY $ST/score_test_codes_gf.py --codes_dir $OFF/codes/$k --runs "${EPS[@]}" --out $OFF/score/score_${k}_gf.json --i_have_the_users_go > $OFF/logs/score_$k.log 2>&1 & pids+=($!); done
  waitall "${pids[@]}" || { echo "[cpdt] score failed"; exit 22; }
  $PY -I $T/cpdt_verify.py score $MAN $MAN_SHA > $OFF/logs/score_verify.log 2>&1 || { echo "[cpdt] score verify FAILED"; exit 22; }; echo "[cpdt] score OK $(date '+%F %T')"; }
compare() { gate compare; [ -f $OFF/score_ok.json ] || exit 23; [ ! -e $OFF/compare ] || { echo "[cpdt] $OFF/compare exists"; exit 4; }; mkdir -p $OFF/compare; : > $OFF/compare/no_baselines.txt; local pids=() k
  for k in mscoco nuswide flickr25k; do
    D=$(mf "print(m['targets']['$k']['dataset'])"); mapfile -t ON < <(mf "print('\n'.join('$OFF/codes/$k/' + r['code_name'] for r in m['targets']['$k']['runs']))")
    mapfile -t OF < <(mf "print('\n'.join('$OFF/codes/$k/' + r['code_name'] for r in m['controls'].get('$k', [])))")
    OFFARG=(); [ ${#OF[@]} -gt 0 ] && [ -n "${OF[0]}" ] && OFFARG=(--ours_off "${OF[@]}")
    $EV timeout -k $KA 10800 $PY $ST/terminal_compare.py --ours_on "${ON[@]}" "${OFFARG[@]}" --baselines $OFF/compare/no_baselines.txt --dataset $D \
      --gf_scores_json $OFF/score/score_${k}_gf.json --out $OFF/compare/compare_$k.json > $OFF/logs/compare_$k.log 2>&1 & pids+=($!); done
  waitall "${pids[@]}" || { echo "[cpdt] compare failed"; exit 23; }; echo "[cpdt] compare OK $(date '+%F %T')"; }
table() { gate table; $PY -I $T/cpdt_table.py > $OFF/logs/table.log 2>&1 || { echo "[cpdt] table failed"; exit 24; }; echo "[cpdt] table OK $(date '+%F %T')"; }
plan() {  # read-only: resolve and print every argument the phases would use (no child, no official data)
  gate plan
  for k in nuswide flickr25k; do echo "ctrl $k: $(mf "print([r['endpoint'] for r in m['controls']['$k'] if r['seed'] == 42][0])")"; done
  for k in mscoco nuswide flickr25k; do
    mapfile -t EPS < <(mf "print('\n'.join(r['endpoint'] for r in m['targets']['$k']['runs']))"); echo "encode $k: ${#EPS[@]} runs"; printf '  %s\n' "${EPS[@]}"
    mapfile -t SE < <(mf "print('\n'.join([r['endpoint'] for r in m['targets']['$k']['runs']] + [r['endpoint'] for r in m['controls'].get('$k', [])]))"); echo "score $k: ${#SE[@]} runs"
    D=$(mf "print(m['targets']['$k']['dataset'])"); mapfile -t OF < <(mf "print('\n'.join('$OFF/codes/$k/' + r['code_name'] for r in m['controls'].get('$k', [])))")
    OFFARG=(); [ ${#OF[@]} -gt 0 ] && [ -n "${OF[0]}" ] && OFFARG=(--ours_off "${OF[@]}"); echo "compare $k: dataset $D, ours_off args ${#OFFARG[@]}"; done
  for k in nuswide flickr25k; do mapfile -t CS < <(mf "print('\n'.join(r['stored_codes'] + ' ' + r['code_name'] for r in m['controls']['$k']))")
    for l in "${CS[@]}"; do set -- $l; for s in query db; do h=$(mf "print(m['files']['$1/extract_$s.npz'])") || exit 3; echo "copy $k $s ${h:0:12} $2"; done; done; done
  echo "[cpdt] plan OK"; }
case ${1:-} in
plan) plan;;
all) read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
  echo "[cpdt] start $(date '+%F %T')"; ctrl ${G[0]} ${G[1]}; encode ${G[0]} ${G[1]} ${G[2]}; score; compare; table
  ( cd / && sha256sum -c --quiet $T/PINS_CPDT.txt ) && echo "[cpdt] post PIN OK" || { echo "[cpdt] post PIN broken"; exit 3; }
  echo "[cpdt] all OK $(date '+%F %T')";;
*) echo "usage: run_cpdt_official.sh all \"G1 G2 G3\""; exit 2;;
esac
