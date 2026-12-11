#!/usr/bin/env bash
# (2026-12-03) ROT official stage runner: copy of stageCPDT/run_cpdt_official.sh (diff run_rot_official_vs_cpdt.diff). PREPARED; runs only
# after the supervision release (a NEW release; the CPDT permits are consumed) and the refit's terminal success. Phases run in
# order, each once (its output must be absent), each starts with the entry gate (manifest sha + every listed file rehashed + PINS_ROT
# verify) and requires the previous phase's <phase>_ok.json. No retry, no overwrite; the first failure stops the chain with its rc.
# ACCESS BOUNDARY (post-review 2): the gate rehashes the bytes of official artefacts bound in the manifest (the six setting1 test.txt /
# database.txt lists, stored CPDT / stageT official codes and records) -- official access even though no value is parsed. So 'plan',
# like 'all', belongs to the released sequence: rot_verify.py manifest -> rot_verify.py static -> MAN_SHA substitution -> plan -> one 'all'.
# Identity chain (acyclic): PINS_ROT.txt (sources, frozen before any manifest; this runner is NOT in it) <- manifest (binds the PIN sha)
# <- this runner (binds MAN_SHA) <- the prelaunch record (binds this runner's final sha).
#   run_rot_official.sh all "G1 G2 G3"   static -> ctrl (G1 NUS, G2 Flickr) -> encode (G1 COCO, G2 NUS, G3 Flickr; P and L in one process
#                                        per dataset) -> score (CPU) -> compare (CPU) -> interp (embed on G1, SR x 3 and CS on CPU) -> table
#   run_rot_official.sh plan             no child: resolve and print every argument; its gate + static rehash the manifest files, which
#                                        include official lists / stored official codes = official access (released sequence only)
# rc: 2 usage, 3 gate / PIN / static, 4 output exists, 6 disk, 7 GPU, 8 output cap, 20 ctrl, 21 encode, 22 score, 23 compare, 25 embed,
#     26 SR, 27 CS, 28 interp gate, 24 table. The script exits with the failing phase's code (0 only when everything passed).
set -u
T=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageROT/official; ST=$T/../../stageT; WT=/home/yschoi/gdna_textdiag
PY=/home/yschoi/.conda/envs/dna_hashing/bin/python; MAN=$T/out/official_manifest.json
MAN_SHA=d4d2255e486a944a9312aeaf802f5b1c77f2730909a70d7ea1fdb16a086f5e5d   # substituted only in the released sequence, after 'rot_verify.py manifest' and 'rot_verify.py static'; the runner then refuses no more
OFF=$T/out/official; KA=120; CAP_MIB=3072
EV="env -u PYTHONPATH GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
cd $WT || exit 90
mf() { $PY -I -c 'import json,sys; m=json.load(open(sys.argv[1])); exec(sys.argv[2])' $MAN "$1"; }
models() { $PY -I -c 'import json,sys; sys.path.insert(0, sys.argv[2]); import rot_verify as V; m=json.load(open(sys.argv[1])); print("\n".join(f"--model\n{n}={d}" for n, d in V.interp_models(m, sys.argv[3])))' $MAN $T "$1"; }
gate() { $PY -I $T/rot_verify.py entry $MAN $MAN_SHA > /dev/null || { echo "[rot] gate: manifest/files changed"; exit 3; }
  ( cd / && sha256sum -c --quiet $T/PINS_ROT.txt ) || { echo "[rot] gate: PIN broken"; exit 3; }; echo "[rot] gate OK $(date '+%F %T') ($1)"; }
floor() { local fm; fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -ge 22528 ] || { echo "[rot] /home free $fm MiB < 22528"; exit 6; }; }
cap() { local u; u=$(( $(du -sk $OFF | cut -f1) / 1024 )); [ "$u" -le $CAP_MIB ] || { echo "[rot] output $u MiB > cap $CAP_MIB MiB after $1"; exit 8; }; }
gpufree() { local g u apps; apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo "[rot] GPU query failed"; exit 7; }
  for g in "$@"; do u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$g") && [ -n "$u" ] || { echo "[rot] GPU $g query failed"; exit 7; }
    echo "$apps" | grep -q "$u" && { echo "[rot] GPU $g busy"; exit 7; }; done; }
waitall() { local rc=0 p; for p in "$@"; do wait $p || rc=1; done; return $rc; }
[ "$MAN_SHA" != __FILL__ ] || { echo "[rot] MAN_SHA not filled"; exit 3; }
static() { gate static; $PY -I $T/rot_verify.py static $MAN $MAN_SHA || { echo "[rot] static check FAILED"; exit 3; }; }
ctrl() { gate ctrl; [ ! -e $OFF/ctrl ] || { echo "[rot] $OFF/ctrl exists"; exit 4; }; floor; gpufree $1 $2; mkdir -p $OFF/ctrl $OFF/logs; local pids=() k g lim ep
  for x in "nuswide $1 2100" "flickr25k $2 2000"; do set -- $x; k=$1; g=$2; lim=$3
    ep=$(mf "print([r['endpoint'] for r in m['controls']['$k'] if r['seed'] == 42][0])") || exit 20
    $EV CUDA_VISIBLE_DEVICES=$g timeout -k $KA 3600 $PY $T/remote_test_codes.py --mode encode --runs $ep --out_dir $OFF/ctrl/$k --limit $lim > $OFF/logs/ctrl_$k.log 2>&1 & pids+=($!); done
  waitall "${pids[@]}" || { echo "[rot] ctrl encode failed"; exit 20; }
  $PY -I $T/rot_verify.py ctrl $MAN $MAN_SHA > $OFF/logs/ctrl_verify.log 2>&1 || { echo "[rot] ctrl verify FAILED"; exit 20; }; cap ctrl; echo "[rot] ctrl OK $(date '+%F %T')"; }
encode() { gate encode; [ -f $OFF/ctrl_ok.json ] || exit 21; [ ! -e $OFF/codes ] || { echo "[rot] $OFF/codes exists"; exit 4; }; floor; gpufree $1 $2 $3; mkdir -p $OFF/codes; local pids=() i=0 k
  local G=($1 $2 $3) TO=(14400 18000 7200)
  for k in mscoco nuswide flickr25k; do
    mapfile -t EPS < <(mf "print('\n'.join(r['endpoint'] for r in m['targets']['$k']['runs']))")
    [ ${#EPS[@]} -eq 2 ] || { echo "[rot] $k: ${#EPS[@]} endpoints, expected P and L"; exit 21; }
    $EV CUDA_VISIBLE_DEVICES=${G[$i]} timeout -k $KA ${TO[$i]} $PY $T/remote_test_codes.py --mode encode --runs "${EPS[@]}" --out_dir $OFF/codes/$k > $OFF/logs/encode_$k.log 2>&1 & pids+=($!)
    echo "[rot] encode $k -> GPU ${G[$i]} pid $! ($(date '+%F %T'))"; i=$((i + 1)); done
  waitall "${pids[@]}" || { echo "[rot] encode failed"; exit 21; }
  $PY -I $T/rot_verify.py encode $MAN $MAN_SHA > $OFF/logs/encode_verify.log 2>&1 || { echo "[rot] encode verify FAILED"; exit 21; }; cap encode; echo "[rot] encode OK $(date '+%F %T')"; }
score() { gate score; [ -f $OFF/encode_ok.json ] || exit 22; [ ! -e $OFF/score ] || { echo "[rot] $OFF/score exists"; exit 4; }; mkdir -p $OFF/score; local pids=() k
  for k in nuswide flickr25k; do   # CURRENT stored codes: the two npz only, into new dirs next to the RO codes; bytes checked by the manifest sha
    mapfile -t CS < <(mf "print('\n'.join(r['stored_codes'] + ' ' + r['code_name'] for r in m['controls']['$k']))")
    for l in "${CS[@]}"; do set -- $l; mkdir $OFF/codes/$k/$2 || exit 22; cp $1/extract_query.npz $1/extract_db.npz $OFF/codes/$k/$2/ || exit 22
      for s in query db; do [ "$(sha256sum < $OFF/codes/$k/$2/extract_$s.npz | cut -d' ' -f1)" = "$(mf "print(m['files']['$1/extract_$s.npz'])")" ] || { echo "[rot] copy differs $2 $s"; exit 22; }; done; done; done
  for k in mscoco nuswide flickr25k; do
    mapfile -t EPS < <(mf "print('\n'.join([r['endpoint'] for r in m['targets']['$k']['runs']] + [r['endpoint'] for r in m['controls'].get('$k', [])]))")
    $EV timeout -k $KA 10800 $PY $ST/score_test_codes_gf.py --codes_dir $OFF/codes/$k --runs "${EPS[@]}" --out $OFF/score/score_${k}_gf.json --i_have_the_users_go > $OFF/logs/score_$k.log 2>&1 & pids+=($!); done
  waitall "${pids[@]}" || { echo "[rot] score failed"; exit 22; }
  $PY -I $T/rot_verify.py score $MAN $MAN_SHA > $OFF/logs/score_verify.log 2>&1 || { echo "[rot] score verify FAILED"; exit 22; }; cap score; echo "[rot] score OK $(date '+%F %T')"; }
compare() { gate compare; [ -f $OFF/score_ok.json ] || exit 23; [ ! -e $OFF/compare ] || { echo "[rot] $OFF/compare exists"; exit 4; }; mkdir -p $OFF/compare; : > $OFF/compare/no_baselines.txt; local pids=() k
  for k in mscoco nuswide flickr25k; do
    D=$(mf "print(m['targets']['$k']['dataset'])"); mapfile -t ON < <(mf "print('\n'.join('$OFF/codes/$k/' + r['code_name'] for r in m['targets']['$k']['runs']))")
    mapfile -t OF < <(mf "print('\n'.join('$OFF/codes/$k/' + r['code_name'] for r in m['controls'].get('$k', [])))")
    OFFARG=(); [ ${#OF[@]} -gt 0 ] && [ -n "${OF[0]}" ] && OFFARG=(--ours_off "${OF[@]}")
    $EV timeout -k $KA 10800 $PY $ST/terminal_compare.py --ours_on "${ON[@]}" "${OFFARG[@]}" --baselines $OFF/compare/no_baselines.txt --dataset $D \
      --gf_scores_json $OFF/score/score_${k}_gf.json --out $OFF/compare/compare_$k.json > $OFF/logs/compare_$k.log 2>&1 & pids+=($!); done
  waitall "${pids[@]}" || { echo "[rot] compare failed"; exit 23; }; cap compare; echo "[rot] compare OK $(date '+%F %T')"; }
interp() { gate interp; [ -f $OFF/score_ok.json ] && [ -d $OFF/compare ] || exit 26; [ ! -e $OFF/interp ] || { echo "[rot] $OFF/interp exists"; exit 4; }
  floor; gpufree $1; mkdir -p $OFF/interp; local pids=() k s
  $EV CUDA_VISIBLE_DEVICES=$1 timeout -k $KA 3600 $PY -I $T/rot_embed.py --pop official --released --out $OFF/interp/emb_coco_official.npz \
    > $OFF/logs/embed.log 2>&1 || { echo "[rot] embed failed"; exit 25; }; echo "[rot] embed OK $(date '+%F %T')"
  for x in "mscoco coco" "nuswide nus" "flickr25k flickr"; do set -- $x; k=$1; s=$2
    mapfile -t MA < <(models $k); [ ${#MA[@]} -ge 10 ] || { echo "[rot] $k: model list"; exit 26; }
    $EV timeout -k $KA 10800 $PY -I $T/rot_interp.py sr --ds $s --pop official --released "${MA[@]}" --out $OFF/interp/sr_$s.json > $OFF/logs/sr_$s.log 2>&1 & pids+=($!); done
  waitall "${pids[@]}" || { echo "[rot] SR failed"; exit 26; }; echo "[rot] SR OK $(date '+%F %T')"
  mapfile -t MA < <(models mscoco)
  $EV timeout -k $KA 3600 $PY -I $T/rot_interp.py cs --pop official --released --emb $OFF/interp/emb_coco_official.npz "${MA[@]}" --oracle \
    --out $OFF/interp/cs_coco.json > $OFF/logs/cs_coco.log 2>&1 || { echo "[rot] CS failed"; exit 27; }
  $PY -I $T/rot_verify.py interp $MAN $MAN_SHA > $OFF/logs/interp_verify.log 2>&1 || { echo "[rot] interp verify FAILED"; exit 28; }; cap interp; echo "[rot] interp OK $(date '+%F %T')"; }
table() { gate table; [ -f $OFF/interp_ok.json ] || exit 24; $EV $PY -I $T/rot_table.py > $OFF/logs/table.log 2>&1 || { echo "[rot] table failed"; exit 24; }; echo "[rot] table OK $(date '+%F %T')"; }
plan() {  # no child: resolve and print every argument the phases would use; the gate / static rehash official bytes (released sequence only)
  gate plan; $PY -I $T/rot_verify.py static $MAN $MAN_SHA || exit 3
  for k in nuswide flickr25k; do echo "ctrl $k: $(mf "print([r['endpoint'] for r in m['controls']['$k'] if r['seed'] == 42][0])")"; done
  for k in mscoco nuswide flickr25k; do
    mapfile -t EPS < <(mf "print('\n'.join(r['endpoint'] for r in m['targets']['$k']['runs']))"); echo "encode $k: ${#EPS[@]} endpoints"; printf '  %s\n' "${EPS[@]}"
    mapfile -t SE < <(mf "print('\n'.join([r['endpoint'] for r in m['targets']['$k']['runs']] + [r['endpoint'] for r in m['controls'].get('$k', [])]))"); echo "score $k: ${#SE[@]} runs"
    mapfile -t MA < <(models $k); echo "interp $k: $(( ${#MA[@]} / 2 )) models"; printf '  %s\n' "${MA[@]}" | grep -v -- '--model'; done
  echo "[rot] plan OK"; }
case ${1:-} in
plan) plan;;
all) read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }
  [ ! -e $OFF ] || { echo "[rot] $OFF exists; the stage runs once"; exit 4; }
  echo "[rot] start $(date '+%F %T')"; static; mkdir -p $OFF/logs; ctrl ${G[0]} ${G[1]}; encode ${G[0]} ${G[1]} ${G[2]}; score; compare; interp ${G[0]}; table
  ( cd / && sha256sum -c --quiet $T/PINS_ROT.txt ) && echo "[rot] post PIN OK" || { echo "[rot] post PIN broken"; exit 3; }
  echo "[rot] all OK $(date '+%F %T')";;
*) echo "usage: run_rot_official.sh all \"G1 G2 G3\" | plan"; exit 2;;
esac
