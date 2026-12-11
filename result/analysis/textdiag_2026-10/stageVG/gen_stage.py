"""stageVG preparation (2026-11-05; decision_validation_gaps_20261105). Fixes the 18 existing validation checkpoints, the 24 commands and new outputs, checks recipe, training seed vs split seed, and ON / OFF row, caption, axis and vocabulary identity on all 9 pairs from existing metadata and stored outputs. Reads checkpoints for digests only. No scorer, no official test, no stageT access. Stops on any mismatch."""
import glob, hashlib, json, os, re, shlex, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); RES = "/home/yschoi/GroundedDNA/result"; PB = os.path.join(TD, "stageRA", "postbio")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
def rep(t, a, b, n=1):
    assert t.count(a) == n, (a[:90], t.count(a)); return t.replace(a, b)
def args_of(d):
    a = {}
    for line in open(os.path.join(d, "args.txt")):
        m = re.match(r"^([A-Za-z0-9_]+)-+(.*)$", line.strip())
        if m:
            a[m.group(1)] = m.group(2)
    return a
REFS = json.load(open(os.path.join(TD, "stagePCR", "refs.json")))
G = {"coco_T10W15": ("td1_coco_S2cK64G0OFFW15_N44", "e044", "44", "MSCOCO", lambda s: os.path.join(TD, "stageRA", "ctlw", "out", "decoding", f"coco_OFFW15_s{s}.json")),
     "nus_base": ("td1_nus_S2cK64G0OFF_N9", "e009", "9", "NUSWIDE", lambda s: os.path.join(PB, "decoding_BIOG", "nus", f"nuswide_setting1_td1_nus_S2cK64G0OFF_N9_s{s}__e009.json")),
     "flickr25k_base": ("td1_flickr_S2condK64G0OFF_N9", "e009", "9", "Flickr25k", lambda s: os.path.join(PB, "decoding_BIOG", "flickr25k", f"flickr25k_setting1_td1_flickr_S2condK64G0OFF_N9_s{s}__e009.json"))}
SEEDS = (42, 43, 44); SAME = ("val_split_seed", "val_split_ratio", "dataset", "selection_mode", "hash_target_mode", "use_gumbel_softmax", "num_semantic_parts", "num_codebooks", "stop_after_epoch", "random_seed")
IDENT = ("caption_file", "caption_sha256", "n_train", "n_heldout", "axes", "vocab_sizes", "vocab_head", "alpha", "min_support", "dataset"); ROWS = ("image_ids.json", "opt_train_rows.npy", "source_rows.npy", "train_all_rows.npy", "visual_global.f16.npy")
PIN = {"stageRA/postbio_score.py": "8ab862b1", "stagePD/offline_mideval.py": "b0c4af1b", "stagePD/codon_word_decoding.py": "3e84849e", "stageRA/collision_decomp.py": "bb1dc68e", "stageRA/slot_aware_projection.py": "a490b42f"}
for f, p in PIN.items():
    assert sha(os.path.join(TD, f)).startswith(p), f
out = {"pairs": {}, "stored_identity_differences": []}; jobs = []
for g, (ot, e, stop, ds, stored) in G.items():
    for s in SEEDS:
        ref = REFS[f"{g}|{s}"]; on = ref["run_dir"]; m = glob.glob(os.path.join(RES, f"*_{ot}_s{s}+bs+64+e+60+proj_lr+0.001")); assert len(m) == 1, (ot, s, m); off = m[0]; assert ref["epoch"] == e
        A, B = args_of(on), args_of(off); rec = {"seed": s, "epoch": e}
        for name, d, a, tag, text_off in (("CURRENT", on, A, ref["parent_tag"], "False"), ("OFF", off, B, f"{ot}_s{s}", "True")):
            ck = os.path.join(d, "epoch_ckpt", e, "model_state_dict.pth"); ri = json.load(open(os.path.join(d, "run_identity.json")))
            assert a["tag"] == f"['{tag}']" and a["random_seed"] == str(s) and a["val_split_seed"] == "42" and a["val_split_ratio"] == "0.1" and a["dataset"] == ds and a["stop_after_epoch"] == stop and a["disable_text_supervision"] == text_off and a["hash_target_mode"] == "siglip_cos" and a["use_gumbel_softmax"] == "False" and a["num_semantic_parts"] == "5" and a["num_codebooks"] == "5" and a["selection_mode"] == "select", (name, g, s)
            assert ri["seed"] == s and ri["val_split_seed"] == 42 and ri["val_split_ratio"] == 0.1 and ri["dataset"] == ds, (name, g, s, ri)
            rec[name] = {"run_dir": d, "tag": tag, "ckpt_dir": os.path.dirname(ck), "ckpt_sha256": sha(ck), "ckpt_bytes": os.path.getsize(ck), "args_sha256": sha(os.path.join(d, "args.txt")), "cache": a["siglip2_feature_cache_dir"], "training_seed": s, "val_split_seed": 42}
        assert all(A[k] == B[k] for k in SAME), (g, s, [k for k in SAME if A[k] != B[k]])
        rec["args_differing_on_vs_off"] = sorted(k for k in set(A) | set(B) if A.get(k) != B.get(k) and k not in ("date", "save_result_path", "save_log_path", "save_model_state_path", "tag"))
        ca, cb = rec["CURRENT"]["cache"], rec["OFF"]["cache"]; rec["row_files"] = {f: sha(os.path.join(ca, f)) for f in ROWS}
        for f in ROWS:
            assert rec["row_files"][f] == sha(os.path.join(cb, f)), (g, s, f)
        rec["has_text_same"] = sha(os.path.join(ca, "has_text.bool.npy")) == sha(os.path.join(cb, "has_text.bool.npy"))
        a_, b_ = json.load(open(stored(s))), json.load(open(ref["hash0_decoder"])); diff = [x for x in IDENT if a_.get(x) != b_.get(x)]
        assert ot in str(a_.get("result_dir")) and f"_s{s}+" in str(a_.get("result_dir")), (g, s)
        rec["stored_off_decoder"] = stored(s); rec["stored_off_decoder_sha256"] = sha(stored(s)); rec["identity_fields_differing_stored_off_vs_hash0_on"] = diff
        if diff:
            out["stored_identity_differences"].append((g, s, diff))
        rec["outputs"] = {"V1": f"out/collision/{g}_s{s}.json", "V3": f"out/decoding_off/{g}_OFF_s{s}.json"}; jobs.append(f"V1 {g} {s} {rec['CURRENT']['ckpt_dir']}"); jobs.append(f"V3 {g} {s} {rec['OFF']['ckpt_dir']}")
        if g != "coco_T10W15":
            rec["outputs"]["V2"] = f"out/mideval/{g}_OFF_s{s}.json"; jobs.append(f"V2 {g} {s} {rec['OFF']['ckpt_dir']}")
        out["pairs"][f"{g}|{s}"] = rec
assert len(jobs) == 24 and len({j.split()[3] for j in jobs}) == 18, (len(jobs), len({j.split()[3] for j in jobs}))
json.dump(out, open(os.path.join(HERE, "inputs.json"), "w"), indent=1); open(os.path.join(HERE, "jobs.txt"), "w").write("\n".join(jobs) + "\n")
# runner: scorer forms and helpers verbatim from the pinned PCR runner; only the timeout becomes the time left in the 60-minute bound
old = open(os.path.join(TD, "stagePCR", "run_pcr.sh")).read().split("\n")
def one(p):
    m = [l for l in old if l.startswith(p)]; assert len(m) == 1, p; return m[0]
cfg = [l for l in old if l.startswith("cfg() ") or l.startswith("  nus) REF=") or l.startswith("  flickr25k) REF=")]; assert len(cfg) == 3
mid = rep(one("    mideval) "), "timeout 7200 nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;", 'timeout --kill-after=30 "$left" nice -n 10 $ENVR $PY stageRA/postbio_score.py --mode BIOG -- stagePD/offline_mideval.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1; r=$?;;').replace("    mideval) ", "    V2) o=$O/out/mideval; n=${g}_OFF_s$s; mkdir -p $o; ")
col = rep(one("    collision) "), "timeout 3600 nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1;;", 'timeout --kill-after=30 "$left" nice -n 10 $ENVR $PY stageRA/collision_decomp.py --result_dir $d --out $o/$n.json > $o/$n.log 2>&1; r=$?;;').replace("    collision) ", "    V1) o=$O/out/collision; n=${g}_s$s; mkdir -p $o; ")
dl = [l for l in old if "stagePD/codon_word_decoding.py" in l]; assert len(dl) == 1
dec = rep(dl[0].strip(), 'timeout 3600 nice -n 10 env PYTHONHASHSEED=0 $ENVR $PY stageRA/postbio_score.py', 'timeout --kill-after=30 "$left" nice -n 10 env PYTHONHASHSEED=0 $ENVR $PY stageRA/postbio_score.py'); assert dec.endswith('>> "$o/$n.log" 2>&1; r=$?')
body = r'''#!/usr/bin/env bash
# VG: 24 CPU scorer calls on 18 existing validation checkpoints (2026-11-05; decision_validation_gaps_20261105; PREREGISTRATION.md here). Exits with the failing status.
#   run_vg.sh preflight   pins, 18 input digests, no earlier output, /home above 4100 MiB
#   run_vg.sh all         preflight -> V1 (9), V2 (6), V3 (9), at most 12 at once, 4 threads each, GPU hidden -> counts -> summarize_vg.py. One pass, no retry. 60-minute bound.
# No training, no GPU, no official test, no refit, no stageT access. New outputs only under stageVG/out; nothing moved, deleted or overwritten.
set -u
TD=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10; cd $TD || exit 90
PYB=/home/yschoi/.conda/envs/dna_hashing/bin; PY=$PYB/python; C=/home/yschoi/gdna_cache_dense; O=$TD/stageVG; K=$O; mkdir -p $O/out
REPLY=/home/yschoi/GroundedDNA/docs/research_supervision_20261031/experiment_reply.txt; STATE=$TD/STATE.md
ENVR="env -u PYTHONPATH -u POSTBIO_DUMP OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5"
note() { local now; now=$(date '+%Y-%m-%d %H:%M KST'); printf '\n=== %s — [status only, no scientific claim] stageVG: %s ===\n' "$now" "$1" >> $REPLY; printf '%s\n' "- $now: stageVG: $1" >> $STATE; }
@CFG@
# one call: not started past the bound or at the /home floor; each call records its own status once
job() { local k=$1 g=$2 s=$3 d=$4 o n r left fm; left=$(( T0 + 3600 - $(date +%s) )); fm=$(( $(df -k --output=avail /home | tail -1) / 1024 ))
  if [ "$left" -le 0 ]; then echo "124|$k|$g|$s|not started: past the 60-minute bound" >> $O/out/exit_status.txt; return 1; fi
  if [ "$fm" -le 4100 ]; then echo "75|$k|$g|$s|not started: /home $fm MiB" >> $O/out/exit_status.txt; return 1; fi
  case $k in
@V1@
@V2@
    V3) o=$O/out/decoding_off; n=${g}_OFF_s$s; mkdir -p $o; cfg ${g%%_*}; echo "[hash] PYTHONHASHSEED=0" > "$o/$n.log"
      @V3@;;
    *) r=2;;
  esac
  echo "$r|$k|$g|$s|$(date '+%F %T')" >> $O/out/exit_status.txt; return $r; }
export -f job cfg; export PY C O ENVR TD
pf() { ( cd $K && sha256sum -c --quiet PINS.txt ) || { echo "pins broken"; return 1; }
  [ ! -e $O/out/exit_status.txt ] || { echo "earlier stageVG output exists"; return 1; }
  [ "$(find $O/out -name '*.json' | wc -l)" -eq 0 ] || { echo "earlier stageVG json exists"; return 1; }
  env -u PYTHONPATH $PY $O/summarize_vg.py --check-inputs || { echo "input digests differ"; return 1; }
  fm=$(( $(df -k --output=avail /home | tail -1) / 1024 )); [ "$fm" -gt 4100 ] || { echo "/home $fm MiB <= 4100"; return 1; }
  echo "preflight ok: 24 jobs, /home free $fm MiB"; }
rc=0
case ${1:-} in
preflight) pf || rc=1;;
all)
  pf || { note "preflight failed; nothing started"; exit 1; }
  export T0=$(date +%s); note "24 CPU scorer calls started"
  xargs -P 12 -L 1 bash -c 'job "$0" "$1" "$2" "$3"' < $O/jobs.txt || rc=1
  n1=$(ls $O/out/collision/*.json 2>/dev/null | wc -l); n2=$(ls $O/out/mideval/*.json 2>/dev/null | wc -l); n3=$(ls $O/out/decoding_off/*.json 2>/dev/null | wc -l); echo "outputs: V1 $n1 of 9, V2 $n2 of 6, V3 $n3 of 9"; [ "$n1" -eq 9 ] && [ "$n2" -eq 6 ] && [ "$n3" -eq 9 ] || rc=1
  n=$(wc -l < $O/out/exit_status.txt); z=$(grep -c '^0|' $O/out/exit_status.txt); echo "exit statuses: $z zero of $n recorded (24 expected)"; [ "$n" -eq 24 ] && [ "$z" -eq 24 ] || rc=1
  env -u PYTHONPATH $PY $O/summarize_vg.py || rc=1
  note "runner finished rc=$rc in $(( $(date +%s) - T0 )) s; summary stageVG/SUMMARY_VG.md; log /data/yschoi/gdna_p3exec_authority/runs/vg_cells.log";;
*) echo "usage: run_vg.sh preflight | all"; exit 2;;
esac
echo "run_vg ${1:-} rc=$rc $(date '+%F %T')"; exit "$rc"
'''
for k, v in (("@CFG@", "\n".join(cfg)), ("@V1@", col), ("@V2@", mid), ("@V3@", dec)):
    assert body.count(k) == 1, k; body = body.replace(k, v)
open(os.path.join(HERE, "run_vg.sh"), "w").write(body)
print("inputs 18, jobs 24; stored identity differences:", out["stored_identity_differences"]); print("has_text same by dataset:", {g: out["pairs"][f"{g}|42"]["has_text_same"] for g in G}); print("args differing on vs off, coco s42:", len(out["pairs"]["coco_T10W15|42"]["args_differing_on_vs_off"]), "nus s42:", len(out["pairs"]["nus_base|42"]["args_differing_on_vs_off"]))
