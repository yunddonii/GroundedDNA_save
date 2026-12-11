"""Generate the PCM runner, chain, monitor, probe and commands from the V1 files by exact replacements (2026-11-05), so shared lines stay byte-identical. Nothing is run here."""
import os, shlex
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); V1 = os.path.join(TD, "stageV1"); V6 = os.path.join(TD, "stageV6")
def rep(t, a, b, n=1):
    assert t.count(a) == n, (a[:70], t.count(a)); return t.replace(a, b)
ROUTE = "/data/yschoi/gdna_fixedh_route/pcm"
# commands
PAR = {"coco": ("cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "pcm_rel_coco.npz"), "nus": ("cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "td1_nus_V6fK64apG0PS{a}_N9_s42", "pcm_rel_nus.npz"), "flickr": ("cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd", "td1_flickr_V6fK64apG0PS{a}_N9_s42", "pcm_rel_flickr25k.npz")}
os.makedirs(os.path.join(HERE, "cmds"), exist_ok=True)
def build(tok, tag, mode, rel, stop=None):
    assert tok[:2] == ["python", "train_siglip2.py"]; t = list(tok[2:]); t[t.index("--tag") + 1] = tag
    if stop is not None:
        t[t.index("--stop_after_epoch") + 1] = str(stop); t += ["--eval_every", "1"]
    return ["python", os.path.join(HERE, "pcm_entry.py"), "--mode", mode, "--relation", os.path.join(HERE, "relation", rel), "--route", ROUTE, "--", "train_siglip2.py"] + t
for ds, (rel, tag, r) in PAR.items():
    tok = shlex.split(open(os.path.join(V6, rel)).read())
    for arm, mode in (("PCM0", "p0"), ("PCM1", "p1")):
        n = build(tok, tag.format(a=arm), mode, r); body = n[10:]; assert [i for i, (x, y) in enumerate(zip(tok[2:], body)) if x != y] == [tok[2:].index("--tag") + 1] and len(body) == len(tok) - 2, ds
        open(os.path.join(HERE, "cmds", tag.format(a=arm) + ".cmd"), "w").write(" ".join(n) + "\n")
tok = shlex.split(open(os.path.join(V6, PAR["flickr"][0])).read())
for arm, mode in (("PCM0SMK", "p0"), ("PCM1SMK", "p1")):
    t = f"td1_flickr_V6fK64apG0PS{arm}_s42"; open(os.path.join(HERE, "cmds", t + ".cmd"), "w").write(" ".join(build(tok, t, mode, "pcm_rel_flickr25k.npz", 1)) + "\n")
# smoke probe: same observation code, the PCM entry and its arguments
t = open(os.path.join(V1, "smoke_probe.py")).read()
t = rep(t, '"""V1 smoke input probe (decision_d1_completed_v1_conditional_20261105 section 3B).', '"""PCM smoke input probe, generated from stageV1/smoke_probe.py (the only change: the entry check).')
t = rep(t, 'assert os.path.basename(rest[0]) in ("v1_entry.py", "storage_entry.py") and (os.path.basename(rest[0]) == "v1_entry.py") == (expect == "clean"), rest[0]', 'assert os.path.basename(rest[0]) == "pcm_entry.py" and expect == "clean", rest[0]')
open(os.path.join(HERE, "smoke_probe.py"), "w").write(t)
# monitor
t = open(os.path.join(V1, "monitor_v1.sh")).read()
for a, b in (("# T2-V1 resource monitor (decision_d1_completed_v1_conditional_20261105 section 3C; copy of the SGP monitor).", "# PCM resource monitor (copy of the V1 monitor; own alert 2800 / pause 3000 MiB on the /data route, proposed for 2 smokes + 6 cells; /home thresholds unchanged)."),
             ("the /data v1 route + stageV1", "the /data pcm route + stagePCM"), ("V1C_N<e>_s42, V1CSMK1_s42, V1IDSMK1_s42 or stageV1/out/, which covers the two CURRENT decoder calls", "PCM0 / PCM1 tags or stagePCM/out/"), ("runs/v1_cells.status exists", "runs/pcm_cells.status exists"),
             ("/textdiag_2026-10/stageV1;", "/textdiag_2026-10/stagePCM;"), ("runs/v1_cells.status", "runs/pcm_cells.status"), ("du -sbc /data/yschoi/gdna_fixedh_route/v1 $K", "du -sbc /data/yschoi/gdna_fixedh_route/pcm $K"), ('"python.*(V1C_N[0-9]+_s42|V1CSMK1_s42|V1IDSMK1_s42|stageV1/out/)"', '"python.*(PCM0|PCM1|stagePCM/out/)"'), ("v1_cells finished", "pcm_cells finished"),
             ("[ \"$ob\" -ge $((2000 * 1048576)) ]", "[ \"$ob\" -ge $((3000 * 1048576)) ]"), ("[ \"$ob\" -ge $((1800 * 1048576)) ]", "[ \"$ob\" -ge $((2800 * 1048576)) ]")):
    t = rep(t, a, b)
t = t.replace("ALERT at free <= 4500 MiB or footprint >= 1800 MiB", "ALERT at free <= 4500 MiB or footprint >= 2800 MiB").replace("at free <= 4100 MiB or footprint >= 2000 MiB", "at free <= 4100 MiB or footprint >= 3000 MiB")
t = rep(t, 'echo "$now monitor timeout" >> $L; exit 0;', 'pids=$(pgrep -f "python.*(PCM0|PCM1|stagePCM/out/)" | tr \'\\n\' \' \'); [ -n "$pids" ] && kill -STOP $pids; echo "$now MONITOR 3 h LIMIT: PAUSED pids=[$pids]; not left unattended; report" | tee -a $L > $P; exit 0;')
assert "v1_" not in t and "stageV1" not in t; open(os.path.join(HERE, "monitor_pcm.sh"), "w").write(t)
# runner
t = open(os.path.join(V1, "run_v1.sh")).read()
HEAD = t.split("set -u\n", 1)[0]
t = t.replace(HEAD, '''#!/usr/bin/env bash
# PCM screen (2026-11-05; pcmepp_adaptation_review_20261105; PREREGISTRATION.md here). Generated from the V1 runner. Exits with the failing status. Nothing here runs without the supervision's execution decision.
#   run_pcm.sh preflight "<6 gpus>"   pins, no earlier status / run dir, monitor alive, GPUs idle, /home >= 4120 MiB, /data >= 8000 MiB, start deadline 2026-11-06 12:30 KST
#   run_pcm.sh smoke <gpu>            PCM0 then PCM1 two-epoch Flickr smoke, same GPU, sequential, each under smoke_probe.py -> summarize_pcm.py --check-smoke
#   run_pcm.sh all "<6 gpus>"         refuses without out/smoke_ok.json -> 6 cells (3 datasets x PCM0, PCM1, seed 42) -> --check-cells -> 24 scorers -> summarize_pcm.py
# Run dirs on /data/yschoi/gdna_fixedh_route/pcm/result. Decoding AP always PYTHONHASHSEED=0. No test, terminal or pin access; nothing moved or deleted; one pass, no retry.
''')
for a, b in (("O=$TD/stageV1; K=$O; RR=/data/yschoi/gdna_fixedh_route/v1/result", "O=$TD/stagePCM; K=$O; RR=/data/yschoi/gdna_fixedh_route/pcm/result"), ("ST=/data/yschoi/gdna_p3exec_authority/runs/v1_cells.status", "ST=/data/yschoi/gdna_p3exec_authority/runs/pcm_cells.status"),
             ("TS=td1_flickr_V6fK64apG0PSV1CSMK1_s42; TC=td1_flickr_V6fK64apG0PSV1IDSMK1_s42", "TS=td1_flickr_V6fK64apG0PSPCM0SMK_s42; TC=td1_flickr_V6fK64apG0PSPCM1SMK_s42"),
             ('tag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15V1C_N44_s42;; nus) echo td1_nus_V6fK64apG0PSV1C_N9_s42;; flickr25k) echo td1_flickr_V6fK64apG0PSV1C_N9_s42;; esac; }', 'tag() { case $1 in coco) echo td1_coco_V6c1fK64apG0PSLT10W15$2_N44_s42;; nus) echo td1_nus_V6fK64apG0PS$2_N9_s42;; flickr25k) echo td1_flickr_V6fK64apG0PS$2_N9_s42;; esac; }'),
             ('score() { local ds=$1 k=$2 n d o; n=$(grp $ds)_s42\n  if [ "$k" = curdec ]; then dec0 $ds "$(curd $ds)" $O/out/hs0/CURRENT/decoding; return $?; fi\n  d=$(rdir $(tag $ds)) || return 1; d=$d/epoch_ckpt/$(ep $ds); cfg $ds; o=$O/out/V1C/$k; mkdir -p $o', 'score() { local ds=$1 k=$2 arm=$3 n d o; n=$(grp $ds)_s42\n  d=$(rdir $(tag $ds $arm)) || return 1; d=$d/epoch_ckpt/$(ep $ds); cfg $ds; o=$O/out/$arm/$k; mkdir -p $o'),
             ('[ "$(ls -d $RR/*V1C* $RR/*V1ID* 2>/dev/null | wc -l)" -eq 0 ] || { echo "a V1 run dir already exists"; exit 1; }', '[ "$(ls -d $RR/*PCM* 2>/dev/null | wc -l)" -eq 0 ] || { echo "a PCM run dir already exists"; exit 1; }'),
             ('earlier stageV1 output exists', 'earlier stagePCM output exists'), ('pgrep -f "stageV1/monitor_v1.sh"', 'pgrep -f "stagePCM/monitor_pcm.sh"'), ('[ "$fd" -ge 5000 ] || { echo "/data free $fd MiB < 5000"; exit 1; }', '[ "$fd" -ge 8000 ] || { echo "/data free $fd MiB < 8000"; exit 1; }'),
             ('read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }\n  ( cd $K', 'read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }\n  ( cd $K'),
             ('read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }\n  [ -s $O/out/smoke_ok.json ]', 'read -ra G <<< "${2:-}"; [ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }\n  [ -s $O/out/smoke_ok.json ]'),
             ('note "smoke passed; launching 3 full cells on GPUs ${G[*]}"', 'note "smoke passed; launching 6 cells on GPUs ${G[*]}"'),
             ('for ds in coco nus flickr25k; do tmo=3600; [ $ds = coco ] && tmo=10800; cell ${G[$i]} $(tag $ds) $tmo & pids+=($!); i=$((i + 1)); done', 'for arm in PCM0 PCM1; do for ds in coco nus flickr25k; do tmo=3600; [ $ds = coco ] && tmo=10800; cell ${G[$i]} $(tag $ds $arm) $tmo & pids+=($!); i=$((i + 1)); done; done'),
             ('J=$O/jobs_v1.txt; : > $J\n    for ds in coco nus flickr25k; do for k in mideval decoding near collision; do echo "$ds $k" >> $J; done; done; echo "nus curdec" >> $J; echo "coco curdec" >> $J\n    xargs -P 12 -L 1 bash -c \'score "$0" "$1"\' < $J || rc=1', 'J=$O/jobs_pcm.txt; : > $J\n    for arm in PCM0 PCM1; do for ds in coco nus flickr25k; do for k in mideval decoding near collision; do echo "$ds $k $arm" >> $J; done; done; done\n    xargs -P 12 -L 1 bash -c \'score "$0" "$1" "$2"\' < $J || rc=1'),
             ('for k in mideval decoding near collision; do n=0; for ds in coco nus flickr25k; do [ -s $O/out/V1C/$k/$(grp $ds)_s42.json ] && n=$((n + 1)); done; echo "scored $k: $n of 3"; [ $n -eq 3 ] || rc=1; done\n    n=0; for ds in nus coco; do [ -s $O/out/hs0/CURRENT/decoding/$(grp $ds)_s42.json ] && n=$((n + 1)); done; echo "CURRENT decoder hash 0: $n of 2"; [ $n -eq 2 ] || rc=1\n    n=$(wc -l < $O/out/decoder_calls.txt); echo "decoder calls: $n (budget 5)"; [ "$n" -eq 5 ] || rc=1',
              'for k in mideval decoding near collision; do n=0; for arm in PCM0 PCM1; do for ds in coco nus flickr25k; do [ -s $O/out/$arm/$k/$(grp $ds)_s42.json ] && n=$((n + 1)); done; done; echo "scored $k: $n of 6"; [ $n -eq 6 ] || rc=1; done\n    n=$(wc -l < $O/out/decoder_calls.txt); echo "decoder calls: $n (budget 6)"; [ "$n" -eq 6 ] || rc=1'),
             ('$O/smoke_probe.py --expect aug0 --out $P/$TC.json --', '$O/smoke_probe.py --expect clean --out $P/$TC.json --'), ('$O/summarize_v1.py --check-smoke', '$O/summarize_pcm.py --check-smoke'), ('$O/summarize_v1.py --check-cells', '$O/summarize_pcm.py --check-cells'), ('$O/summarize_v1.py || rc=1', '$O/summarize_pcm.py || rc=1'),
             ('summary (if rc 0): stageV1/SUMMARY_V1.md; log /data/yschoi/gdna_p3exec_authority/runs/v1_cells.log', 'summary (if rc 0): stagePCM/SUMMARY_PCM.md; log /data/yschoi/gdna_p3exec_authority/runs/pcm_cells.log'), ('usage: run_v1.sh preflight \\"<g> <g> <g>\\" | smoke <gpu> | all \\"<g> <g> <g>\\"', 'usage: run_pcm.sh preflight \\"<6 gpus>\\" | smoke <gpu> | all \\"<6 gpus>\\"'), ('echo "run_v1 ${1:-} rc=$rc', 'echo "run_pcm ${1:-} rc=$rc'), ('stageV1: %s ===', 'stagePCM: %s ==='), ('- $now: stageV1: $1', '- $now: stagePCM: $1')):
    t = rep(t, a, b)
# the CURRENT decoder helper is unused here: keep hash-0 outputs from stageV1 and SGP
c = [l for l in t.split("\n") if l.startswith("curd() ")]; assert len(c) == 1; t = t.replace(c[0] + "\n", ""); t = rep(t, "export -f tag ep grp rdir curd cfg score dec0", "export -f tag ep grp rdir cfg score dec0")
assert "V1C" not in t and "stageV1" not in t and "v1_" not in t.replace("run_v1", ""), [l for l in t.split("\n") if "V1C" in l or "stageV1" in l][:3]
open(os.path.join(HERE, "run_pcm.sh"), "w").write(t)
t = open(os.path.join(V1, "run_v1_chain.sh")).read()
for a, b in (("# T2-V1 orchestration (decision_d1_completed_v1_conditional_20261105 section 4): preflight -> smoke on the first GPU -> full cells ONLY if each previous step exits 0.", "# PCM orchestration, generated from the V1 chain: preflight -> smoke on the first GPU -> 6 cells ONLY if each previous step exits 0."),
             ('run_v1_chain.sh "<gA> <gB> <gC>"', 'run_pcm_chain.sh "<6 gpus>"'), ("/stageV1\n", "/stagePCM\n"), ('[ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }', '[ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }')):
    t = rep(t, a, b)
t = t.replace("run_v1.sh", "run_pcm.sh").replace("v1_cells", "pcm_cells").replace("stageV1:", "stagePCM:"); assert "stageV1" not in t, [l for l in t.split("\n") if "stageV1" in l]
open(os.path.join(HERE, "run_pcm_chain.sh"), "w").write(t)
print("generated")
