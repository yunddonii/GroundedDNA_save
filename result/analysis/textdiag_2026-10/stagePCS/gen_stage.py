"""Generate stagePCS from stagePCM by exact replacements (2026-11-05; decision_pcm_completed_scale_followup_20261105), so shared lines stay byte-identical. stagePCM is read only. Nothing is run here."""
import hashlib, json, os, shlex, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); PM = os.path.join(TD, "stagePCM"); V6 = os.path.join(TD, "stageV6"); ROUTE = "/data/yschoi/gdna_fixedh_route/pcs"
def rep(t, a, b, n=1):
    assert t.count(a) == n, (a[:80], t.count(a)); return t.replace(a, b)
# coefficients: from the original PCM1 full runs' recorded first-batch ratios; must equal the decision's table exactly
TABLE = {"MSCOCO": (5.53743839263916, 3.308793783187866, 0.18058891658808993, 0.30222493921532556), "NUSWIDE": (7.157240867614746, 4.06370735168457, 0.1397186455642179, 0.24608071237842946), "Flickr25k": (6.973828315734863, 4.611257076263428, 0.1433932633161798, 0.2168606051368351)}
TAGS = {"MSCOCO": "td1_coco_V6c1fK64apG0PSLT10W15PCM1_N44_s42", "NUSWIDE": "td1_nus_V6fK64apG0PSPCM1_N9_s42", "Flickr25k": "td1_flickr_V6fK64apG0PSPCM1_N9_s42"}
import glob
for ds, (rl, rt, gl, gt) in TABLE.items():
    d = glob.glob(f"/data/yschoi/gdna_fixedh_route/pcm/result/*_{TAGS[ds]}+bs+64+e+60+proj_lr+0.001"); assert len(d) == 1, d
    gr = json.load(open(os.path.join(d[0], "pcm_stats.json")))["grad_ratio"]
    assert gr["local"]["ratio"] == rl and gr["text"]["ratio"] == rt, (ds, gr); assert 1.0 / rl == gl and 1.0 / rt == gt, (ds, 1.0 / rl, 1.0 / rt)
json.dump({"rule": "gamma_path = 1 / original PCM1 first-batch gradient ratio of that path", "table": {k: {"R_local": v[0], "R_text": v[1], "gamma_local": v[2], "gamma_text": v[3]} for k, v in TABLE.items()}}, open(os.path.join(HERE, "gamma.json"), "w"), indent=1)
# core: two insertion sites only
t = open(os.path.join(PM, "pcm_core.py")).read()
t = rep(t, '"""PCM core (2026-11-05; pcmepp_adaptation_review_20261105 sections C-F; PROPOSAL, nothing run). Our application hypothesis, not a reproduction of PCME++.', '"""PCS core (2026-11-05; decision_pcm_completed_scale_followup_20261105): stagePCM/pcm_core.py with two constant multipliers on the new BCE terms: local gamma_local * BCE_local_m + VIB_local_m; text gamma_text * BCE_text_m + VIB_text_m. Global term, VIB, heads, masks, a, b unchanged. Our application hypothesis, not a reproduction of PCME++.')
t = rep(t, '"capture": None, "grad_ratio": {}}', '"capture": None, "grad_ratio": {}, "gamma": {"local": None, "text": None}}')
t = rep(t, 'term = pair_loss(mu, mu, pos, neg, a, s, s, _stat("local", k + 1))', 'term = STATE["gamma"]["local"] * pair_loss(mu, mu, pos, neg, a, s, s, _stat("local", k + 1))')
t = rep(t, 'term = pair_loss(i_n[:, k], t_n[:, k], pos, neg, a, s1, s2, _stat("text", k + 1))', 'term = STATE["gamma"]["text"] * pair_loss(i_n[:, k], t_n[:, k], pos, neg, a, s1, s2, _stat("text", k + 1))')
t = rep(t, '"a": STATE["a"], "S0": S0,', '"a": STATE["a"], "gamma": STATE["gamma"], "S0": S0,')
open(os.path.join(HERE, "pcm_core.py"), "w").write(t)
# overlays: byte-identical copies
for n in ("train_siglip2.py", "loss_siglip2.py"):
    shutil.copyfile(os.path.join(PM, "overlay", n), os.path.join(HERE, "overlay", n))
# entry
t = open(os.path.join(PM, "pcm_entry.py")).read()
t = rep(t, '"""PCM entry (2026-11-05; PROPOSAL, not run). stageFNE/fne_entry.py pattern + the storage route of stageV6/fixed_sgp_lr05/storage_entry.py.\n  pcm_entry.py --mode p0|p1 --relation REL.npz --route /data/... -- train_siglip2.py <args...>', '"""PCS entry (2026-11-05): stagePCM/pcm_entry.py, mode p1 only, with the two multipliers from gamma.json for the dataset in the command.\n  pcs_entry.py --mode p1 --relation REL.npz --route /data/... -- train_siglip2.py <args...>')
t = rep(t, 'assert argv[:1] == ["--mode"] and argv[1] in ("p0", "p1") and', 'assert argv[:1] == ["--mode"] and argv[1] == "p1" and')
t = rep(t, 'pcm_core.STATE.update(mode=mode, rel=rel, rel_path=os.path.realpath(rpath))\n', 'pcm_core.STATE.update(mode=mode, rel=rel, rel_path=os.path.realpath(rpath))\nGT = json.load(open(os.path.join(HERE, "gamma.json")))["table"][argv[argv.index("--dataset") + 1]]; pcm_core.STATE["gamma"].update(local=GT["gamma_local"], text=GT["gamma_text"])\n')
t = rep(t, 'print(f"[pcm] mode={mode} relation=', 'print(f"[pcm] gamma local={GT[\'gamma_local\']} text={GT[\'gamma_text\']}; mode={mode} relation=')
t = rep(t, 'info = {"mode": mode, "relation": rpath,', 'info = {"mode": mode, "gamma": pcm_core.STATE["gamma"], "relation": rpath,')
open(os.path.join(HERE, "pcs_entry.py"), "w").write(t)
# probe
t = open(os.path.join(PM, "smoke_probe.py")).read(); t = rep(t, 'assert os.path.basename(rest[0]) == "pcm_entry.py" and expect == "clean", rest[0]', 'assert os.path.basename(rest[0]) == "pcs_entry.py" and expect == "clean", rest[0]'); open(os.path.join(HERE, "smoke_probe.py"), "w").write(t)
# commands
PAR = {"coco": ("cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "td1_coco_V6c1fK64apG0PSLT10W15PCS1_N44_s42", "pcm_rel_coco.npz"), "nus": ("cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "td1_nus_V6fK64apG0PSPCS1_N9_s42", "pcm_rel_nus.npz"), "flickr": ("cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd", "td1_flickr_V6fK64apG0PSPCS1_N9_s42", "pcm_rel_flickr25k.npz")}
def build(tok, tag, rel, stop=None):
    t = list(tok[2:]); t[t.index("--tag") + 1] = tag
    if stop is not None:
        t[t.index("--stop_after_epoch") + 1] = str(stop); t += ["--eval_every", "1"]
    return ["python", os.path.join(HERE, "pcs_entry.py"), "--mode", "p1", "--relation", os.path.join(PM, "relation", rel), "--route", ROUTE, "--", "train_siglip2.py"] + t
for ds, (rel, tag, r) in PAR.items():
    tok = shlex.split(open(os.path.join(V6, rel)).read()); n = build(tok, tag, r); body = n[10:]; assert [i for i, (x, y) in enumerate(zip(tok[2:], body)) if x != y] == [tok[2:].index("--tag") + 1] and len(body) == len(tok) - 2, ds
    open(os.path.join(HERE, "cmds", tag + ".cmd"), "w").write(" ".join(n) + "\n")
tok = shlex.split(open(os.path.join(V6, PAR["flickr"][0])).read()); SM = "td1_flickr_V6fK64apG0PSPCS1SMK_s42"; open(os.path.join(HERE, "cmds", SM + ".cmd"), "w").write(" ".join(build(tok, SM, "pcm_rel_flickr25k.npz", 1)) + "\n")
# monitor: alert 1800 / pause 2000 on this pilot; /home unchanged; 3 h pause
t = open(os.path.join(PM, "monitor_pcm.sh")).read()
t = rep(t, "# PCM resource monitor (copy of the V1 monitor; own alert 2800 / pause 3000 MiB on the /data route, proposed for 2 smokes + 6 cells; /home thresholds unchanged).", "# PCS resource monitor (copy of the PCM monitor; own alert 1800 / pause 2000 MiB on the /data route; /home thresholds unchanged).")
t = t.replace("footprint >= 2800 MiB", "footprint >= 1800 MiB").replace("footprint >= 3000 MiB", "footprint >= 2000 MiB"); t = rep(t, '-ge $((3000 * 1048576))', '-ge $((2000 * 1048576))'); t = rep(t, '-ge $((2800 * 1048576))', '-ge $((1800 * 1048576))')
t = t.replace("the /data pcm route + stagePCM", "the /data pcs route + stagePCS").replace("PCM0 / PCM1 tags or stagePCM/out/", "PCS1 tags or stagePCS/out/").replace("runs/pcm_cells.status", "runs/pcs_cells.status").replace("/textdiag_2026-10/stagePCM;", "/textdiag_2026-10/stagePCS;").replace("du -sbc /data/yschoi/gdna_fixedh_route/pcm $K", "du -sbc /data/yschoi/gdna_fixedh_route/pcs $K").replace('"python.*(PCM0|PCM1|stagePCM/out/)"', '"python.*(PCS1|stagePCS/out/)"').replace("pcm_cells finished", "pcs_cells finished")
assert "PCM0" not in t and "stagePCM" not in t and "pcm_cells" not in t; open(os.path.join(HERE, "monitor_pcs.sh"), "w").write(t)
# runner
t = open(os.path.join(PM, "run_pcm.sh")).read(); HEAD = t.split("set -u\n", 1)[0]
t = t.replace(HEAD, '''#!/usr/bin/env bash
# PCS: PCM1 with two fixed multipliers (2026-11-05; decision_pcm_completed_scale_followup_20261105; PREREGISTRATION.md here). Generated from the PCM runner. Exits with the failing status.
#   run_pcs.sh preflight "<3 gpus>"   pins, no earlier status / run dir, monitor alive, GPUs idle, /home >= 4120 MiB, /data >= 5000 MiB, start deadline 2026-11-06 12:30 KST
#   run_pcs.sh smoke <gpu>            one two-epoch Flickr smoke under smoke_probe.py -> summarize_pcs.py --check-smoke (ratios .95-1.05 on the original initial inputs)
#   run_pcs.sh all "<3 gpus>"         refuses without out/smoke_ok.json -> 3 cells (seed 42) -> --check-cells -> 12 scorers -> summarize_pcs.py
# Run dirs on /data/yschoi/gdna_fixedh_route/pcs/result. Decoding AP always PYTHONHASHSEED=0. No test, terminal or pin access; nothing moved or deleted; one pass, no retry.
''')
for a, b in (("O=$TD/stagePCM; K=$O; RR=/data/yschoi/gdna_fixedh_route/pcm/result", "O=$TD/stagePCS; K=$O; RR=/data/yschoi/gdna_fixedh_route/pcs/result"), ("runs/pcm_cells.status", "runs/pcs_cells.status"), ("TS=td1_flickr_V6fK64apG0PSPCM0SMK_s42; TC=td1_flickr_V6fK64apG0PSPCM1SMK_s42", "TS=td1_flickr_V6fK64apG0PSPCS1SMK_s42"),
             ('[ "$(ls -d $RR/*PCM* 2>/dev/null | wc -l)" -eq 0 ] || { echo "a PCM run dir already exists"; exit 1; }', '[ "$(ls -d $RR/*PCS* 2>/dev/null | wc -l)" -eq 0 ] || { echo "a PCS run dir already exists"; exit 1; }'), ('earlier stagePCM output exists', 'earlier stagePCS output exists'), ('pgrep -f "stagePCM/monitor_pcm.sh"', 'pgrep -f "stagePCS/monitor_pcs.sh"'), ('[ "$fd" -ge 8000 ] || { echo "/data free $fd MiB < 8000"; exit 1; }', '[ "$fd" -ge 5000 ] || { echo "/data free $fd MiB < 5000"; exit 1; }'),
             ('[ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }\n  ( cd $K', '[ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }\n  ( cd $K'), ('[ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }\n  [ -s $O/out/smoke_ok.json ]', '[ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }\n  [ -s $O/out/smoke_ok.json ]'),
             ('  if [ $rc -eq 0 ]; then floorm 4100 control || rc=1; fi\n  if [ $rc -eq 0 ]; then cell $g $TC 1800 "$O/smoke_probe.py --expect clean --out $P/$TC.json --" || rc=1; fi\n', ''), ('launching 6 cells on GPUs', 'launching 3 cells on GPUs'),
             ('for arm in PCM0 PCM1; do for ds in coco nus flickr25k; do tmo=3600; [ $ds = coco ] && tmo=10800; cell ${G[$i]} $(tag $ds $arm) $tmo & pids+=($!); i=$((i + 1)); done; done', 'for arm in PCS1; do for ds in coco nus flickr25k; do tmo=3600; [ $ds = coco ] && tmo=10800; cell ${G[$i]} $(tag $ds $arm) $tmo & pids+=($!); i=$((i + 1)); done; done'),
             ('J=$O/jobs_pcm.txt; : > $J\n    for arm in PCM0 PCM1; do', 'J=$O/jobs_pcs.txt; : > $J\n    for arm in PCS1; do'), ('for k in mideval decoding near collision; do n=0; for arm in PCM0 PCM1; do for ds in coco nus flickr25k; do [ -s $O/out/$arm/$k/$(grp $ds)_s42.json ] && n=$((n + 1)); done; done; echo "scored $k: $n of 6"; [ $n -eq 6 ] || rc=1; done\n    n=$(wc -l < $O/out/decoder_calls.txt); echo "decoder calls: $n (budget 6)"; [ "$n" -eq 6 ] || rc=1', 'for k in mideval decoding near collision; do n=0; for arm in PCS1; do for ds in coco nus flickr25k; do [ -s $O/out/$arm/$k/$(grp $ds)_s42.json ] && n=$((n + 1)); done; done; echo "scored $k: $n of 3"; [ $n -eq 3 ] || rc=1; done\n    n=$(wc -l < $O/out/decoder_calls.txt); echo "decoder calls: $n (budget 3)"; [ "$n" -eq 3 ] || rc=1'),
             ('$O/summarize_pcm.py --check-smoke', '$O/summarize_pcs.py --check-smoke'), ('$O/summarize_pcm.py --check-cells', '$O/summarize_pcs.py --check-cells'), ('$O/summarize_pcm.py || rc=1', '$O/summarize_pcs.py || rc=1'), ('summary (if rc 0): stagePCM/SUMMARY_PCM.md; log /data/yschoi/gdna_p3exec_authority/runs/pcm_cells.log', 'summary (if rc 0): stagePCS/SUMMARY_PCS.md; log /data/yschoi/gdna_p3exec_authority/runs/pcs_cells.log'), ('usage: run_pcm.sh preflight \\"<6 gpus>\\" | smoke <gpu> | all \\"<6 gpus>\\"', 'usage: run_pcs.sh preflight \\"<3 gpus>\\" | smoke <gpu> | all \\"<3 gpus>\\"'), ('echo "run_pcm ${1:-} rc=$rc', 'echo "run_pcs ${1:-} rc=$rc'), ('stagePCM: %s ===', 'stagePCS: %s ==='), ('- $now: stagePCM: $1', '- $now: stagePCS: $1')):
    t = rep(t, a, b)
assert "PCM0" not in t and "stagePCM" not in t and "pcm_cells" not in t, [l for l in t.split("\n") if "PCM0" in l or "stagePCM" in l or "pcm_cells" in l][:3]; open(os.path.join(HERE, "run_pcs.sh"), "w").write(t)
t = open(os.path.join(PM, "run_pcm_chain.sh")).read()
t = rep(t, "# PCM orchestration, generated from the V1 chain: preflight -> smoke on the first GPU -> 6 cells ONLY if each previous step exits 0.", "# PCS orchestration, generated from the PCM chain: preflight -> one smoke on the first GPU -> 3 cells ONLY if each previous step exits 0.")
t = rep(t, 'run_pcm_chain.sh "<6 gpus>"', 'run_pcs_chain.sh "<3 gpus>"'); t = rep(t, '[ ${#G[@]} -eq 6 ] || { echo "give 6 GPUs"; exit 2; }', '[ ${#G[@]} -eq 3 ] || { echo "give 3 GPUs"; exit 2; }'); t = rep(t, "launching the two Flickr smokes", "launching the Flickr smoke")
t = t.replace("/stagePCM\n", "/stagePCS\n").replace("stagePCM:", "stagePCS:").replace("run_pcm.sh", "run_pcs.sh").replace("pcm_cells", "pcs_cells"); assert "stagePCM" not in t; open(os.path.join(HERE, "run_pcs_chain.sh"), "w").write(t)
print("generated; coefficients equal the decision table and the original runs' records")
