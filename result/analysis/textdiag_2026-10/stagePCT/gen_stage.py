"""Generate stagePCT from the pinned sources and stagePCS by exact replacements (2026-11-05; decision_pcs_completed_textonly_20261105). stagePCM and stagePCS are read only. Nothing is run here."""
import hashlib, os, shlex
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); WT = "/home/yschoi/gdna_textdiag"; PM = os.path.join(TD, "stagePCM"); PQ = os.path.join(TD, "stagePCS"); V6 = os.path.join(TD, "stageV6"); ROUTE = "/data/yschoi/gdna_fixedh_route/pct"
def rep(t, a, b, n=1):
    assert t.count(a) == n, (a[:80], t.count(a)); return t.replace(a, b)
os.makedirs(os.path.join(HERE, "overlay"), exist_ok=True); os.makedirs(os.path.join(HERE, "cmds"), exist_ok=True)
# trainer overlay: rows to the criterion, bind, the loss class. No V1 cache keys, no optimizer hunk.
TR = open(os.path.join(WT, "train_siglip2.py")).read(); assert hashlib.sha256(TR.encode()).hexdigest() == "1f6bb1a02d432bb78a9615d4fd1c6ecdec26b47982bf168f8f7de8c33610bb7c"
for a, b in (("from loss_siglip2  import DNACodonHashLoss\n", "from loss_siglip2  import DNACodonHashLoss\nimport pct_core as _PCT   # (2026-11-05, PCT overlay)\n"),
             ("        train_loader = torch.utils.data.DataLoader(\n            dataset=Subset(trainset, _opt_idx.tolist()), batch_size=args.batch_size,\n            shuffle=True, num_workers=args.num_workers, drop_last=True,\n        )\n", "        train_loader = torch.utils.data.DataLoader(   # (PCT) Rows attaches the trainset position only; same sampler\n            dataset=Subset(_PCT.Rows(trainset), _opt_idx.tolist()), batch_size=args.batch_size,\n            shuffle=True, num_workers=args.num_workers, drop_last=True,\n        )\n"),
             ("        _assert_phase3_runtime_rows(args, trainset, _opt_idx, _val_idx)\n", "        _assert_phase3_runtime_rows(args, trainset, _opt_idx, _val_idx)\n        _PCT.bind(trainset, _opt_idx, args)   # (PCT) pin the relation to these rows\n"),
             ("            loss_dict = criterion(\n                outputs=out,\n", "            _PCT.STATE['rows'] = batch['_row'] if train else None   # (PCT)\n            loss_dict = criterion(\n                outputs=out,\n"),
             ("    criterion = DNACodonHashLoss(args).to(args.device)\n", "    criterion = _PCT.PCTLoss(args).to(args.device)   # (PCT)\n")):
    TR = rep(TR, a, b)
open(os.path.join(HERE, "overlay", "train_siglip2.py"), "w").write(TR); compile(TR, "t", "exec")
# loss overlay: the actual old CE of this forward goes to the calibration; the pair loss replaces it, never adds
LO = open(os.path.join(WT, "loss_siglip2.py")).read()
LO = rep(LO, "                loss_text_hash_ntxent_add = 0.5 * (loss_i2t + loss_t2i)\n", "                loss_text_hash_ntxent_add = 0.5 * (loss_i2t + loss_t2i)\n                if getattr(self, '_pcm_text', None) is not None:   # (PCT) replaces, never adds\n                    loss_text_hash_ntxent_add = self._pcm_text(i_n, t_n, loss_text_hash_ntxent_add)\n")
open(os.path.join(HERE, "overlay", "loss_siglip2.py"), "w").write(LO); compile(LO, "l", "exec")
sha = {n: hashlib.sha256(open(os.path.join(HERE, "overlay", n), "rb").read()).hexdigest() for n in ("train_siglip2.py", "loss_siglip2.py")}
# entry
t = open(os.path.join(PM, "pcm_entry.py")).read(); h = t.split("import hashlib, json, os, sys\n", 1)[0]
t = t.replace(h, '"""PCT entry (2026-11-05; stagePCM/pcm_entry.py pattern). pct_entry.py --relation REL.npz --route /data/... -- train_siglip2.py <args...>\nLoads the digest-pinned stagePCT overlays and executes the trainer\'s unchanged __main__ block; the trainer\'s __file__ names a path under --route. The model state_dict is unchanged, so scorers use the default path. Training only. Refuses --resume-like starts by refusing an existing gamma file."""\n')
for a, b in (('OVL_SHA = {"train_siglip2.py": "d9de01d807734b781494b251e47b61639520101f515d596beebfc0a93fd996e4", "loss_siglip2.py": "8548133142ec241a6c9c5423515ea35814518046656d2aee613effb379859fcf"}', f'OVL_SHA = {{"train_siglip2.py": "{sha["train_siglip2.py"]}", "loss_siglip2.py": "{sha["loss_siglip2.py"]}"}}'),
             ('for p in (os.path.join(WT, "scripts"), WT, CK, HERE, OVL):\n    sys.path.insert(0, p)                                     # final order: OVL, HERE, CK, WT, WT/scripts', 'PM = os.path.join(os.path.dirname(HERE), "stagePCM")\nfor p in (os.path.join(WT, "scripts"), WT, CK, PM, HERE, OVL):\n    sys.path.insert(0, p)                                     # final order: OVL, HERE, PM, CK, WT, WT/scripts'),
             ('assert argv[:1] == ["--mode"] and argv[1] in ("p0", "p1") and argv[2:3] == ["--relation"] and argv[4:5] == ["--route"] and argv[6:7] == ["--"] and os.path.basename(argv[7]) == "train_siglip2.py", "usage: see docstring"\nmode, rpath, route = argv[1], argv[3], argv[5]', 'assert argv[:1] == ["--relation"] and argv[2:3] == ["--route"] and argv[4:5] == ["--"] and os.path.basename(argv[5]) == "train_siglip2.py", "usage: see docstring"\nmode, rpath, route = "text_only", argv[1], argv[3]'),
             ('import pcm_core                                               # noqa: E402\nimport loss_siglip2                                           # noqa: E402\nassert pcm_core.__file__ == os.path.join(HERE, "pcm_core.py") and loss_siglip2.__file__ == os.path.join(OVL, "loss_siglip2.py"), (pcm_core.__file__, loss_siglip2.__file__)', 'import loss_siglip2                                           # noqa: E402\nimport pcm_core                                               # noqa: E402\nimport pct_core                                               # noqa: E402\nassert pct_core.__file__ == os.path.join(HERE, "pct_core.py") and pcm_core.__file__ == os.path.join(PM, "pcm_core.py") and loss_siglip2.__file__ == os.path.join(OVL, "loss_siglip2.py"), (pct_core.__file__, pcm_core.__file__, loss_siglip2.__file__)'),
             ('pcm_core.STATE.update(mode=mode, rel=rel, rel_path=os.path.realpath(rpath))', 'pcm_core.STATE.update(mode="p0", rel=rel, rel_path=os.path.realpath(rpath))\nTAG = argv[argv.index("--tag") + 1]; GF = os.path.join(HERE, "out", "gamma", TAG + ".json"); os.makedirs(os.path.dirname(GF), exist_ok=True)\nassert not os.path.exists(GF), f"gamma file already exists, refusing to recalibrate: {GF}"\npct_core.CAL["path"] = GF'),
             ('assert T.__file__ == os.path.join(OVL, "train_siglip2.py"), T.__file__', 'assert T.__file__ == os.path.join(OVL, "train_siglip2.py") and T._PCT is pct_core, T.__file__'),
             ('pcm_core.py sha256={dg(pcm_core.__file__)}", flush=True)', 'pct_core.py sha256={dg(pct_core.__file__)}; pcm_core.py sha256={dg(pcm_core.__file__)}", flush=True)'),
             ('sys.argv = argv[7:]', 'sys.argv = argv[5:]'), ('pcm_core.dump(run_dir)', 'pct_core.dump(run_dir)'), ('"bound": pcm_core.STATE["bound"], "a": pcm_core.STATE["a"],', '"bound": pcm_core.STATE["bound"], "a": pcm_core.STATE["a"], "calibration": pct_core.CAL["record"], "pct_core_sha256": dg(pct_core.__file__),')):
    t = rep(t, a, b)
open(os.path.join(HERE, "pct_entry.py"), "w").write(t); compile(t, "e", "exec")
# probe: same observation code, CURRENT inputs
t = open(os.path.join(PQ, "smoke_probe.py")).read(); t = rep(t, 'assert os.path.basename(rest[0]) == "pcs_entry.py" and expect == "clean", rest[0]', 'assert os.path.basename(rest[0]) == "pct_entry.py" and expect == "aug0", rest[0]'); open(os.path.join(HERE, "smoke_probe.py"), "w").write(t)
# commands
PAR = {"coco": ("cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "td1_coco_V6c1fK64apG0PSLT10W15PCT0_N44_s42", "pcm_rel_coco.npz"), "nus": ("cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "td1_nus_V6fK64apG0PSPCT0_N9_s42", "pcm_rel_nus.npz"), "flickr": ("cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd", "td1_flickr_V6fK64apG0PSPCT0_N9_s42", "pcm_rel_flickr25k.npz")}
def build(tok, tag, rel, stop=None):
    x = list(tok[2:]); x[x.index("--tag") + 1] = tag
    if stop is not None:
        x[x.index("--stop_after_epoch") + 1] = str(stop); x += ["--eval_every", "1"]
    return ["python", os.path.join(HERE, "pct_entry.py"), "--relation", os.path.join(PM, "relation", rel), "--route", ROUTE, "--", "train_siglip2.py"] + x
for ds, (rel, tag, r) in PAR.items():
    tok = shlex.split(open(os.path.join(V6, rel)).read()); n = build(tok, tag, r); body = n[8:]; assert [i for i, (x, y) in enumerate(zip(tok[2:], body)) if x != y] == [tok[2:].index("--tag") + 1] and len(body) == len(tok) - 2, ds
    open(os.path.join(HERE, "cmds", tag + ".cmd"), "w").write(" ".join(n) + "\n")
tok = shlex.split(open(os.path.join(V6, PAR["flickr"][0])).read()); SM = "td1_flickr_V6fK64apG0PSPCT0SMK_s42"; open(os.path.join(HERE, "cmds", SM + ".cmd"), "w").write(" ".join(build(tok, SM, "pcm_rel_flickr25k.npz", 1)) + "\n")
# monitor and runner: same thresholds as PCS
t = open(os.path.join(PQ, "monitor_pcs.sh")).read()
t = t.replace("# PCS resource monitor (copy of the PCM monitor;", "# PCT resource monitor (copy of the PCS monitor;").replace("the /data pcs route + stagePCS", "the /data pct route + stagePCT").replace("PCS1 tags or stagePCS/out/", "PCT0 tags or stagePCT/out/").replace("runs/pcs_cells.status", "runs/pct_cells.status").replace("/textdiag_2026-10/stagePCS;", "/textdiag_2026-10/stagePCT;").replace("du -sbc /data/yschoi/gdna_fixedh_route/pcs $K", "du -sbc /data/yschoi/gdna_fixedh_route/pct $K").replace('"python.*(PCS1|stagePCS/out/)"', '"python.*(PCT0|stagePCT/out/)"').replace("pcs_cells finished", "pct_cells finished")
assert "PCS1" not in t and "stagePCS" not in t and "pcs_cells" not in t; open(os.path.join(HERE, "monitor_pct.sh"), "w").write(t)
t = open(os.path.join(PQ, "run_pcs.sh")).read(); HEAD = t.split("set -u\n", 1)[0]
t = t.replace(HEAD, '''#!/usr/bin/env bash
# PCT: CURRENT with only the text-DNA CE replaced (2026-11-05; decision_pcs_completed_textonly_20261105; PREREGISTRATION.md here). Generated from the PCS runner. Exits with the failing status.
#   run_pct.sh preflight "<3 gpus>"   pins, no earlier status / run dir, monitor alive, GPUs idle, /home >= 4120 MiB, /data >= 5000 MiB, start deadline 2026-11-06 12:30 KST
#   run_pct.sh smoke <gpu>            one two-epoch Flickr smoke under smoke_probe.py -> summarize_pct.py --check-smoke
#   run_pct.sh all "<3 gpus>"         refuses without out/smoke_ok.json -> 3 cells (seed 42) -> --check-cells -> 12 scorers -> summarize_pct.py
# Run dirs on /data/yschoi/gdna_fixedh_route/pct/result. Decoding AP always PYTHONHASHSEED=0. No test, terminal or pin access; nothing moved or deleted; one pass, no retry.
''')
t = t.replace("stagePCS", "stagePCT").replace("gdna_fixedh_route/pcs", "gdna_fixedh_route/pct").replace("pcs_cells", "pct_cells").replace("PCS1", "PCT0").replace("*PCS*", "*PCT*").replace("a PCS run dir", "a PCT run dir").replace("monitor_pcs.sh", "monitor_pct.sh").replace("summarize_pcs.py", "summarize_pct.py").replace("SUMMARY_PCS.md", "SUMMARY_PCT.md").replace("jobs_pcs.txt", "jobs_pct.txt").replace("run_pcs", "run_pct").replace("--expect clean", "--expect aug0")
assert "PCS1" not in t and "stagePCS" not in t and "pcs_cells" not in t and "run_pcs" not in t and "summarize_pcs" not in t, [l for l in t.split("\n") if "PCS" in l][:3]; open(os.path.join(HERE, "run_pct.sh"), "w").write(t)
t = open(os.path.join(PQ, "run_pcs_chain.sh")).read()
t = t.replace("# PCS orchestration, generated from the PCM chain:", "# PCT orchestration, generated from the PCS chain:").replace("run_pcs_chain.sh", "run_pct_chain.sh").replace("/stagePCS\n", "/stagePCT\n").replace("stagePCS:", "stagePCT:").replace("run_pcs.sh", "run_pct.sh").replace("pcs_cells", "pct_cells"); assert "stagePCS" not in t and "run_pcs" not in t and "pcs_cells" not in t; open(os.path.join(HERE, "run_pct_chain.sh"), "w").write(t)
print("generated", sha)
