"""Reference manifest for PCR (2026-11-05; decision_pct_completed_repeat_20261105): one row per (dataset, training seed): the exact CURRENT parent run, command, final checkpoint (existence and size only; contents not read), every existing endpoint file with its sha256 and result_dir, and the hash-0 decoder path. Stops on any mismatch. Nothing is computed from model outputs."""
import glob, hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); sys.path.insert(0, os.path.join(TD, "stageRA"))
import summarize_rcd as SR
RES = "/home/yschoi/GroundedDNA/result"; sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
P = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15_N44_s{}", "nus_base": "td1_nus_V6fK64apG0PS_N9_s{}", "flickr25k_base": "td1_flickr_V6fK64apG0PS_N9_s{}"}; CMD = {"coco_T10W15": "cmds_lam", "nus_base": "cmds_v6f", "flickr25k_base": "cmds_v6f"}; E = {"coco_T10W15": "e044", "nus_base": "e009", "flickr25k_base": "e009"}
HS0 = {("coco_T10W15", 42): os.path.join(TD, "stageV1/out/hs0/CURRENT/decoding/coco_T10W15_s42.json"), ("nus_base", 42): os.path.join(TD, "stageV1/out/hs0/CURRENT/decoding/nus_base_s42.json"), ("flickr25k_base", 42): os.path.join(TD, "stageV6/fixed_sgp_lr05/out/hs0/B0/decoding/flickr25k_base_s42.json")}
out = {}
for g, tpl in P.items():
    ds, pre, e, _ = SR.GROUPS[g]
    for s in (42, 43, 44):
        t = tpl.format(s); name = f"{pre}_s{s}__{e}"; n = f"{g}_s{s}"; m = glob.glob(os.path.join(RES, f"*_{t}+bs+64+e+60+proj_lr+0.001")); assert len(m) == 1, (t, m)
        ck = os.path.join(m[0], "epoch_ckpt", E[g], "model_state_dict.pth"); assert os.path.getsize(ck) > 0
        ep = {"mideval": os.path.join(SR.PB, "mideval", f"{ds}_base_s{s}_BIOG.json") if g.endswith("base") else os.path.join(SR.PB, "mideval_lam", name + "_BIOG.json"), "near": os.path.join(SR.PB, "near", name + ".json") if g.endswith("base") else os.path.join(SR.O, "curnear", n + ".json"), "gstrat": os.path.join(SR.PB, "near", "gstrat", name + ".json") if g.endswith("base") else os.path.join(SR.O, "curnear", "gstrat", n + ".json"), "collision": os.path.join(SR.RA, "collision", n + ".json")}
        row = {"parent_tag": t, "run_dir": m[0], "checkpoint_bytes": os.path.getsize(ck), "command": os.path.join(TD, "stageV6", CMD[g], t + ".cmd"), "command_sha256": sha(os.path.join(TD, "stageV6", CMD[g], t + ".cmd")), "epoch": E[g], "endpoints": {}, "hash0_decoder": HS0.get((g, s), os.path.join(HERE, "out", "hs0", "CURRENT", "decoding", n + ".json")), "hash0_sha256": sha(HS0[(g, s)]) if (g, s) in HS0 else None, "hash0_status": "existing, pinned" if (g, s) in HS0 else "to be produced: one decoder call"}
        for k, p in ep.items():
            j = json.load(open(p)); rd = j.get("result_dir")
            if rd is not None:
                assert t in str(rd) and str(rd).endswith(E[g]), (g, s, k, rd)
            row["endpoints"][k] = {"path": p, "sha256": sha(p), "result_dir": rd}
        r = SR.read(g, s, "CURRENT"); assert r is not None and all(SR.finite(r.get(f)) for f in ("mAP", "UB", "UK", "UR", "pair", "S4", "own", "p1")), (g, s)
        out[f"{g}|{s}"] = row
json.dump(out, open(os.path.join(HERE, "refs.json"), "w"), indent=1); print("refs ok:", len(out), "rows; to produce:", sum(v["hash0_status"].startswith("to be") for v in out.values()), "decoder calls")
