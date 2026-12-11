"""Writes stageMAQ/PINS_MAQ.txt (sha256sum format) and stageMAQ/maq_manifest.json once (refuses to overwrite; tmp -> rename).
PIN content: every source / data entry of stageSR/PINS_SR_attempt2_20261125.json and every line of SCORE_PINS_attempt2_20261125.txt
(the SR extraction and scoring closure of attempt 2), RE-HASHED NOW and required to equal the recorded sha; a SOURCE changed since then
is accepted only if its bytes equal stageBB/PINS_BB_VTB2.txt (current-tree closure; listed in the manifest); any data difference refuses;
+ the three CPD s42 primary-endpoint checkpoints, their runtime sidecars and args.txt, (v2) the config.pt the unchanged
args_txt_sign helper selects for each endpoint and the helper itself, the attempt-2 CPD codes npz / json and the three
attempt-2 score json; + stageMAQ own files (maq_extract.py, maq_score.py, run_maq.sh, make_maq_pins.py, run_maq_mutants.py, PREREGISTRATION_MAQ.md,
tests/*.py). Manifest: per dataset the checkpoint dir, its bytes sha (= the attempt-2 sidecar's), the codes / score files and shas."""
import hashlib
import json
import os
import sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
M = os.path.join(TD, "stageMAQ")
SR = os.path.join(TD, "stageSR")
CODES = os.path.join(SR, "out", "codes_attempt2_20261125")
SCORES = os.path.join(SR, "out", "score_attempt2_20261125")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out, man_p = os.path.join(M, "PINS_MAQ.txt"), os.path.join(M, "maq_manifest.json")
    if os.path.exists(out) or os.path.exists(man_p):
        print("PINS_MAQ.txt or maq_manifest.json exists; refusing")
        return 1
    rec = {}
    j = json.load(open(os.path.join(SR, "PINS_SR_attempt2_20261125.json")))
    for grp in ("sources", "data"):
        rec.update(j[grp])
    for line in open(os.path.join(SR, "SCORE_PINS_attempt2_20261125.txt")):
        if line.strip():
            h, p = line.rstrip("\n").split("  ", 1)
            if p in rec and rec[p] != h:
                raise SystemExit(f"two recorded shas for {p}")
            rec[p] = h
    changed = [p for p, h in sorted(rec.items()) if not os.path.isfile(p) or sha(p) != h]
    # Sources changed since attempt 2 (the 11-25 stage BB / D-b applications, default-off identity checked by G1V14-G1V16) are accepted
    # only when the current bytes equal the stage BB VTB2 pin (the traced current-tree closure of the last training); data never.
    vt = {}
    for line in open(os.path.join(TD, "stageBB", "PINS_BB_VTB2.txt")):
        if line.strip():
            h, q = line.rstrip("\n").split("  ", 1)
            vt[q] = h
    bad = [q for q in changed if q not in j["sources"] or vt.get(q) != (sha(q) if os.path.isfile(q) else None)]
    if bad:
        print("changed since the attempt-2 pins and not equal to the VTB2 pin:", bad[:20])
        return 1
    for q in changed:
        rec[q] = sha(q)
    man = {}
    extra = []
    for ds in ("coco", "nus", "flickr"):  # noqa
        side = json.load(open(os.path.join(CODES, f"CPD_{ds}_s42.json")))
        rd = side["result_dir"]
        ck = os.path.join(rd, "model_state_dict.pth")
        if sha(ck) != side["checkpoint_sha256"]:
            raise SystemExit(f"{ds}: checkpoint bytes differ from the attempt-2 sidecar")
        npz, js, sc = os.path.join(CODES, f"CPD_{ds}_s42.npz"), os.path.join(CODES, f"CPD_{ds}_s42.json"), \
            os.path.join(SCORES, f"{ds}_all_vs_CURRENT_s42.json")
        sys.path.insert(0, M)
        import maq_config_bind as CB
        cfg = CB.selected(os.path.join(rd, "args.txt"))
        if cfg is None:
            raise SystemExit(f"{ds}: no config.pt is selected for {rd}/args.txt")
        cfg = os.path.realpath(cfg)
        extra += [cfg, CB.HELPER]
        man[ds] = {"config_pt": cfg, "config_pt_sha256": sha(cfg),
                   "config_pt_rule": "args_txt_sign.find_config_pt: endpoint dir first; run root only for epoch_ckpt/eNNN",
                   "endpoint_config_present": os.path.isfile(os.path.join(rd, "config.pt")),
                   "result_dir": rd, "checkpoint_sha256": side["checkpoint_sha256"], "epoch": side["epoch"], "n_query": side["n_query"],
                   "n_gallery": side["n_gallery"], "sr_codes": npz, "sr_codes_sha256": sha(npz), "sr_codes_json": js,
                   "sr_score": sc, "sr_score_sha256": sha(sc), "legacy_mAP_at_R": side["legacy_mAP_at_R"]}
        extra += [ck, ck + ".runtime.json", os.path.join(rd, "args.txt"), npz, js, sc]
    own = [os.path.join(M, f) for f in ("maq_extract.py", "maq_score.py", "maq_config_bind.py", "maq_output_cap.py", "run_maq.sh", "make_maq_pins.py",
                                      "run_maq_mutants.py", "maq_preflight_check.py", "PREREGISTRATION_MAQ.md", "PREREGISTRATION_MAQ_AMEND1.md",
                                      "PREREGISTRATION_MAQ_AMEND2.md")]
    own += sorted(os.path.join(M, "tests", f) for f in os.listdir(os.path.join(M, "tests")) if f.endswith(".py"))
    allp = dict(rec)
    for p in extra + own:
        allp[p] = sha(p)
    with open(man_p + ".tmp", "w") as f:
        json.dump({**man, "_sources_changed_since_attempt2_equal_to_VTB2_pin": changed}, f, indent=1)
    os.rename(man_p + ".tmp", man_p)
    allp[man_p] = sha(man_p)
    with open(out + ".tmp", "w") as f:
        for p in sorted(allp):
            f.write(f"{allp[p]}  {p}\n")
    os.rename(out + ".tmp", out)
    print(f"{out}: {len(allp)} entries ({len(rec)} attempt-2 entries re-verified, {len(extra)} run / code files, {len(own) + 1} own)")
    print("PINS_MAQ sha256", sha(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
