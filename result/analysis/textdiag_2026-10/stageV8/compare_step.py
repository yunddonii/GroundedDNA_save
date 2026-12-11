"""Stage V8 comparator (2026-11-17; PREREGISTRATION.md here): before (CURRENT seed 42) / after (one arm, seed 42) on three datasets.
Readers, tolerances and the harm rule are those of stageV7/summarize_u2.py (imported, unchanged); the validators are those of
stageV7/check_u2v4.py (imported, unchanged). Fail-closed: a missing, malformed or non-finite required input gives INCOMPLETE (no reading is
interpreted); that is not a scientific FAIL.
  before side: stageV7/out_v4/CURRENT (near / decoding / collision / mideval of CURRENT seeds 42-44, validated 2026-11-17, digest-pinned) and
               out/CURRENT/usage (first 1,000 opt_train rows, read once in this stage).
  after side:  out/<ARM>/{mideval,decoding,near,collision,usage}/<group>_s42.json
  compare_step.py --check-smoke ARM   the Flickr smoke cell + its five scorer outputs -> out/<ARM>_smoke/smoke_ok.json (with the cell guards)
  compare_step.py --check-cells ARM   the three cells: rc 0, args = CURRENT + parser additions + arm flags, checkpoint, finite log, live term
  compare_step.py ARM                 out/<ARM>/COMPARE.md + compare.json (written once); exit 0 complete, 1 INCOMPLETE, 2 refused
  compare_step.py --control           positive / negative controls of this file on the stored U2ST v4 readings (no file of this stage is written)"""
import glob, importlib.machinery, importlib.util, json, math, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); V7 = os.path.join(TD, "stageV7")


def _load(name, path):
    ld = importlib.machinery.SourceFileLoader(name, path); m = importlib.util.module_from_spec(importlib.util.spec_from_loader(ld.name, ld)); ld.exec_module(m); return m


os.environ.pop("U2_VERSION", None)
B = _load("summarize_u2_for_v8", os.path.join(V7, "summarize_u2.py"))           # readers near / dec / coll / mid / s4, harm(), args helpers
CK = _load("check_u2v4_for_v8", os.path.join(V7, "check_u2v4.py"))             # validators v_near / v_dec / v_coll / num / cnt
G = _load("gen_step_for_v8", os.path.join(HERE, "gen_step.py"))
GROUPS, SEEDS, AXN = B.GROUPS, B.SEEDS, B.AXN
OUT = os.path.join(HERE, "out"); CUR_OUT = os.path.join(V7, "out_v4")
B.RR = os.path.join(G.ROUTE, "result")
G1V3 = "/data/yschoi/gdna_fixedh_route/u2v3/result/*_td1_flickr_V6fK64apG0PSG1U2v3_s42" + B.SUF     # CURRENT under the v3 / v4 parser (v3 G1, PASS)
# (2026-11-17, after CCOT) the source gained --cibhash_visual_token_stage. G1V8 = CURRENT unchanged under the present source: its two epochs
# must equal the stored CURRENT Flickr seed-42 log (default-off identity), and its args.txt is then the parser reference of every later arm.
NEWKEYS = {"cibhash_visual_token_stage": "prevq"}                 # parser keys added after the v3 G1, at their defaults
# (2026-11-17, round 2) the source gained the caption-relation term; G1V9 = CURRENT unchanged under it, checked against G1V8 + these keys.
NEWKEYS2 = {"lambda_caption_relation": "0.0", "caption_relation_npz": "None", "caption_relation_stage": "prevq"}
_RELF = lambda ds: os.path.join(TD, "stagePCM", "relation", f"pcm_rel_{ds}.npz")
_RELA = lambda stage, grad=False: {g: dict({"lambda_caption_relation": {"coco_T10W15": "1.2", "nus_base": "1.2", "flickr25k_base": "0.8"}[g],
                                            "caption_relation_npz": _RELF({"coco_T10W15": "coco", "nus_base": "nus", "flickr25k_base": "flickr25k"}[g]),
                                            "caption_relation_stage": stage}, **({"codebook_update": "gradient"} if grad else {}))
                                   for g in ("coco_T10W15", "nus_base", "flickr25k_base")}
# (2026-11-18, round 3) the source gained --codon_bihalf and --caption_relation_exclude; G1V10 = CURRENT unchanged under it,
# checked against G1V9 + these keys.
NEWKEYS3 = {"codon_bihalf": "off", "caption_relation_exclude": "none"}
ROUND3 = {"BHC", "RBH", "RLX", "RLO", "CIR"}   # CIR (2026-11-18): no new parser key, only the new stage choice                                      # parser reference = the G1V10 run
ROWS_OPT = {"coco_T10W15": 9000, "nus_base": 9450, "flickr25k_base": 4500}; NEPOCH = {"coco_T10W15": 45, "nus_base": 10, "flickr25k_base": 10}
# arm -> args.txt values of its flags, and the log columns that must be > 0 on every epoch (the term is live)
ARMFLAGS = {"CCOT": {"lambda_codeword_codon_sinkhorn": "0.1"}, "G1V8": {},
            "CMR": {"train_routing_mode": "codebook_mean", "routing_plan_detach_pool": "True", "free_router": "none", "lambda_plan_distill": "0.0", "lambda_anchor_distill": "0.0",
                    "plan_distill_target": "premask"},
            "CWQ": {"cibhash_visual_token_stage": "quantized"},
            "G1V9": {}, "G0E": {"codebook_update": "gradient"},
            "RLA": _RELA("prevq"), "RLB": _RELA("quantized"), "RLC": _RELA("bridge", grad=True),
            "G1V10": {}, "BHC": {"codon_bihalf": "codeword"},
            "RBH": {g: dict(v, codon_bihalf="codeword") for g, v in _RELA("prevq").items()},
            "RLX": {g: dict(v, caption_relation_exclude="positive") for g, v in _RELA("prevq").items()},
            "RLO": {g: dict(v, cibhash_local_target="none", cibhash_ntxent_slot_norm="all") for g, v in _RELA("prevq").items()},
            "CIR": _RELA("codon")}
ROUND2 = {"G0E", "RLA", "RLB", "RLC"}
# (2026-11-19, round 5) the source gained --text_hash_ntxent_view and --text_hash_relation_alpha (and the 'relation' target choice); G1V11 =
# CURRENT unchanged under it, checked against G1V10 + these keys; TXD / TXS use the G1V11 run as parser reference.
NEWKEYS5 = {"text_hash_ntxent_view": "aug", "text_hash_relation_alpha": "0.5"}
ROUND5 = {"TXD", "TXS"}
# (2026-11-19, round 6) the source gained --routing_dustbin_kappa and --null_to_global; G1V12 = CURRENT unchanged under it, checked against
# G1V11 + these keys; NUL / NULG use the G1V12 run as parser reference.
NEWKEYS6 = {"routing_dustbin_kappa": "None", "null_to_global": "False"}
ROUND6 = {"NUL", "NULG"}
# (2026-11-23, round 7) the source gained --routing_pool_mode and --lambda_slot_recon; G1V13 = CURRENT unchanged under it, checked against
# G1V12 + these keys; HPL / SDC use the G1V13 run as parser reference.
NEWKEYS7 = {"routing_pool_mode": "soft", "lambda_slot_recon": "0.0"}
ROUND7 = {"HPL", "SDC", "HPSD", "CPD", "WK3"}       # HPSD (round 8) / CPD (round 9, CURRENT + Plan Detach) / WK3 (round 10, CPD + lambda_W .45): same source, the G1V13 run stays the parser reference
_HPLCOLS = ["train_routing_pool_empty_frac", "train_routing_pool_moved_mass"] + [f"train_routing_pool_empty_frac_s{m}" for m in (1, 2, 3, 4)] \
    + [f"train_routing_pool_slot_share_s{m}" for m in (1, 2, 3, 4)]
_TXNPZ = {g: _RELF({"coco_T10W15": "coco", "nus_base": "nus", "flickr25k_base": "flickr25k"}[g]) for g in ("coco_T10W15", "nus_base", "flickr25k_base")}
ARMFLAGS.update({"G1V12": {}, "NUL": {"routing_dustbin_kappa": "1.0"}, "NULG": {"routing_dustbin_kappa": "1.0", "null_to_global": "True"}})
ARMFLAGS.update({"G1V13": {}, "HPL": {"routing_pool_mode": "hard_top1"},
                 "SDC": {g: {"cibhash_local_target": "none", "cibhash_ntxent_slot_norm": "all", "lambda_slot_recon": lam}
                         for g, lam in (("coco_T10W15", "1.2"), ("nus_base", "1.2"), ("flickr25k_base", "0.8"))}})
ARMFLAGS["HPSD"] = {g: dict(v, routing_pool_mode="hard_top1") for g, v in ARMFLAGS["SDC"].items()}       # (2026-11-24, round 8)
ARMFLAGS.update({"G1V11": {},
                 "TXD": {g: {"text_hash_ntxent_view": "clean", "caption_relation_npz": p} for g, p in _TXNPZ.items()},
                 "TXS": {g: {"text_hash_ntxent_view": "clean", "caption_relation_npz": p, "text_hash_ntxent_target": "relation",
                             "text_hash_relation_alpha": "0.5"} for g, p in _TXNPZ.items()}})                               # parser reference = the G1V9 run
# (column, op) checks on the training log. '>0' / '==0': on every epoch (a missing column counts as 0 for '==0'); '!=cur': the epoch-0 value differs
# from the stored CURRENT seed-42 run of the same dataset (the change is live; training is bit-reproducible, see G1V8); 'ALL==cur': every
# train_ column of every logged epoch equals the stored CURRENT run (identity).
LIVE = {"CCOT": [("train_loss_codeword_codon_sinkhorn", ">0")], "G1V8": [("*", "ALL==cur")],
        "CMR": [("train_loss_wasserstein", "!=cur"), ("train_loss_cibhash_ntxent", "!=cur"), ("train_loss_plan_distill", "==0"), ("train_loss_anchor_distill", "==0")],
        "CWQ": [("train_loss_cibhash_ntxent", "!=cur")], "G1V9": [("*", "ALL==cur")],
        "G0E": [("train_loss_vq", "!=cur")],
        "RLA": [("train_loss_caption_relation", ">0"), ("train_caption_relation_coverage", ">0")],
        "RLB": [("train_loss_caption_relation", ">0"), ("train_caption_relation_coverage", ">0")],
        "RLC": [("train_loss_caption_relation", ">0"), ("train_caption_relation_coverage", ">0"), ("train_loss_vq", "!=cur")],
        "G1V10": [("*", "ALL==cur")], "BHC": [("train_bihalf_maxshare", ">0"), ("train_loss_quant", "!=cur")],
        "RBH": [("train_loss_caption_relation", ">0"), ("train_caption_relation_coverage", ">0"), ("train_bihalf_maxshare", ">0")],
        "RLX": [("train_loss_caption_relation", ">0"), ("train_caption_relation_coverage", ">0"), ("train_caption_relation_excluded", ">0")],
        "RLO": [("train_loss_caption_relation", ">0"), ("train_caption_relation_coverage", ">0"), ("train_loss_cibhash_ntxent", "!=cur")],
        "CIR": [("train_loss_caption_relation", ">0"), ("train_caption_relation_coverage", ">0")],
        "G1V11": [("*", "ALL==cur")], "G1V12": [("*", "ALL==cur")],
        # (2026-11-19, audit_R6_code_launch item 2) consistency gates only: the null statistics are present, finite and in [0, 1] on every
        # epoch; their size (zero null, distill equal to CURRENT) is ACTIVITY, logged as a warning by 'act', never a failure.
        "NUL": [(c, g) for c in ("train_routing_null_share", "train_routing_null_share_student", "train_routing_null_eligible_frac",
                                 "train_routing_empty_local_frac") for g in ("in01",)] + [("train_routing_null_share", "act"), ("train_loss_plan_distill", "act_cur")],
        "NULG": [(c, g) for c in ("train_routing_null_share", "train_routing_null_share_student", "train_routing_null_eligible_frac",
                                  "train_routing_empty_local_frac", "train_routing_null_global_weight") for g in ("in01",)]
                + [("train_routing_null_share", "act"), ("train_routing_null_global_weight", "act"), ("train_loss_plan_distill", "act_cur")],
        # (2026-11-23, round 7) HPL: the pooling statistics are present, finite and in [0, 1] on every epoch (training and validation
        # columns) and the instance term moves at epoch 0; their size is activity (printed). SDC: the term and its zero-output baseline are
        # > 0, the active share is in [0, 1], the instance term moves (local terms removed); the shuffle reading is printed.
        "G1V13": [("*", "ALL==cur")],
        "HPL": [(c, "in01") for c in _HPLCOLS] + [(c.replace("train_", "val_", 1), "in01") for c in _HPLCOLS]
               + [("train_loss_cibhash_ntxent", "!=cur"), ("train_routing_pool_empty_frac", "act"), ("val_routing_pool_empty_frac", "act"),
                  ("train_routing_pool_moved_mass", "act")],
        # (2026-11-23, audit_R7_implementation item 3) 'fin>0': present, FINITE and > 0 on every epoch ('>0' alone lets +inf through and the
        # imported finite() reads train_ columns only). The fixed validation cohort has B >= 2 and active = 1, so the shuffle reading must
        # be a finite number there as well. A missing / NaN / +-inf value fails the check = INCOMPLETE input, not a scientific FAIL.
        # Whether L_rec < L0 and L_shuf > L_rec hold is the mechanism reading, printed ('act'), never part of this gate.
        "SDC": [(c, "fin>0") for c in ("train_loss_slot_recon", "train_slot_recon_l0", "train_slot_recon_shuffled",
                                       "val_loss_slot_recon", "val_slot_recon_l0", "val_slot_recon_shuffled")]
               + [("train_slot_recon_active", "in01"), ("val_slot_recon_active", "in01"), ("train_loss_cibhash_ntxent", "!=cur"),
                  ("train_slot_recon_shuffled", "act"), ("val_slot_recon_shuffled", "act"), ("val_loss_slot_recon", "act"), ("val_slot_recon_l0", "act")],
        "TXD": [("train_loss_text_hash_ntxent_add", "!=cur"), ("train_text_hash_clean_discriminative", ">0"), ("train_loss_caption_relation", "==0")],
        "TXS": [("train_loss_text_hash_ntxent_add", "!=cur"), ("train_text_hash_clean_discriminative", ">0"), ("train_loss_caption_relation", "==0")]}
# lines the cell log must contain (relation arms): binding, the first clean forward's state / RNG check, the first-batch report
LOGLINES = {a: [r"\[caption_relation\] bound .*opt_train rows; stage ", r"\[caption_relation\] first clean forward: \d+ buffers, quantizer state and \d+ RNG states unchanged",
                r"\[caption_relation\] first training batch: stage ", r"\[caption_relation\] first-batch weighted gradient norms: \{"] for a in ("RLA", "RLB", "RLC")}
LOGLINES.update({a: LOGLINES["RLA"] for a in ("RBH", "RLX", "RLO", "CIR")})
LOGLINES.update({a: [r"\[caption_relation\] bound .*opt_train rows; stage .*text-hash view clean", r"\[caption_relation\] first clean forward: \d+ buffers, quantizer state and \d+ RNG states unchanged",
                     r"\[caption_relation\] first-batch weighted gradient norms: \{.*codon_heads_text_hash"] for a in ("TXD", "TXS")})       # (2026-11-18) the combinations keep RLA's relation log lines
LOGLINES["SDC"] = [r"\[slot_recon\] decoder: 10 of 10 tensors in the optimizer, [\d,]+ params; lambda (1\.2|0\.8)"]   # (2026-11-23) the decoder is trained
LIVE["HPSD"] = [x for x in LIVE["HPL"] if x[1] != "!=cur"] + LIVE["SDC"]       # (2026-11-24, round 8) the union of the two arms' gates
LOGLINES["HPSD"] = LOGLINES["SDC"]
# (2026-11-24, round 9) CPD = CURRENT + --routing_plan_detach_pool: forward values are unchanged, the plan is trained by the Wasserstein term alone,
# so the epoch-0 Wasserstein and instance terms differ from CURRENT once the weights move
ARMFLAGS["CPD"] = {"routing_plan_detach_pool": "True"}
LIVE["CPD"] = [("train_loss_wasserstein", "!=cur"), ("train_loss_cibhash_ntxent", "!=cur")]
# (2026-11-25, round 10) WK3 = CPD + lambda_wasserstein .45; this table stays the CURRENT-referenced screen. The CPD-referenced seed-extension
# candidate table is table_wk3.py (separate).
ARMFLAGS["WK3"] = {"routing_plan_detach_pool": "True", "lambda_wasserstein": "0.45"}
LIVE["WK3"] = list(LIVE["CPD"])
SMOKE_ONLY = G.SMOKE_ONLY
SLOTS = ("1", "2", "3", "4"); num, cnt = CK.num, CK.cnt
jl = B.jl


def v_usage(u, tag, ckpt):
    if not isinstance(u, dict):
        return ["usage: missing or not a record"]
    s = u.get("slots"); bad = []
    if not isinstance(s, dict) or tuple(sorted(s.keys())) != SLOTS:
        bad.append("usage slots are not exactly local slots 1-4")
    else:
        bad += [f"usage slot {m}: used is not an integer in 0..64" for m in SLOTS if not (isinstance(s[m], dict) and cnt(s[m].get("used")) and s[m]["used"] <= 64)]
    want = {"rows = 1000": u.get("rows") == 1000, "K = 64": u.get("K") == 64, "not an init reading": u.get("init") is False, "checkpoint " + ckpt: u.get("ckpt") == ckpt,
            "run of this cell": isinstance(u.get("run"), str) and tag in os.path.basename(u["run"])}
    return bad + [f"usage metadata: {k} does not hold" for k, v in want.items() if not v]


def v_rawcoll(r):
    if not isinstance(r, dict):
        return ["collision file: not a record"]
    bad = [f"collision {st}.U not a count" for st in ("K", "RAW", "BIOG") if not (isinstance(r.get(st), dict) and cnt(r[st].get("U")))]
    sl = r.get("slots")
    if not isinstance(sl, dict) or sorted(sl.keys()) != ["0", "1", "2", "3", "4"] or not all(isinstance(v, dict) and cnt(v.get("codewords_used")) and cnt(v.get("codons_used")) for v in sl.values()):
        bad.append("collision slots: not five records with codewords_used / codons_used counts")
    return bad + ([] if cnt(r.get("N")) and r.get("N", 0) > 0 else ["collision N not a positive count"])


def load(arm, arm_out, usage_tag, usage_ckpt, groups=GROUPS, cur_usage=True):
    """(problems, R). R[g] = {"C": {seed: readings}, "A": readings, "uA": usage, "uC": usage or None, "rawA", "rawC": {seed: raw collision}}."""
    P = []; R = {}

    def take(label, f, check):
        try:
            v = f()
        except Exception as e:
            P.append(f"{label}: reader error {type(e).__name__}: {e}"); return None
        if v is None:
            P.append(f"{label}: missing"); return None
        bad = check(v); P.extend(f"{label}: {b}" for b in bad)
        return v if not bad else None

    def four(a, out, g, s):
        def rd(fn):
            B.OUT = out; return fn(a, g, s)
        lab = f"{a} {g} s{s}"
        try:
            s4v = rd(B.s4)                                             # reported only; an unreadable S4 is shown as '-'
        except Exception:
            s4v = None
        return {"near": take(lab + " near", lambda: rd(B.near), CK.v_near), "dec": take(lab + " decoding", lambda: rd(B.dec), CK.v_dec),
                "coll": take(lab + " collision", lambda: rd(B.coll), CK.v_coll), "mAP": take(lab + " mAP@R", lambda: rd(B.mid), lambda x: [] if num(x) else ["not a finite value in [0, 1]"]),
                "S4": s4v if num(s4v, -10.0, 10.0) else None}

    for g in groups:
        R[g] = {"C": {s: four("CURRENT", CUR_OUT, g, s) for s in SEEDS}, "A": four(arm, arm_out, g, 42)}
        R[g]["rawC"] = {s: take(f"CURRENT {g} s{s} collision stages", lambda s=s: jl(os.path.join(CUR_OUT, "CURRENT", "collision", f"{g}_s{s}.json")), v_rawcoll) for s in SEEDS}
        R[g]["rawA"] = take(f"{arm} {g} collision stages", lambda: jl(os.path.join(arm_out, arm, "collision", f"{g}_s42.json")), v_rawcoll)
        R[g]["uA"] = take(f"{arm} {g} usage", lambda: jl(os.path.join(arm_out, arm, "usage", f"{g}_s42.json")), lambda u: v_usage(u, usage_tag(g), usage_ckpt(g)))
        R[g]["uC"] = take(f"CURRENT {g} usage", lambda: jl(os.path.join(OUT, "CURRENT", "usage", f"{g}_s42.json")),
                          lambda u: v_usage(u, B.tag(g, "CURRENT", 42), f"epoch_ckpt/{B.EPOCH[g]}/model_state_dict.pth")) if cur_usage else None
    if not P:
        for g in groups:
            u1, nl, _ = B.harm(R[g]["A"], R[g]["C"][42])
            P += [f"{arm} {g} harm ratio not finite" for x in u1 + [nl] if x is not None and not num(x, 0.0, float("inf"))]
    return P, R


def screen(R, groups=GROUPS):
    """PREREGISTRATION_U2 sections 3-4, unchanged: items (a)-(e) per dataset and the three-state screen; plus the v4 reported split of (e)."""
    per = {}
    for g in groups:
        C = [R[g]["C"][s] for s in SEEDS]; c, A = R[g]["C"][42], R[g]["A"]
        dg = {rd: [max(.02, max(x["near"][i][rd] for x in C) - min(x["near"][i][rd] for x in C)) for i in range(4)] for rd in ("E1", "N1")}
        u1, nl, hs = B.harm(A, c); used = [R[g]["uA"]["slots"][m]["used"] for m in SLOTS]
        per[g] = {"delta_gain": dg, "a_E1_up_axes": sum(1 for i in range(4) if A["near"][i]["E1"] - c["near"][i]["E1"] >= dg["E1"][i]),
                  "b_N1_ok": all(A["near"][i]["N1"] - c["near"][i]["N1"] >= -dg["N1"][i] for i in range(4)),
                  "c_dec_ok": all(A["dec"]["AP"][i] - c["dec"]["AP"][i] >= -.02 and A["dec"]["cov"][i] - c["dec"]["cov"][i] >= -.05 for i in range(4)),
                  "d_harm_state": hs, "d_U1_ratio": u1, "d_nolabel_ratio": nl, "e_mAP_ok": bool(A["mAP"] >= c["mAP"] - .02), "e_usage_ok": len(used) == 4 and all(x >= 32 for x in used), "used": used}
        per[g]["e_floor_ok"] = per[g]["e_mAP_ok"] and per[g]["e_usage_ok"]

    def state(keys):
        n_a = sum(1 for g in groups if per[g]["a_E1_up_axes"] >= 3)
        failed = n_a < 2 or not all(per[g][k] for g in groups for k in keys) or any(per[g]["d_harm_state"] == "FAIL" for g in groups)
        return "FAIL" if failed else "NOT ESTABLISHED" if any(per[g]["d_harm_state"] == "untestable" for g in groups) else "PASS"

    return {"per_dataset": per, "a_datasets": sum(1 for g in groups if per[g]["a_E1_up_axes"] >= 3), "state": state(("b_N1_ok", "c_dec_ok", "e_floor_ok")),
            "state_without_usage_floor": state(("b_N1_ok", "c_dec_ok", "e_mAP_ok"))}


def want_args(g, arm):
    cur = B.args_of(B.rdir(B.tag(g, "CURRENT", 42)))
    if arm == "G1V9":                                               # checked against the G1V8 run (identity verified) + the round-2 keys
        assert os.path.isfile(os.path.join(OUT, "G1V8_smoke", "smoke_ok.json")), "G1V8 has not passed"
        ref = B.args_of(B.rdir(G.smoke_tag("G1V8")))
        assert not any(k in ref for k in NEWKEYS2), "a declared round-2 key already exists in the G1V8 args"
        ref.update(NEWKEYS2)
        want = dict(cur); want.update({k: ref[k] for k in ref if k not in cur}); return want
    if arm == "G1V10":                                              # checked against the G1V9 run (identity verified) + the round-3 key
        assert os.path.isfile(os.path.join(OUT, "G1V9_smoke", "smoke_ok.json")), "G1V9 has not passed"
        ref = B.args_of(B.rdir(G.smoke_tag("G1V9")))
        assert not any(k in ref for k in NEWKEYS3), "a declared round-3 key already exists in the G1V9 args"
        ref.update(NEWKEYS3)
        want = dict(cur); want.update({k: ref[k] for k in ref if k not in cur}); return want
    if arm == "G1V12":                                              # (2026-11-19) checked against the G1V11 run (identity verified) + the round-6 keys
        assert os.path.isfile(os.path.join(OUT, "G1V11_smoke", "smoke_ok.json")), "G1V11 has not passed"
        ref = B.args_of(B.rdir(G.smoke_tag("G1V11")))
        assert not any(k in ref for k in NEWKEYS6), "a declared round-6 key already exists in the G1V11 args"
        ref.update(NEWKEYS6)
        want = dict(cur); want.update({k: ref[k] for k in ref if k not in cur}); return want
    if arm == "G1V13":                                              # (2026-11-23) checked against the G1V12 run (identity verified) + the round-7 keys
        assert os.path.isfile(os.path.join(OUT, "G1V12_smoke", "smoke_ok.json")), "G1V12 has not passed"
        ref = B.args_of(B.rdir(G.smoke_tag("G1V12")))
        assert not any(k in ref for k in NEWKEYS7), "a declared round-7 key already exists in the G1V12 args"
        ref.update(NEWKEYS7)
        want = dict(cur); want.update({k: ref[k] for k in ref if k not in cur}); return want
    if arm in ROUND7:                                               # round-7 arms: the G1V13 run (identity verified) is the parser reference
        assert os.path.isfile(os.path.join(OUT, "G1V13_smoke", "smoke_ok.json")), "G1V13 has not passed: no parser reference for this arm"
        ref = B.args_of(B.rdir(G.smoke_tag("G1V13")))
        fl = ARMFLAGS[arm][g] if g in ARMFLAGS[arm] else ARMFLAGS[arm]
        want = dict(cur); want.update({k: ref[k] for k in ref if k not in cur}); want.update(fl); return want
    if arm in ROUND6:                                               # round-6 arms: the G1V12 run (identity verified) is the parser reference
        assert os.path.isfile(os.path.join(OUT, "G1V12_smoke", "smoke_ok.json")), "G1V12 has not passed: no parser reference for this arm"
        ref = B.args_of(B.rdir(G.smoke_tag("G1V12")))
        want = dict(cur); want.update({k: ref[k] for k in ref if k not in cur}); want.update(ARMFLAGS[arm]); return want
    if arm == "G1V11":                                              # (2026-11-19) checked against the G1V10 run (identity verified) + the round-5 keys
        assert os.path.isfile(os.path.join(OUT, "G1V10_smoke", "smoke_ok.json")), "G1V10 has not passed"
        ref = B.args_of(B.rdir(G.smoke_tag("G1V10")))
        assert not any(k in ref for k in NEWKEYS5), "a declared round-5 key already exists in the G1V10 args"
        ref.update(NEWKEYS5)
        want = dict(cur); want.update({k: ref[k] for k in ref if k not in cur}); return want
    if arm in ROUND5:                                               # round-5 arms: the G1V11 run (identity verified) is the parser reference
        assert os.path.isfile(os.path.join(OUT, "G1V11_smoke", "smoke_ok.json")), "G1V11 has not passed: no parser reference for this arm"
        ref = B.args_of(B.rdir(G.smoke_tag("G1V11")))
        fl = ARMFLAGS[arm][g] if g in ARMFLAGS[arm] else ARMFLAGS[arm]
        want = dict(cur); want.update({k: ref[k] for k in ref if k not in cur}); want.update(fl); return want
    if arm in ROUND3:                                               # round-3 arms: the G1V10 run (identity verified) is the parser reference
        assert os.path.isfile(os.path.join(OUT, "G1V10_smoke", "smoke_ok.json")), "G1V10 has not passed: no parser reference for this arm"
        ref = B.args_of(B.rdir(G.smoke_tag("G1V10")))
        fl = ARMFLAGS[arm][g] if g in ARMFLAGS[arm] else ARMFLAGS[arm]
        want = dict(cur); want.update({k: ref[k] for k in ref if k not in cur}); want.update(fl); return want
    if arm in ROUND2:                                               # round-2 arms: the G1V9 run (identity verified) is the parser reference
        assert os.path.isfile(os.path.join(OUT, "G1V9_smoke", "smoke_ok.json")), "G1V9 has not passed: no parser reference for this arm"
        ref = B.args_of(B.rdir(G.smoke_tag("G1V9")))
        fl = ARMFLAGS[arm][g] if g in ARMFLAGS[arm] else ARMFLAGS[arm]
        want = dict(cur); want.update({k: ref[k] for k in ref if k not in cur}); want.update(fl); return want
    if arm in ("CCOT", "G1V8"):                                     # CCOT ran on the v3 / v4 source; G1V8 is checked against v3 G1 + the declared new keys
        ref = glob.glob(G1V3); assert len(ref) == 1, ref
        ref = B.args_of(ref[0])
        if arm == "G1V8":
            assert not any(k in ref for k in NEWKEYS), "a declared new key already exists in the v3 G1 args"
            ref.update(NEWKEYS)
    else:                                                           # later arms: the G1V8 run (identity verified) is the parser reference
        assert os.path.isfile(os.path.join(OUT, "G1V8_smoke", "smoke_ok.json")), "G1V8 has not passed: no parser reference for this arm"
        ref = B.args_of(B.rdir(G.smoke_tag("G1V8")))
    want = dict(cur); want.update({k: ref[k] for k in ref if k not in cur}); want.update(ARMFLAGS[arm]); return want


def live_checks(arm, tag, g, rs):
    ok = {}; cur = B.rows(B.rdir(B.tag(g, "CURRENT", 42)))
    val = lambda r, c: r.get(c) if r.get(c) not in ("", None) else None
    for col, op in LIVE[arm]:
        if op == ">0":
            ok[f"{tag} {col} > 0 on every epoch"] = bool(rs) and all(val(r, col) is not None and float(val(r, col)) > 0 for r in rs)
        elif op == "fin>0":                                        # (2026-11-23, R7) present, finite and > 0 on every epoch
            def _okfin(x):
                try:
                    v = float(x)
                except (TypeError, ValueError):
                    return False
                return math.isfinite(v) and v > 0.0
            ok[f"{tag} {col} present, finite and > 0 on every epoch"] = bool(rs) and all(_okfin(val(r, col)) for r in rs)
        elif op == "==0":
            ok[f"{tag} {col} absent or 0 on every epoch"] = bool(rs) and all(val(r, col) is None or float(val(r, col)) == 0.0 for r in rs)
        elif op == "!=cur":
            ok[f"{tag} {col} at epoch 0 differs from CURRENT (the change is live)"] = bool(rs) and bool(cur) and val(rs[0], col) is not None and val(cur[0], col) is not None \
                and val(rs[0], col) != val(cur[0], col)
        elif op == "in01":                                         # (2026-11-19, R6) consistency gate
            def _ok01(x):
                try:
                    v = float(x)
                except (TypeError, ValueError):
                    return False
                return v == v and 0.0 <= v <= 1.0
            ok[f"{tag} {col} present, finite and in [0, 1] on every epoch"] = bool(rs) and all(_ok01(val(r, col)) for r in rs)
        elif op in ("act", "act_cur"):                              # (2026-11-19, R6) activity: printed, never a gate
            vals = [val(r, col) for r in rs]
            msg = f"[activity] {tag} {col} per epoch: {vals}"
            if op == "act_cur" and cur:
                msg += f"; CURRENT epoch 0: {val(cur[0], col)}"
            if op == "act" and vals and all(v is not None and float(v) == 0.0 for v in vals):
                msg += "  WARNING: zero on every epoch (mechanism inactive, not a failure)"
            print(msg, flush=True)
        elif op == "ALL==cur":
            tr = [k for k in cur[0] if k.startswith("train_")] if cur else []
            diff = [(e, k, rs[e].get(k), cur[e].get(k)) for e in range(len(rs)) for k in tr if e < len(cur) and rs[e].get(k) != cur[e].get(k)]
            ok[f"{tag} identity: {len(tr)} train columns x {len(rs)} epochs equal to the stored CURRENT run"] = len(tr) >= 20 and len(rs) >= 2 and len(rs) <= len(cur) and not diff \
                and sorted(k for k in rs[0] if k.startswith("train_")) == sorted(tr)
            if diff:
                print("identity differences (first 3):", diff[:3])
        else:
            raise ValueError(op)
    return ok


def cell_checks(arm, tag, g, rc, stop):
    ok = {}; d = B.rdir(tag); ok[f"{tag} rc 0, one run dir"] = rc.get(tag) == 0 and d is not None
    if not d:
        return ok, None
    a = B.args_of(d); want = want_args(g, arm); want["stop_after_epoch"] = str(stop)
    bad = {k: (want.get(k), a.get(k)) for k in set(a) | set(want) if k not in B.PATHS and a.get(k) != want.get(k)}
    ok[f"{tag} args = CURRENT + parser additions + arm flags (stop {stop})"] = not bad
    if bad:
        print(tag, "args differ:", bad)
    _root = os.path.join(G.entry_route(arm)[1], "result")           # (2026-11-23) round-7 arms: the main result layout (/data is read-only)
    ok[f"{tag} run dir is under the stage route"] = os.path.realpath(d).startswith(os.path.realpath(_root) + os.sep)
    rs = B.rows(d); ok[f"{tag} {stop + 1} finite epochs"] = len(rs) == stop + 1 and B.finite(rs)
    ok.update(live_checks(arm, tag, g, rs))
    if arm in LOGLINES:
        import re
        logp = os.path.join(OUT, G.smoke_dir(arm) if stop == G.SMOKE_STOP and tag == G.smoke_tag(arm) else os.path.join(arm, "run"), tag + ".log")
        txt = open(logp).read() if os.path.isfile(logp) else ""
        for pat in LOGLINES[arm]:
            ok[f"{tag} log line /{pat[:40]}/"] = re.search(pat, txt) is not None
    return ok, d


def cells_rc(p):
    return {l.strip().split("|")[1]: int(l.split("|")[0]) for l in open(p)} if os.path.isfile(p) else {}


def show(ok):
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    return bool(ok) and all(ok.values())


def check_smoke(arm):
    so = os.path.join(OUT, G.smoke_dir(arm)); g = "flickr25k_base"; tag = G.smoke_tag(arm)
    ok, d = cell_checks(arm, tag, g, cells_rc(os.path.join(so, "cells.txt")), G.SMOKE_STOP)
    P, R = load(arm, so, lambda g: tag, lambda g: "model_state_dict.pth", groups=(g,), cur_usage=False)
    ok["smoke readings (mideval, decoding, near, collision stages, usage) present, finite, correctly shaped"] = not P
    for p in P[:20]:
        print("  problem:", p)
    t = dict(l.split() for l in open(os.path.join(so, "times.txt"))) if os.path.isfile(os.path.join(so, "times.txt")) else {}
    wall = int(t["end"]) - int(t["start"]) if "start" in t and "end" in t else None
    ok["smoke cell wall time recorded (10 s .. 3,600 s)"] = wall is not None and 10 <= wall <= 3600
    good = show(ok)
    if good:
        tf = wall / (G.SMOKE_STOP + 1)                                # seconds per Flickr epoch (4,500 rows), start-up included: conservative
        guards = {x: int(max(3600, math.ceil(3 * NEPOCH[x] * tf * ROWS_OPT[x] / 4500 / 600) * 600)) for x in GROUPS}
        json.dump({"arm": arm, "checks": ok, "smoke_wall_s": wall, "guards_s": guards}, open(os.path.join(so, "smoke_ok.json"), "w"), indent=1)
        print("guards (s):", guards)
    return 0 if good else 1


def check_cells(arm):
    assert arm not in SMOKE_ONLY, f"{arm} has a smoke cell only"
    ok = {}; rc = cells_rc(os.path.join(OUT, arm, "run", "cells.txt"))
    for g in GROUPS:
        tag = B.tag(g, arm, 42); stop = NEPOCH[g] - 1
        o, d = cell_checks(arm, tag, g, rc, stop); ok.update(o)
        if d:
            ok[f"{tag} checkpoint {B.EPOCH[g]}"] = os.path.isfile(os.path.join(d, "epoch_ckpt", B.EPOCH[g], "model_state_dict.pth"))
            last = B.rows(d)[-1].get("eval_mAP_at_R")
            ok[f"{tag} trainer evaluation at the last epoch is present and finite"] = last not in ("", None) and math.isfinite(float(last))
    return 0 if show(ok) else 1


def table(arm, R, sc):
    f4 = lambda v: "-" if v is None else f"{v:.4f}"; e3 = lambda v: f"{v:.3e}"; sl = lambda xs: " / ".join(str(x) for x in xs)
    L = []
    for g in GROUPS:
        C, A, rc, ra = R[g]["C"], R[g]["A"], R[g]["rawC"], R[g]["rawA"]; c = C[42]; p = sc["per_dataset"][g]
        L += ["", f"## {g}", "", f"| reading | CURRENT s42 (before) | {arm} s42 (after) | change | CURRENT 42-44 range |", "|---|---|---|---|---|"]

        def row(name, f, fmt=f4, ratio=False):
            b, a = f(c), f(A); rng = [f(C[s]) for s in SEEDS]
            ch = "-" if a is None or b is None else (f"x{a / b:.2f}" if ratio and b > 0 else f"{a - b:+.4f}")
            L.append(f"| {name} | {fmt(b)} | {fmt(a)} | {ch} | {fmt(min(rng))} – {fmt(max(rng))} |" if None not in rng else f"| {name} | {fmt(b)} | {fmt(a)} | {ch} | - |")
        row("mAP@R (validation queries vs opt_train DB)", lambda r: r["mAP"]); row("U/N final DNA", lambda r: r["coll"]["U_over_N"])
        row("pair collision", lambda r: r["coll"]["pair_collision"], e3, True); row("P(collision | no shared label)", lambda r: r["coll"]["unrelated_pair_collision"], e3, True)
        row("S4 (reported)", lambda r: r["S4"])
        for i in range(4):
            row(f"E1 {AXN[i]} (same codon | shared element)", lambda r, i=i: r["near"][i]["E1"]); row(f"N1 {AXN[i]} (distance <= 1 | shared element)", lambda r, i=i: r["near"][i]["N1"])
            row(f"U1 {AXN[i]} (same codon | no shared element)", lambda r, i=i: r["near"][i]["U1"], e3, True)
            row(f"decoding AP {AXN[i]}", lambda r, i=i: r["dec"]["AP"][i]); row(f"decoding coverage {AXN[i]}", lambda r, i=i: r["dec"]["cov"][i])
        L += ["", "| full retrieval DB (opt_train), slots 0-4 | CURRENT s42 | " + arm + " s42 | CURRENT s43 / s44 |", "|---|---|---|---|"]
        L.append(f"| unique codes K -> RAW -> final (N {rc[42]['N']}) | {rc[42]['K']['U']} -> {rc[42]['RAW']['U']} -> {rc[42]['BIOG']['U']} | {ra['K']['U']} -> {ra['RAW']['U']} -> {ra['BIOG']['U']} | "
                 + " ; ".join(f"{rc[s]['K']['U']} -> {rc[s]['RAW']['U']} -> {rc[s]['BIOG']['U']}" for s in (43, 44)) + " |")
        for key, nm in (("codewords_used", "codewords used of 64"), ("codons_used", "distinct RAW codons (before the bio projection)")):
            L.append(f"| {nm} | {sl(rc[42]['slots'][str(m)][key] for m in range(5))} | {sl(ra['slots'][str(m)][key] for m in range(5))} | "
                     + " ; ".join(sl(rc[s]['slots'][str(m)][key] for m in range(5)) for s in (43, 44)) + " |")
        L += ["", f"- codewords used on the first 1,000 opt_train rows (deployment forward), local slots 1-4: CURRENT {sl(R[g]['uC']['slots'][m]['used'] for m in SLOTS)}; {arm} {sl(p['used'])}",
              f"- reference screen items: (a) E1 up >= Delta_gain on {p['a_E1_up_axes']} / 4 axes (Delta_gain {['%.4f' % x for x in p['delta_gain']['E1']]}); (b) N1 {'ok' if p['b_N1_ok'] else 'FAIL'}; "
              f"(c) decoding {'ok' if p['c_dec_ok'] else 'FAIL'}; (d) harm {p['d_harm_state']} (U1 ratios {['-' if x is None else '%.3f' % x for x in p['d_U1_ratio']]}, no-label ratio "
              f"{'-' if p['d_nolabel_ratio'] is None else '%.3f' % p['d_nolabel_ratio']}); (e) mAP floor {'ok' if p['e_mAP_ok'] else 'FAIL'}, usage floor {'ok' if p['e_usage_ok'] else 'FAIL'}"]
    return L


def compare(arm, tagf=None):
    assert arm not in SMOKE_ONLY, f"{arm} has a smoke cell only"
    od = os.path.join(OUT, arm); mp, jp = os.path.join(od, "COMPARE.md"), os.path.join(od, "compare.json")
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: the comparison of this arm already exists; it is written once"); return 2
    P, R = load(arm, OUT, tagf or (lambda g: B.tag(g, arm, 42)), lambda g: f"epoch_ckpt/{B.EPOCH[g]}/model_state_dict.pth")
    head = [f"# Stage V8 — {arm}: before (CURRENT) / after, seed 42 (PREREGISTRATION.md)", "",
            "Final global-first DNA, existing scorers. E1 / N1 / U1 / S4 = held-out validation rows (+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on "
            "opt_train, read on held-out rows, PYTHONHASHSEED 0; collisions and code counts = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed per "
            "arm, validation rows only: a before / after measurement, not an adoption and not an official or test reading. The CURRENT 42-44 range shows seed spread; "
            "a change inside it is not established.", ""]
    if P:
        L = head + ["INCOMPLETE: a required input is missing, malformed or non-finite. No reading is interpreted; this is not a scientific FAIL and not a zero change.", "",
                    f"Problems ({len(P)}):"] + [f"- {p}" for p in P[:60]]
        json.dump({"arm": arm, "state": "INCOMPLETE", "problems": P}, open(jp, "w"), indent=1); open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 1
    sc = screen(R)
    L = head + table(arm, R, sc) + ["", "## Reference screen (the unchanged PREREGISTRATION_U2 sections 3-4 rule, fixed before any arm of this stage ran)", "",
                                    f"- (a) met on {sc['a_datasets']} / 3 datasets; screen {sc['state']}; without the final-usage part of (e): {sc['state_without_usage_floor']} (reported)",
                                    "- The screen asks whether same-element codon sharing rose without harm. An arm aimed at another reading (collisions, usage) is read from the table above; "
                                    "a screen FAIL through item (a) alone means 'E1 did not rise', not 'the arm harmed'."]
    json.dump({"arm": arm, "state": "COMPLETE", "screen": sc, "readings": {g: {"CURRENT": R[g]["C"], arm: R[g]["A"], "usage": {"CURRENT": R[g]["uC"], arm: R[g]["uA"]},
               "collision_stages": {"CURRENT": R[g]["rawC"], arm: R[g]["rawA"]}} for g in GROUPS}}, open(jp, "w"), indent=1, default=str)
    open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


def control():
    """This file on readings whose answer is known: the stored U2ST v4 readings must reproduce the v4 chain summary item by item (a FAIL), and
    damaged copies must give problems (INCOMPLETE), never a screen."""
    ok = {}; ref = json.load(open(os.path.join(CUR_OUT, "summary_u2.json")))
    tagf = lambda g: B.tag(g, "U2T", 42).replace("U2T_", "U2Tv3_"); ckf = lambda g: f"epoch_ckpt/{B.EPOCH[g]}/model_state_dict.pth"
    P, R = load("U2T", CUR_OUT, tagf, ckf, cur_usage=False)
    ok["stored U2ST v4 readings load with no problem"] = not P
    if not P:
        sc = screen(R)
        for g in GROUPS:
            v, p = ref["groups"][g]["arms"]["U2T"], sc["per_dataset"][g]
            ok[f"{g}: items (a)-(e) equal the v4 chain summary"] = all(p[k] == v[k] for k in ("a_E1_up_axes", "b_N1_ok", "c_dec_ok", "d_harm_state", "e_floor_ok")) \
                and all((x is None and y is None) or abs(x - y) < 1e-12 for x, y in zip(p["d_U1_ratio"], v["d_U1_ratio"]))
        ok["screen state = v4 verdict (FAIL), also without the usage floor (FAIL)"] = sc["state"] == ref["verdict"]["U2T"]["state"] == "FAIL" \
            and sc["state_without_usage_floor"] == ref["reported_floor_split"]["U2T"]["state_without_usage_floor"] == "FAIL"
    with tempfile.TemporaryDirectory() as d:
        def damaged(name, edit):
            t = os.path.join(d, name); shutil.copytree(os.path.join(CUR_OUT, "U2T"), os.path.join(t, "U2T")); edit(os.path.join(t, "U2T")); return load("U2T", t, tagf, ckf, cur_usage=False)[0]

        def ed(rel, f):
            def go(root):
                p = os.path.join(root, rel); j = json.load(open(p)); f(j); json.dump(j, open(p, "w"))
            return go
        cases = {"usage slot 4 removed": (ed("usage/nus_base_s42.json", lambda j: j["slots"].pop("4")), "not exactly local slots 1-4"),
                 "decoding AP = NaN": (ed("decoding/coco_T10W15_s42.json", lambda j: j["codon"]["D_slot_by_axis"][0].__setitem__(0, float("nan"))), "decoding AP"),
                 "near file missing": (lambda root: os.remove(os.path.join(root, "near", "flickr25k_base_s42.json")), "near: missing"),
                 "usage read from another checkpoint": (ed("usage/coco_T10W15_s42.json", lambda j: j.__setitem__("ckpt", "model_state_dict.pth")), "checkpoint"),
                 "collision stage count missing": (ed("collision/flickr25k_base_s42.json", lambda j: j["RAW"].pop("U")), "RAW.U not a count"),
                 "mAP@R = 1.5": (ed("mideval/nus_base_s42.json", lambda j: j.__setitem__("eval_mAP_at_R", 1.5)), "mAP@R")}
        for name, (edit, needle) in cases.items():
            PP = damaged(name.replace(" ", "_").replace("@", "").replace("=", ""), edit)
            ok[f"damaged input ({name}) -> problems naming it, no screen"] = bool(PP) and any(needle in x for x in PP)
    # the training-log checks on the stored CURRENT Flickr log (identity must hold for itself) and on edited copies (temporary arm names)
    g = "flickr25k_base"; cur = B.rows(B.rdir(B.tag(g, "CURRENT", 42))); col = "train_loss_wasserstein"
    def lv(ops, rs):
        LIVE["XCTL"] = ops
        try:
            return all(live_checks("XCTL", "ctl", g, rs).values())
        finally:
            LIVE.pop("XCTL")
    edit = lambda e, k, v: [dict(r, **({k: v} if i == e else {})) for i, r in enumerate(cur[:2])]
    drop = [{k: v for k, v in r.items() if k != "train_loss_plan_distill"} for r in cur[:2]]
    ok["log check ALL==cur: the stored CURRENT rows pass; one changed value, a missing column and an extra train column fail"] = lv([("*", "ALL==cur")], cur[:2]) \
        and not lv([("*", "ALL==cur")], edit(1, col, "9.9")) and not lv([("*", "ALL==cur")], drop) and not lv([("*", "ALL==cur")], edit(0, "train_new_term", "1.0")) \
        and not lv([("*", "ALL==cur")], cur[:1])
    ok["log check !=cur: identical epoch 0 fails, a changed epoch 0 passes, a missing value fails"] = not lv([(col, "!=cur")], cur[:2]) and lv([(col, "!=cur")], edit(0, col, "9.9")) \
        and not lv([(col, "!=cur")], edit(0, col, ""))
    ok["log check ==0: absent or 0.0 passes, a non-zero epoch fails"] = lv([("train_loss_plan_distill", "==0")], drop) and lv([(col, "==0")], [dict(r, **{col: "0.0"}) for r in cur[:2]]) \
        and not lv([("train_loss_plan_distill", "==0")], cur[:2])
    ok["log check >0: positive passes; zero, empty or absent fails"] = lv([(col, ">0")], cur[:2]) and not lv([(col, ">0")], edit(1, col, "0.0")) and not lv([(col, ">0")], edit(1, col, "")) \
        and not lv([("train_no_such_column", ">0")], cur[:2])
    # whole path: compare() itself (validation -> screen -> table -> files) on the U2ST readings, with a SYNTHETIC before-side usage file
    # (the U2ST usage record relabelled as the CURRENT run; temporary directory only), then a second call and a damaged copy.
    global OUT
    keep = OUT
    try:
        with tempfile.TemporaryDirectory() as d:
            import contextlib, io
            OUT = d; shutil.copytree(os.path.join(CUR_OUT, "U2T"), os.path.join(d, "U2T")); os.makedirs(os.path.join(d, "CURRENT", "usage"))
            for g in GROUPS:
                j = json.load(open(os.path.join(d, "U2T", "usage", f"{g}_s42.json"))); j["run"] = "/x/" + B.tag(g, "CURRENT", 42) + B.SUF
                json.dump(j, open(os.path.join(d, "CURRENT", "usage", f"{g}_s42.json"), "w"))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                r1 = compare("U2T", tagf); r2 = compare("U2T", tagf)
            md = open(os.path.join(d, "U2T", "COMPARE.md")).read(); js = json.load(open(os.path.join(d, "U2T", "compare.json")))
            ok["whole path on U2ST: rc 0, COMPLETE, screen FAIL in the file and the JSON, three dataset tables"] = r1 == 0 and js["state"] == "COMPLETE" and js["screen"]["state"] == "FAIL" \
                and "screen FAIL" in md and all(f"## {g}" in md for g in GROUPS) and "INCOMPLETE" not in md
            ok["whole path: the U2ST numbers of the v4 record appear (COCO mAP@R 0.4950, unique 1333 -> 708 -> 594)"] = "| 0.4950 |" in md and "1333 -> 708 -> 594" in md
            ok["whole path: a second call is refused (2) and leaves the file unchanged"] = r2 == 2 and open(os.path.join(d, "U2T", "COMPARE.md")).read() == md
            os.remove(os.path.join(d, "U2T", "COMPARE.md")); os.remove(os.path.join(d, "U2T", "compare.json"))
            j = json.load(open(os.path.join(d, "U2T", "near", "nus_base_s42.json"))); ax = next(iter(j["per_axis"])); j["per_axis"][ax]["all_pairs"]["by_distance"]["0"]["share"] = float("nan")
            json.dump(j, open(os.path.join(d, "U2T", "near", "nus_base_s42.json"), "w"))
            with contextlib.redirect_stdout(buf):
                r3 = compare("U2T", tagf)
            md3 = open(os.path.join(d, "U2T", "COMPARE.md")).read(); js3 = json.load(open(os.path.join(d, "U2T", "compare.json")))
            ok["whole path with a NaN E1: rc 1, INCOMPLETE, no screen and no table"] = r3 == 1 and js3["state"] == "INCOMPLETE" and "screen" not in js3 and "INCOMPLETE" in md3 \
                and "Reference screen" not in md3 and "| reading |" not in md3
    finally:
        OUT = keep
    good = show(ok); print("CONTROL", "PASS" if good else "FAIL"); return 0 if good else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--control"]:
        sys.exit(control())
    if len(a) == 2 and a[0] in ("--check-smoke", "--check-cells") and a[1] in ARMFLAGS:
        sys.exit(check_smoke(a[1]) if a[0] == "--check-smoke" else check_cells(a[1]))
    if len(a) == 1 and a[0] in ARMFLAGS:
        sys.exit(compare(a[0]))
    print(__doc__); sys.exit(2)
