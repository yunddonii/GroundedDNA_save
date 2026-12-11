"""Stage V8 (2026-11-17): step-wise before / after comparison of the user's five-step proposal. Each arm = the frozen CURRENT seed-42 command of
a dataset + that arm's flags, every other token byte-identical (same construction and the same pinned sources as stageV7/gen_u2v3.py). Nothing
is run here. Per arm: three cells (COCO T10W15 N44, NUS N9, Flickr N9) and one Flickr smoke (--stop_after_epoch 1 = epochs 0-1).
Usage: gen_step.py ARM   -> cmds/<tag>.cmd (refuses to overwrite a command file with different content)."""
import hashlib, os, shlex, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); V6 = os.path.join(TD, "stageV6")
ENTRY = os.path.join(V6, "fixed_sgp_lr05", "storage_entry.py"); ROUTE = "/data/yschoi/gdna_fixedh_route/steps"
SRC = {"coco": ("cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s42.cmd", "c232ed64", "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42"),
       "nus": ("cmds_v6f/td1_nus_V6fK64apG0PS_N9_s42.cmd", "b6e2b68a", "td1_nus_V6fK64apG0PS{a}_N9_s42"),
       "flickr": ("cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s42.cmd", "28a148db", "td1_flickr_V6fK64apG0PS{a}_N9_s42")}
# arm -> flags appended to CURRENT (the arm's whole change). One entry per pre-registered arm; add an entry only with its pre-registration.
ARMS = {
    "CCOT": ["--lambda_codeword_codon_sinkhorn", "0.1"],        # step 4-1: codeword -> codon Sinkhorn OT (existing v106a loss, defaults eps .1 / 30 iters)
    "G1V8": [],                                                 # CURRENT unchanged under the present source (default-off identity + parser reference); smoke cell only
    # step 2: codebook-mean anchors in training and deployment (no caption routing, no student, no distillation) + Plan Detach
    "CMR": ["--train_routing_mode", "codebook_mean", "--routing_plan_detach_pool", "--free_router", "none", "--lambda_plan_distill", "0.0", "--lambda_anchor_distill", "0.0",
            "--plan_distill_target", "premask"],   # postmask is refused without the student (inert setting reset to its default)
    "CWQ": ["--cibhash_visual_token_stage", "quantized"],       # step 4-2 (input position only): the per-slot NT-Xent reads the STE-quantised slot tokens
    "G1V9": [],                                                 # CURRENT unchanged under the source with the caption-relation term (identity + parser reference)
    "G0E": ["--codebook_update", "gradient"],                   # EMA off only (update-rule package, no semantic term)
}
# (2026-11-17, round 2: user items 2 + 3) caption-relation SupCon term on an extra canonical clean forward; per-dataset weight
# lambda_rel = 0.8 x lambda_cibhash_ntxent (COCO / NUS 1.5 -> 1.2, Flickr 1.0 -> 0.8) and the dataset's PCM relation table.
_REL = os.path.join(TD, "stagePCM", "relation", "pcm_rel_{}.npz")
_LREL = {"coco": "1.2", "nus": "1.2", "flickr": "0.8"}
_RELDS = {"coco": "coco", "nus": "nus", "flickr": "flickr25k"}
def _rel(ds, stage, gradient=False):
    f = (["--codebook_update", "gradient"] if gradient else []) + ["--lambda_caption_relation", _LREL[ds], "--caption_relation_npz", _REL.format(_RELDS[ds])]
    return f + ([] if stage == "prevq" else ["--caption_relation_stage", stage])
ARMS.update({
    "RLA": {ds: _rel(ds, "prevq") for ds in ("coco", "nus", "flickr")},                 # A: clean pre-VQ tokens, EMA
    "RLB": {ds: _rel(ds, "quantized") for ds in ("coco", "nus", "flickr")},             # B: clean STE tokens, EMA
    "RLC": {ds: _rel(ds, "bridge", gradient=True) for ds in ("coco", "nus", "flickr")}, # C: gradient bank + contrast-only bridge
})
# (2026-11-18, round 3 section 2; PREREGISTRATION_R3_BHC.md) Bi-half balanced base assignment at the codeword level
ARMS.update({
    "G1V10": [],                                                # CURRENT unchanged under the round-3 source (identity + parser reference)
    "BHC": ["--codon_bihalf", "codeword"],
    # (2026-11-18, round 3 section 3; PREREGISTRATION_R3_COMBO.md) the two combinations on RLA
    "RBH": {ds: _rel(ds, "prevq") + ["--codon_bihalf", "codeword"] for ds in ("coco", "nus", "flickr")},
    "RLX": {ds: _rel(ds, "prevq") + ["--caption_relation_exclude", "positive"] for ds in ("coco", "nus", "flickr")},
    # (2026-11-18, round 3 section 4; PREREGISTRATION_R3_RLO.md) RLA minus the four local-slot instance NT-Xent terms (global keeps 1/M)
    "RLO": {ds: _rel(ds, "prevq") + ["--cibhash_local_target", "none", "--cibhash_ntxent_slot_norm", "all"] for ds in ("coco", "nus", "flickr")},
    # (2026-11-18 23:50 user order, round 4; PREREGISTRATION_R4_CIR.md) CURRENT + the same relation term on the clean forward's LOCAL CODON
    # probabilities (expected-Hamming similarity, T / 2); same lambda rule and relation tables as RLA, no pre-VQ relation term
    "CIR": {ds: _rel(ds, "codon") for ds in ("coco", "nus", "flickr")},
})
# (2026-11-19, round 5; PREREGISTRATION_R5_TXDS.md) the local text-DNA NT-Xent on the clean forward, from CURRENT (not CIR):
# TXD = own caption only (clean diagonal control), TXS = own + relation positives (alpha .5), candidates own | P | N.
_RELNPZ = lambda ds: ["--caption_relation_npz", _REL.format(_RELDS[ds])]
ARMS.update({
    "G1V11": [],                                                # CURRENT unchanged under the round-5 source (identity + parser reference)
    "TXD": {ds: ["--text_hash_ntxent_view", "clean"] + _RELNPZ(ds) for ds in ("coco", "nus", "flickr")},
    "TXS": {ds: ["--text_hash_ntxent_view", "clean"] + _RELNPZ(ds) + ["--text_hash_ntxent_target", "relation", "--text_hash_relation_alpha", "0.5"]
            for ds in ("coco", "nus", "flickr")},
})
# (2026-11-19, round 6; PREREGISTRATION_R6_NULL.md, DESIGN_R6_NULL_GLOBAL.md C2) dustbin column with image-only eligibility, from CURRENT:
# NUL = local 4 + dustbin; NULG = NUL + the null-pooled value mixed into the global token.
ARMS.update({
    "G1V12": [],                                                # CURRENT unchanged under the round-6 source (identity + parser reference)
    "NUL": ["--routing_dustbin_kappa", "1.0"],
    "NULG": ["--routing_dustbin_kappa", "1.0", "--null_to_global"],
})
# (2026-11-23, round 7; DESIGN_R7_HARDPOOL_SLOTDEC.md + Amendment 1) from CURRENT:
# HPL = hard pooling + empty-slot soft fallback; SDC = the four local instance NT-Xent terms removed (global keeps 1/M) + the per-slot
# patch-feature decoder term at lambda_slot_recon = 0.8 x lambda_cibhash_ntxent (COCO / NUS 1.5 -> 1.2, Flickr 1.0 -> 0.8).
_LSR = {"coco": "1.2", "nus": "1.2", "flickr": "0.8"}
ARMS.update({
    "G1V13": [],                                                # CURRENT unchanged under the round-7 source (identity + parser reference)
    "HPL": ["--routing_pool_mode", "hard_top1"],
    "SDC": {ds: ["--cibhash_local_target", "none", "--cibhash_ntxent_slot_norm", "all", "--lambda_slot_recon", _LSR[ds]] for ds in ("coco", "nus", "flickr")},
})
# (2026-11-24, round 8; PREREGISTRATION_R8_HPSD.md) the two round-7 arms together, values unchanged, no source change
ARMS.update({"HPSD": {ds: ["--routing_pool_mode", "hard_top1", "--cibhash_local_target", "none", "--cibhash_ntxent_slot_norm", "all", "--lambda_slot_recon", _LSR[ds]]
                      for ds in ("coco", "nus", "flickr")}})
# flags of an arm that REPLACE a value already in the CURRENT command (argparse keeps the last occurrence); every other arm flag must be new
OVERRIDES = {"CMR": {"--free_router", "--lambda_plan_distill", "--lambda_anchor_distill", "--plan_distill_target"}}
SMOKE_ONLY = {"G1V8", "G1V9", "G1V10", "G1V11", "G1V12", "G1V13"}
SMOKE_STOP = 1
OUT = os.path.join(HERE, "cmds")
# (2026-11-23, R7) /data refuses writes (ext4 errors, read-only since 2026-11-23): the round-7 arms write their run directories to the main
# result layout /home/yschoi/GroundedDNA/result through a copy of the entry that accepts only that route. Earlier arms are unchanged.
# (2026-11-24, round 9; PREREGISTRATION_R9_CPD.md) user order "plan detach를 default로 하자": CURRENT + Plan Detach, the new default control
ARMS["CPD"] = ["--routing_plan_detach_pool"]
# (2026-11-25, round 10; docs/research_supervision_20261031/plan_W_diagnosis_20261125.md v2 section 3, supervision audit_SR_W_BB_plans_20261125 B5)
# WK3 = CPD with only lambda_wasserstein .15 -> .45 (x3, fixed in advance). The CURRENT command already holds --lambda_wasserstein 0.15; the
# appended value is the last one argparse reads (checked in the smoke's args.txt).
ARMS["WK3"] = ["--routing_plan_detach_pool", "--lambda_wasserstein", "0.45"]
OVERRIDES["WK3"] = {"--lambda_wasserstein"}
R7 = {"G1V13", "HPL", "SDC", "HPSD", "CPD", "WK3"}       # HPSD (round 8), CPD (round 9) and WK3 (round 10) keep the round-7 entry / route
ENTRY_R7 = os.path.join(HERE, "storage_entry_r7.py"); ROUTE_R7 = "/home/yschoi/GroundedDNA"


def entry_route(arm):
    return (ENTRY_R7, ROUTE_R7) if arm in R7 else (ENTRY, ROUTE)


# smoke attempt per arm (2026-11-17): a failed smoke keeps its tag and folder; a repaired smoke gets a new tag (SMK2 ...) and folder.
SMOKE_ATTEMPT = {"RLA": 2, "RLB": 2, "RLC": 2,   # attempt 1 of these stopped at the first-batch state check (text-prototype tracker)
                 "TXS": 2}                       # (2026-11-19) attempt 1 stalled after 2 iterations (DataLoader wait suspected); same flags


def _att(arm):
    n = SMOKE_ATTEMPT.get(arm, 1)
    return "" if n == 1 else str(n)


def smoke_tag(arm):
    return f"td1_flickr_V6fK64apG0PS{arm}SMK{_att(arm)}_s42"


def smoke_dir(arm):
    return f"{arm}_smoke{_att(arm)}"


def load(ds):
    p, sha8, tmpl = SRC[ds]; f = os.path.join(V6, p)
    assert hashlib.sha256(open(f, "rb").read()).hexdigest().startswith(sha8), f
    tok = shlex.split(open(f).read().strip())
    assert tok[:2] == ["python", "train_siglip2.py"] and "--no-post_eval_compositional" in tok, f
    assert tok[tok.index("--tag") + 1] == tmpl.format(a=""), f
    return tok, tmpl


def build(tok, tag, extra, stop=None, arm=None):
    t = list(tok); t[t.index("--tag") + 1] = tag
    if stop is not None:
        t[t.index("--stop_after_epoch") + 1] = str(stop)
    e, r = entry_route(arm)
    return " ".join(["python", e, "--route", r, "--"] + t[1:] + extra)


def main(arm):
    assert arm in ARMS, f"unknown arm {arm}; known: {sorted(ARMS)}"
    os.makedirs(OUT, exist_ok=True); written = []
    for ds in SRC:
        extra = ARMS[arm][ds] if isinstance(ARMS[arm], dict) else ARMS[arm]
        tok, tmpl = load(ds)
        assert {x for x in extra if x.startswith("--") and x in tok} == OVERRIDES.get(arm, set()), (ds, "arm flags already in the CURRENT command != the declared overrides")
        jobs = ([] if arm in SMOKE_ONLY else [(tmpl.format(a=arm), None)]) + ([(smoke_tag(arm), SMOKE_STOP)] if ds == "flickr" else [])
        for tag, stop in jobs:
            c = build(tok, tag, extra, stop, arm) + "\n"; p = os.path.join(OUT, tag + ".cmd")
            assert not os.path.exists(p) or open(p).read() == c, f"{p} exists with different content"
            open(p, "w").write(c); written.append((ds, tag, stop))
    for ds, tag, stop in written:                    # re-read: differs from CURRENT only by prefix, tag, stop (smoke) and the arm flags
        extra = ARMS[arm][ds] if isinstance(ARMS[arm], dict) else ARMS[arm]
        src, _ = load(ds); got = shlex.split(open(os.path.join(OUT, tag + ".cmd")).read())
        assert got[:5] == ["python", entry_route(arm)[0], "--route", entry_route(arm)[1], "--"], tag
        body = got[5:]; n = len(src) - 1; a, b = body[:n], src[1:]
        diff = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
        allowed = {b.index("--tag") + 1} | ({b.index("--stop_after_epoch") + 1} if stop is not None else set())
        assert len(a) == len(b) and all(i in allowed for i, _, _ in diff) and body[n:] == extra, (tag, diff, body[n:])
        print(f"{tag}: diffs {[(x, y) for _, x, y in diff]} + {body[n:]}")


if __name__ == "__main__":
    assert len(sys.argv) == 2, "usage: gen_step.py ARM"
    main(sys.argv[1])
