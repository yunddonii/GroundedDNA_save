"""(2026-12-03, CURT official stage) adapted copy of stageROT/official/rot_verify.py, whose expect() / resolved_ok() / build() / load()
come from stageCPDT/cpdt_verify.py (diffs in diffs/). Frozen manifest + phase gates for the CURRENT MS-COCO refit repeat (stageCURT:
tags td1_coco_V6c1fK64apG0PSLT10W15RFR_N44_s{42,43,44}, endpoint epoch_ckpt/e044 = the final weights), and the VALUE REPRODUCTION
CHECK vs the 11-05/11-09 record. Reads no official metric value except, in the released 'repro' phase, the stored record and this stage's
own score / compare outputs.
Changes against rot_verify (see diffs/curt_verify_vs_rot_verify.diff):
  targets      COCO only, 3 seeds x one endpoint (e044); no NUS / Flickr ctrl phase; no CURRENT stored codes (they are on /data: EIO)
  preflight    (supervision 2026-12-03 item 1) per seed: exactly one run dir (refit result roots), a passing cell in stageCURT cells_ok.json,
               endpoint checkpoint sha bound to its runtime sidecar (expect(), copied from cpdt_verify) AND the final weights equal to the
               endpoint weights (sha) with their own sidecar at epoch 44, run tag / seed / epoch from args.txt, sidecar and run_identity.json,
               effective args (args.txt sha + key values; endpoint args.txt = run args.txt; args rule vs the CPD refit of the same seed),
               retained source identity (core training / encode sources: current sha = PINS_CURT = the pre-refit PINS_ROT entry, mtime
               before the refit's launch); nothing under /data is read, probed or bound
  population   exactly the two MSCOCO setting1 lists (test.txt, database.txt), bound by sha and equal to the sha the ROT manifest bound
  references   (part C / table B reference rows, no re-encoding) ROT sr_coco.json / cs_coco.json / compare, CPDT compare, the ROT CS
               embedding (sha consistent with ROT's own records) and the CPDT CPD s42 e044 codes (the part-C control model)
  wiring       the CURRENT student readout is the unchanged shared one (w_v, no w_c / w_o) -- verified on real checkpoints by curt_wiring.py
  repro        value reproduction check (NOT a gate on the run: every output is produced whatever its outcome; no retry, no endpoint change)
  interp       CURRENT s42 / s43 / s44 scored; control re-score of CPD s42 equal to the stored ROT row -> reference rows allowed in table C
v2 (2026-12-03, after the v1 manifest refusal): the endpoint tag / seed / dataset come from the FINAL weights' sidecar extra
(sidecar_identity); bind_training() runs before any official file is hashed and is shared with the replay 'preflight'.
ACCESS BOUNDARY: 'manifest', 'static', 'entry' and every gate hash the bytes of official artefacts (the two setting1 lists, stored official
records, ROT / CPDT official outputs) without parsing any value. That IS official access: those commands run only inside the released
sequence (manifest -> static -> MAN_SHA substitution -> plan -> one 'all'). Only 'template' (reads no file) and the synthetic-fixture tests
run before the release.
Usage:
  curt_verify.py template OUT.json                 the manifest's shape with __FILL__ placeholders (reads no file)
  curt_verify.py preflight OUT.json                (v2) TRAINING-ONLY replay vs the real refit runs; official paths refused; labelled record
  curt_verify.py manifest OUT.json                 [released sequence] build the manifest (exclusive create) after the refit finished
  curt_verify.py static MANIFEST SHA               [released sequence] structure, preflight re-applied, population, references, sources
  curt_verify.py entry MANIFEST SHA                [released sequence] rehash every listed file; exit 1 on any change
  curt_verify.py encode | score | repro | interp MANIFEST SHA   phase gates (repro writes repro/value_reproduction.json)"""
import glob, hashlib, json, math, os, re, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; T = os.path.join(TD, "stageCURT/official"); WT = "/home/yschoi/gdna_textdiag"
OFF = os.environ.get("CURT_OFF_TEST") or os.path.join(T, "out/official")   # CURT_OFF_TEST: scratch fixtures only (tests)
R = "/home/yschoi/GroundedDNA/result"; WR = os.path.join(WT, "result"); SUF = "+bs+64+e+60+proj_lr+0.001"
STOP, H, SEEDS, DATASET = 44, 45, (42, 43, 44), "MSCOCO"
STEM = "td1_coco_V6c1fK64apG0PSLT10W15RFR_N44"        # refit repeat (stageCURT/gen_currf.py: tag RF -> RFR, nothing else)
ORIG_STEM = "td1_coco_V6c1fK64apG0PSLT10W15RF_N44"    # the 11-05 refit: run dirs and codes on /data (EIO) -- never touched; tag used as a string only
CPD_STEM = "td1_coco_V6c1fK64apG0PSLT10W15CPDRF_N44"  # args comparison: CPD refit (= CURRENT refit command + --routing_plan_detach_pool), 11-30, /home
EXPECT_N = (5000, 107218)
CURT = os.path.join(TD, "stageCURT")
CELLS_DIR = os.path.join(CURT, "out/cells"); CELLS_OK = os.path.join(CELLS_DIR, "cells_ok.json")
CURT_RECORDS = [os.path.join(CURT, f) for f in ("gen_currf.py", "run_currf.sh", "check_currf.py", "LAUNCH_SHAS_20261203.txt")] + \
    [os.path.join(CURT, "cmds", f"{STEM}_s{s}.cmd") for s in SEEDS]
STORED_GF = os.path.join(TD, "stageT/out/test_terminal_coco_gf.json")      # 11-05 refit, scored 11-09 (score_test_codes_gf)
STORED_CMP = os.path.join(TD, "stageT/out/terminal_compare_coco.json")     # 11-09 terminal_compare (CURRENT ON rows + 9 baselines)
CPDT_OFF = os.path.join(TD, "stageCPDT/out/official"); CPDT_COMPARE = os.path.join(CPDT_OFF, "compare/compare_mscoco.json")
ROT = os.path.join(TD, "stageROT/official"); ROT_OFF = os.path.join(ROT, "out/official")
ROT_MANIFEST, ROT_PINS = os.path.join(ROT, "out/official_manifest.json"), os.path.join(ROT, "PINS_ROT.txt")
ROT_COMPARE = os.path.join(ROT_OFF, "compare/compare_mscoco.json"); ROT_INTERP_OK = os.path.join(ROT_OFF, "interp_ok.json")
ROT_SR, ROT_CS = os.path.join(ROT_OFF, "interp/sr_coco.json"), os.path.join(ROT_OFF, "interp/cs_coco.json")
ROT_EMB = os.path.join(ROT_OFF, "interp/emb_coco_official.npz"); ROT_EMB_JSON = ROT_EMB + ".json"
DATASET_ROOT = "/home/yschoi/GroundedDNA/dataset"
FORBIDDEN_ROOT = "/data"


def pop_lists(root):
    return [os.path.join(root, DATASET, "setting1", f) for f in ("test.txt", "database.txt")]


POP_LISTS = pop_lists(DATASET_ROOT)
INTERP_FILES = [os.path.join(TD, "stageSR", f) for f in ("lexicon_action.txt", "lexicon_place.txt")] + \
    [f"/home/yschoi/gdna_downloads/coco_captions_2014_20261125/extracted/captions_{s}2014.json" for s in ("train", "val")] + \
    ["/home/yschoi/GroundedDNA/dataset/MSCOCO/annotations/instances_val2014.json"]
SOURCE_CORE = [os.path.join(WT, f) for f in ("config.py", "model_siglip2.py", "train_siglip2.py", "loss_siglip2.py", "dataloaders.py",
                                             "extraction_siglip2.py", "evaluation_siglip2.py", "models/semantic_router.py")]
# expected-args rule (fixed before the refit finished): the RFR args.txt may differ from the CPD refit of the same seed ONLY in the
# run-identity keys, routing_plan_detach_pool (True there, False here) and the three parser keys added on 12-03 (absent in the 11-30
# args.txt), which must hold their defaults; plus the fixed values below.
IDENT = {"tag", "date", "save_result_path", "save_log_path", "save_model_state_path"}
NEW_DEFAULTS = {"free_router_readout": "shared", "free_router_readout_rank": "192", "routing_sparse_ot_teacher_only": "False"}
ALLOWED = IDENT | {"routing_plan_detach_pool"} | set(NEW_DEFAULTS)


def want(seed):
    return {"routing_plan_detach_pool": "False", "free_router": "anchors", "use_gumbel_softmax": "False", "hash_target_mode": "siglip_cos",
            "num_semantic_parts": "5", "random_seed": str(seed), "stop_after_epoch": str(STOP), "epoch": "60", "lr_schedule_horizon": "60",
            "epoch_checkpoint_every": "5", "val_split_ratio": "0.0", "selection_mode": "refit", "evaluation": "False", "final_epoch_eval": "True",
            "sinkhorn_schedule_horizon": str(H), "sinkhorn_epsilon_init": "1.0", "sinkhorn_epsilon_final": "0.1", "dataset": DATASET,
            "dataset_dir": DATASET_ROOT, "codon_input_mix": "top1", **NEW_DEFAULTS}


KEYVALS = sorted(set(want(42)) | {"tag", "lambda_wasserstein", "codebook_size", "num_codebooks", "keep_final_checkpoint"})
SHARED_ROUTER = {"queries": [4, 768], "w_k": [768, 768], "w_v": [768, 768], "norm.weight": [768], "norm.bias": [768]}   # curt_wiring.py (real checkpoints)
RX = re.compile(r"^(\S+?)-{2,}(\S.*)$")
# ------------------------------------------------------------------ value reproduction check (frozen 2026-12-03, before any official value)
RULE = {"name": "value reproduction check vs the 11-05/11-09 record (historical comparison only)",
        "precision": "exact: every compared leaf must be equal as parsed from JSON (binary64 floats compared with ==, i.e. bit-for-bit; NaN equals "
                     "NaN; bool only equals bool; ints and strings by ==); no tolerance",
        "why_exact": "the scorer is deterministic: re-scoring the same stored CURRENT NUS / Flickr codes on 10-30, 11-30 and 12-03 reproduced all "
                     "484 non-artifact fields of each run record bit-for-bit (12 run records); any tolerance would hide a changed code row",
        "fields": "GF scorer run record (score_test_codes_gf): every leaf of the stored 11-09 run record except 'run' (run-dir path) and "
                  "'full.input_artifacts.*' (code-file path, inode, mtimes, zip bytes: differ by construction); terminal_compare ours_on row: "
                  "every leaf except 'dir', plus the record's R, policy and canonical_rule. A stored field missing in the new record = not reproduced.",
        "outcome": "per seed REPRODUCED or NOT REPRODUCED; a NOT REPRODUCED seed is labelled 'refit repeat, not the 11-05 model' everywhere",
        "scope": "historical comparison only: not a training target, not an endpoint selector, not a retry criterion; equal values do not prove "
                 "identical codes or weights; whatever the outcome every output is produced, nothing is retried, no endpoint is changed"}
LABEL_NOT = "refit repeat, not the 11-05 model"
LABEL_OK = "refit repeat; official values reproduce the 11-05/11-09 record (not a proof of identical codes or weights)"
EXCL_GF, EXCL_GF_PREFIX, EXCL_CMP = ("run",), ("full.input_artifacts",), ("dir",)


def _under_data(q):
    q = os.path.normpath(q)
    return q == FORBIDDEN_ROOT or q.startswith(FORBIDDEN_ROOT + "/")


def no_data(p):
    """refuse a path on the failing /data disk before it is opened, probed or hashed: the path itself, or any symlink on its way whose
    target (read with readlink, never followed into /data) lies under /data (e.g. <dataset_dir>/MSCOCO/images -> /data/...)."""
    parts = os.path.normpath(os.path.abspath(str(p))).split(os.sep)[1:]; cur, hops = "/", 0
    while parts:
        nxt = os.path.join(cur, parts.pop(0))
        assert not _under_data(nxt), f"refusing a /data path: {p}"
        if os.path.islink(nxt):                       # lstat of a component that is not under /data
            hops += 1; assert hops < 40, p
            tgt = os.readlink(nxt); tgt = os.path.normpath(tgt if os.path.isabs(tgt) else os.path.join(cur, tgt))
            assert not _under_data(tgt), f"refusing {p}: {nxt} -> {tgt} (/data)"
            parts = tgt.split(os.sep)[1:] + parts; cur = "/"
        else:
            cur = nxt
    return p


def sha(p):
    h = hashlib.sha256()
    with open(no_data(p), "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cname(ep):
    return os.path.basename(os.path.dirname(os.path.dirname(ep.rstrip("/")))) + "__" + os.path.basename(ep.rstrip("/"))


def run_dirs(tag):
    """every run dir of a tag in both refit result roots (the stageCURT nodir() roots); exactly one, under R, is required"""
    return sorted(glob.glob(os.path.join(R, f"*_{tag}{SUF}")) + glob.glob(os.path.join(WR, f"*_{tag}{SUF}")))


def one_run_dir(tag):
    m = run_dirs(tag)
    assert len(m) == 1 and m[0].startswith(R + "/"), (tag, m)
    return m[0]


def args_txt(p):
    a = {}
    for ln in open(no_data(p)):
        m_ = RX.match(ln.rstrip("\n"))
        if m_:
            a[m_.group(1)] = m_.group(2)
    return a


def args_rule(refit_args, cmp_args, seed):
    """[] when the RFR args.txt obeys the rule against the CPD refit args.txt of the same seed, else the list of violations."""
    a, v = args_txt(refit_args), args_txt(cmp_args); bad = []
    changed = {x for x in set(a) | set(v) if a.get(x) != v.get(x)}
    extra = sorted(changed - ALLOWED)
    if extra:
        bad.append(f"keys changed outside the rule: {extra}")
    for x, w in want(seed).items():
        if a.get(x) != w:
            bad.append(f"{x} = {a.get(x)!r}, want {w!r}")
    if a.get("tag") != f"['{STEM}_s{seed}']":
        bad.append(f"tag {a.get('tag')!r}")
    if v.get("tag") != f"['{CPD_STEM}_s{seed}']" or v.get("routing_plan_detach_pool") != "True" or v.get("random_seed") != str(seed):
        bad.append("the comparison file is not the CPD refit of this seed")
    return bad


def expect(ep, stop):
    """(cpdt_verify.expect, unchanged) The operating point the endpoint must resolve to: the sidecar (model_state_dict.pth.runtime.json, the
    file resolve_inference_epoch reads) must describe this checkpoint (sha) at epoch = the fixed stop; its effective epsilon must equal the
    annealed value from the run's own args at that epoch (no legacy fallback: a missing sidecar fails the build)."""
    sc = json.load(open(os.path.join(ep, "model_state_dict.pth.runtime.json"))); a = args_txt(os.path.join(ep, "args.txt"))
    ck = sha(os.path.join(ep, "model_state_dict.pth"))
    assert sc["checkpoint_sha256"] == ck and int(sc["checkpoint_epoch_zero_based"]) == stop, (ep, sc.get("checkpoint_epoch_zero_based"))
    Hh = int(sc["sinkhorn_schedule_horizon"]); ei, ef = float(sc["sinkhorn_epsilon_init"]), float(sc["sinkhorn_epsilon_final"])
    assert (Hh, ei, ef) == (int(a["sinkhorn_schedule_horizon"]), float(a["sinkhorn_epsilon_init"]), float(a["sinkhorn_epsilon_final"])), ep
    assert abs(float(sc["effective_sinkhorn_epsilon"]) - ef) <= 1e-12 and stop >= Hh - 1, (ep, sc["effective_sinkhorn_epsilon"])  # stop at / past the anneal end
    return {"epoch": stop, "effective_sinkhorn_epsilon": float(sc["effective_sinkhorn_epsilon"]), "sinkhorn_schedule_horizon": Hh, "ckpt_sha256": ck}


def resolved_ok(rep, runs):
    """(cpdt_verify.resolved_ok, unchanged) encode_report 'resolved' entries vs the manifest expectations, run by run in order."""
    rs = rep.get("resolved") or []
    if [r.get("endpoint") for r in rs] != [r["endpoint"] for r in runs]:
        return False, "resolved endpoints differ"
    for r, t in zip(rs, runs):
        e = t["expect"]
        if not (r["load_run_epoch"] == r["model_current_epoch"] == r["resolved_epoch"] == e["epoch"] and r["source"] == "checkpoint_metadata"
                and r["annealing"] is True and r["sinkhorn_schedule_horizon"] == e["sinkhorn_schedule_horizon"] and r["checkpoint_sha256"] == e["ckpt_sha256"]
                and r["model_sinkhorn_epsilon"] is not None and abs(float(r["model_sinkhorn_epsilon"]) - e["effective_sinkhorn_epsilon"]) <= 1e-12
                and abs(float(r["effective_sinkhorn_epsilon"]) - e["effective_sinkhorn_epsilon"]) <= 1e-12):
            return False, f"resolution differs for {t['endpoint']}"
    return True, "ok"


def wiring_ok(rep, runs):
    """encode_report 'wiring' (remote_test_codes, unchanged copy of the ROT tool): per endpoint the UNCHANGED shared student readout
    (args and model readout 'shared', free_router tensors exactly queries / w_k / w_v / norm, no w_c / w_o)."""
    ws = rep.get("wiring") or []
    if [w.get("endpoint") for w in ws] != [r["endpoint"] for r in runs]:
        return False, "wiring endpoints differ"
    for w in ws:
        if not (w.get("args_free_router_readout") == w.get("router_readout") == w.get("model_free_router_readout") == "shared"
                and w.get("router_tensors") == SHARED_ROUTER):
            return False, f"readout wiring differs for {w.get('endpoint')}"
    return True, "ok"


def pin_map(p):
    return {ln.split("  ", 1)[1].rstrip("\n"): ln.split("  ", 1)[0] for ln in open(p) if "  " in ln}


def source_identity(launch_ns, pins_curt, pins_rot):
    """retained source identity of the core training / encode sources: sha now, PINS_CURT entry, the pre-refit PINS_ROT entry (12:08, before
    the refit's launch), mtime before the launch (= earliest RFR run args.txt mtime). Every PINS_CURT source outside the analysis tree must
    also predate the launch."""
    pc, pr = pin_map(pins_curt), pin_map(pins_rot); rec = {"launch_mtime_ns": launch_ns, "files": {}}; bad = []
    for f in SOURCE_CORE:
        st = os.stat(no_data(f)); h = sha(f)
        r = {"sha256": h, "mtime_ns": st.st_mtime_ns, "pins_curt": pc.get(f), "pins_rot_pre_refit": pr.get(f), "before_launch": st.st_mtime_ns < launch_ns}
        rec["files"][f] = r
        if not (h == r["pins_curt"] == r["pins_rot_pre_refit"] and r["before_launch"]):
            bad.append(f"source {f}: sha {h[:12]} PINS_CURT {str(r['pins_curt'])[:12]} PINS_ROT {str(r['pins_rot_pre_refit'])[:12]} before launch {r['before_launch']}")
    late = sorted(f for f in pc if not f.startswith(TD + "/") and os.stat(no_data(f)).st_mtime_ns >= launch_ns)
    rec["pinned_sources_modified_after_launch"] = late
    bad += [f"pinned source modified after the refit launch: {f}" for f in late]
    return rec, bad


def cell_head(log):
    """git HEAD line of a stageCURT cell log (informational: the tree carries uncommitted changes, so HEAD alone is not the source identity)"""
    for ln in open(log, errors="replace"):
        if ln.startswith("HEAD="):
            return ln.strip()[5:]
    return None


SIDECAR = "model_state_dict.pth.runtime.json"


def sidecar_identity(ep, d, tag, s):
    """(v2, 2026-12-03) run tag / seed / dataset of the endpoint. The trainer writes them ONLY into the final weights' sidecar extra
    (train_siglip2.py 2860-2890); an epoch-checkpoint sidecar extra carries checkpoint_role / excluded only (1616-1626). The caller has
    already asserted final-weights sha == endpoint sha, so the final extra identifies the endpoint bytes; the endpoint's own extra must
    name the slim epoch-checkpoint role. v1 read the tag from the endpoint extra and refused the real runs
    (verification/STEP1_REFUSAL_20261203.txt; v1 copy in v1_preserved/)."""
    ex_ep = json.load(open(os.path.join(ep, SIDECAR))).get("extra", {})
    ex_fin = json.load(open(os.path.join(d, SIDECAR))).get("extra", {})
    assert ex_ep.get("checkpoint_role") == "epoch_checkpoint_slim", (ep, "endpoint sidecar role", ex_ep)
    assert ex_fin.get("tag") == tag and int(ex_fin.get("random_seed", -1)) == s and ex_fin.get("dataset") == DATASET, (d, "final sidecar identity", ex_fin)
    return {"endpoint": ex_ep, "final": ex_fin}


def bind_training(files):
    """(v2) the TRAINING-ONLY preflight, shared by 'manifest' (run FIRST, before any official file is hashed) and the offline replay
    'preflight': cells_ok, refit records, the two PIN lists, core sources, then per seed the run dir / endpoint / final weights / sidecars /
    args / run_identity / cell, then the retained source identity. Opens no official list, part-C file, stored official record or ROT /
    CPDT official output. Fills `files` (path -> sha256); returns (targets, source_identity record)."""
    def add(p):
        files[no_data(p)] = sha(p)
    cells = json.load(open(CELLS_OK)); assert cells.get("mode") == "cells", CELLS_OK
    assert sorted(c.get("tag") for c in cells["cells"]) == sorted(f"{STEM}_s{s}" for s in SEEDS), "cells_ok: tags"
    for p in [CELLS_OK, os.path.join(CELLS_DIR, "cells.txt"), os.path.join(T, "PINS_CURT.txt"), ROT_PINS] + CURT_RECORDS + SOURCE_CORE:
        add(p)
    launch = None; targets = []
    for s in SEEDS:
        tag = f"{STEM}_s{s}"; d = one_run_dir(tag); ep = os.path.join(d, "epoch_ckpt", f"e{STOP:03d}")
        cell = [c for c in cells["cells"] if c.get("tag") == tag]
        assert len(cell) == 1 and cell[0].get("dir") == d and cell[0].get("ok") is True and cell[0].get("one_dir") is True, (tag, "not one passing refit cell")
        cmp_ = os.path.join(one_run_dir(f"{CPD_STEM}_s{s}"), "args.txt")
        for f in [os.path.join(ep, x) for x in ("model_state_dict.pth", "args.txt", "model_state_dict.pth.runtime.json")] + \
                 [os.path.join(d, x) for x in ("model_state_dict.pth", "model_state_dict.pth.runtime.json", "args.txt", "run_identity.json", "log.csv", "config.pt")] + \
                 [cmp_, os.path.join(CELLS_DIR, tag + ".log")]:
            add(f)
        bad = args_rule(os.path.join(ep, "args.txt"), cmp_, s); assert not bad, (ep, bad)
        assert files[os.path.join(ep, "args.txt")] == files[os.path.join(d, "args.txt")], (ep, "endpoint args.txt differs from the run's")
        e = expect(ep, STOP); fin = expect(d, STOP)     # final weights: own sidecar at epoch 44, same checkpoint bytes as the endpoint
        assert fin["ckpt_sha256"] == e["ckpt_sha256"], (d, "final weights differ from epoch_ckpt/e044")
        ri = json.load(open(os.path.join(d, "run_identity.json"))); a = args_txt(os.path.join(ep, "args.txt"))
        ident = {"seed": ri.get("seed"), "dataset": ri.get("dataset"), "selection_mode": ri.get("selection_mode"),
                 "stop_after_epoch": ri.get("stop_after_epoch"), "val_split_ratio": ri.get("val_split_ratio"), "digest": ri.get("digest")}
        assert (ident["seed"], ident["dataset"], ident["selection_mode"], ident["stop_after_epoch"], float(ident["val_split_ratio"])) == \
            (s, DATASET, "refit", STOP, 0.0), (d, ident)
        sc = sidecar_identity(ep, d, tag, s)      # v2: tag / seed / dataset from the FINAL sidecar; endpoint sidecar role checked
        launch = min(launch or 1 << 62, os.stat(os.path.join(d, "args.txt")).st_mtime_ns)
        targets.append({"seed": s, "tag": tag, "orig_tag": f"{ORIG_STEM}_s{s}", "run_dir": d, "endpoint": ep, "code_name": cname(ep),
                               "comparison_args": cmp_, "expect": e, "final_weights": {"path": os.path.join(d, "model_state_dict.pth"), **fin},
                               "args_sha256": files[os.path.join(ep, "args.txt")], "args_key_values": {k: a.get(k) for k in KEYVALS},
                               "run_identity": ident, "sidecar_extra": sc, "cell": cell[0], "cell_head": cell_head(os.path.join(CELLS_DIR, tag + ".log"))})
    src, sbad = source_identity(launch, os.path.join(T, "PINS_CURT.txt"), ROT_PINS); assert not sbad, sbad
    return targets, src


def build(out):
    man = {"scope": "CURT official stage: CURRENT MS-COCO refit repeat s42 / s43 / s44 at e044 (user order 2026-12-03; /data EIO)",
           "files": {}, "targets": [], "expect_n": list(EXPECT_N), "outputs": OFF, "value_reproduction_rule": RULE,
           "args_rule": {"ident": sorted(IDENT), "allowed_changed": sorted(ALLOWED), "new_defaults": NEW_DEFAULTS, "want_seed42": want(42)},
           "interp_files": INTERP_FILES, "population_lists": list(POP_LISTS), "source_core": SOURCE_CORE,
           "stored": {"gf": STORED_GF, "compare": STORED_CMP}, "not_bound_on_data": "the 11-05 run dirs and official codes (/data, EIO): missing",
           "verifier_revision": "v2 (2026-12-03): sidecar identity from the final weights' sidecar; training-only preflight first"}

    def add(p):
        man["files"][no_data(p)] = sha(p)
    man["targets"], man["source_identity"] = bind_training(man["files"])     # v2: training-only checks first, then official files
    for p in POP_LISTS + INTERP_FILES:
        add(p)
    # population = the bytes the ROT stage read (its manifest bound the same two lists)
    rm = json.load(open(ROT_MANIFEST))
    assert all(rm["files"].get(p) == man["files"][p] for p in POP_LISTS), "population lists differ from the ROT manifest's"
    assert all(rm["files"].get(p) == man["files"][p] for p in INTERP_FILES), "part-C files differ from the ROT manifest's"
    for p in (STORED_GF, STORED_CMP, CPDT_COMPARE, ROT_MANIFEST, ROT_COMPARE, ROT_INTERP_OK, ROT_SR, ROT_CS, ROT_EMB, ROT_EMB_JSON):
        add(p)
    man["reference"] = reference_consistency(man["files"])
    for p in man["reference"]["control_npz"]:
        add(p)
    with open(out, "x") as f:
        json.dump(man, f, indent=1)
    print(out, sha(out), len(man["files"]), "files")


def reference_consistency(files):
    """ROT / CPDT reference inputs agree with ROT's own records (interp_ok shas, CS embedding sha) and name the CPDT CPD s42 e044 code dir
    that ROT scored as CPD_s42_P (the part-C control model; its npz shas must equal those recorded in ROT's sr_coco.json)."""
    io = json.load(open(ROT_INTERP_OK))["datasets"]["mscoco"]; cs = json.load(open(ROT_CS)); sr = json.load(open(ROT_SR))
    ej = json.load(open(ROT_EMB_JSON))
    assert files[ROT_SR] == io["sr_sha256"] and files[ROT_CS] == io["cs_sha256"], "ROT sr / cs files differ from ROT interp_ok"
    assert files[ROT_EMB] == cs["emb"]["sha256"] == ej["sha256"] and cs["emb"]["path"] == ROT_EMB, "ROT CS embedding differs from ROT's records"
    assert (sr["population"]["kind"], sr["population"]["n_query"], sr["population"]["n_gallery"]) == ("official", *EXPECT_N), "ROT SR population"
    assert list(sr["models"]) == list(cs["models"]) == ["RO_P", "RO_L", "CPD_s42_P", "CPD_s43_P", "CPD_s44_P"], "ROT reference models"
    ctl = sr["models"]["CPD_s42_P"]["codes"]; d = ctl["input"]
    assert d == os.path.join(CPDT_OFF, "codes", "mscoco", cname(os.path.join(one_run_dir(f"{CPD_STEM}_s42"), "epoch_ckpt", f"e{STOP:03d}"))), d
    npzs = [os.path.join(d, "extract_query.npz"), os.path.join(d, "extract_db.npz")]
    assert [sha(p) for p in npzs] == [ctl["q_sha256"], ctl["g_sha256"]], "CPDT CPD s42 codes differ from those ROT scored"
    return {"control_model": "CTRL_CPD_s42_P", "control_codes": d, "control_npz": npzs, "rot_row": "CPD_s42_P", "emb": ROT_EMB,
            "rows": ["RO_P", "RO_L", "CPD_s42_P", "CPD_s43_P", "CPD_s44_P"]}


def template(out):
    """The manifest's shape before the refit has finished: every path pattern the builder resolves and binds, sha256 = __FILL__. Reads no file."""
    F = "__FILL__"; t = {"status": "TEMPLATE (curt_verify.py template; the real manifest is written by 'manifest' after the refit, released sequence)",
                         "files": {p: F for p in [CELLS_OK, os.path.join(CELLS_DIR, "cells.txt"), os.path.join(T, "PINS_CURT.txt"), ROT_PINS]
                                   + CURT_RECORDS + POP_LISTS + INTERP_FILES + SOURCE_CORE
                                   + [STORED_GF, STORED_CMP, CPDT_COMPARE, ROT_MANIFEST, ROT_COMPARE, ROT_INTERP_OK, ROT_SR, ROT_CS, ROT_EMB, ROT_EMB_JSON]},
                         "population_lists": list(POP_LISTS), "source_core": SOURCE_CORE, "expect_n": list(EXPECT_N), "outputs": OFF,
                         "access": "building, static, entry and plan hash official lists / stored official records / ROT and CPDT official outputs = "
                                   "official access; released sequence only: manifest -> static -> MAN_SHA -> plan -> one all launch",
                         "value_reproduction_rule": RULE, "not_bound_on_data": "the 11-05 run dirs and official codes (/data, EIO): missing",
                         "args_rule": {"ident": sorted(IDENT), "allowed_changed": sorted(ALLOWED), "new_defaults": NEW_DEFAULTS, "want_seed42": want(42)},
                         "targets": [], "reference": {"control_codes": os.path.join(CPDT_OFF, "codes/mscoco", f"<run of *_{CPD_STEM}_s42{SUF}>__e044"),
                                                      "control_npz": ["extract_query.npz: " + F, "extract_db.npz: " + F]}}
    for s in SEEDS:
        d = os.path.join(R, f"<one dir>*_{STEM}_s{s}{SUF}"); ep = os.path.join(d, "epoch_ckpt", f"e{STOP:03d}")
        t["targets"].append({"seed": s, "tag": f"{STEM}_s{s}", "orig_tag": f"{ORIG_STEM}_s{s}", "run_dir": d, "endpoint": ep,
                             "files": [os.path.join(ep, x) for x in ("model_state_dict.pth", "args.txt", "model_state_dict.pth.runtime.json")]
                             + [os.path.join(d, x) for x in ("model_state_dict.pth", "model_state_dict.pth.runtime.json", "args.txt", "run_identity.json", "log.csv", "config.pt")]
                             + [os.path.join(R, f"<one dir>*_{CPD_STEM}_s{s}{SUF}", "args.txt"), os.path.join(CELLS_DIR, f"{STEM}_s{s}.log")],
                             "expect": {"epoch": STOP, "sinkhorn_schedule_horizon": H, "effective_sinkhorn_epsilon": 0.1, "ckpt_sha256": F},
                             "final_weights": {"ckpt_sha256": "== expect.ckpt_sha256"}, "args_sha256": F})
    with open(out, "x") as f:
        json.dump(t, f, indent=1)
    print(out)


def load(mp, want_sha):
    got = sha(mp); assert got == want_sha, f"manifest sha {got} != {want_sha}"
    m = json.load(open(mp)); bad = [p for p, h in m["files"].items() if not os.path.isfile(no_data(p)) or sha(p) != h]
    assert not bad, f"changed / missing: {bad[:3]}"
    return m


def population_bad(m):
    """exactly the two MSCOCO setting1 lists, each bound with its current sha; every endpoint's args.txt resolves them; no other
    test.txt / database.txt / train.txt / setting1 file bound."""
    bad = []
    listed = sorted(p for p in m["files"] if os.path.basename(p) in ("test.txt", "database.txt", "train.txt")
                    or os.path.basename(os.path.dirname(p)) == "setting1")
    if listed != sorted(POP_LISTS):
        bad.append(f"population lists bound {listed} != required {sorted(POP_LISTS)}")
    if m.get("population_lists") != list(POP_LISTS):
        bad.append("manifest population_lists != the required two")
    for p in POP_LISTS:
        if p not in m["files"] or not os.path.isfile(p) or sha(p) != m["files"][p]:
            bad.append(f"population list {p}: missing or sha differs")
    for t in m["targets"]:
        a = args_txt(os.path.join(t["endpoint"], "args.txt"))
        for f in ("test.txt", "database.txt"):
            if os.path.join(a.get("dataset_dir", ""), a.get("dataset", ""), "setting1", f) not in POP_LISTS:
                bad.append(f"{t['endpoint']}: resolves a {f} outside the two lists")
    return bad


def static_training(m):
    """(v2) the training-only part of static (structure, per-seed preflight re-applied, source / refit-record binding, /data, source identity)."""
    bad = []
    ts = m["targets"]
    if [t["seed"] for t in ts] != list(SEEDS):
        bad.append(f"seeds {[t.get('seed') for t in ts]}")
    if len({t["code_name"] for t in ts}) != len(ts):
        bad.append("code names not unique")
    for t in ts:
        s, ep, d = t["seed"], t["endpoint"], t["run_dir"]
        try:
            if one_run_dir(t["tag"]) != d or t["tag"] != f"{STEM}_s{s}":
                bad.append(f"s{s}: run dir / tag")
        except AssertionError as ex:
            bad.append(f"s{s}: run dirs {ex}")
        if ep != os.path.join(d, "epoch_ckpt", f"e{STOP:03d}") or cname(ep) != t["code_name"] or t["expect"]["epoch"] != STOP:
            bad.append(f"s{s}: endpoint naming / epoch")
        for f in ("model_state_dict.pth", "args.txt", "model_state_dict.pth.runtime.json"):
            for base in (ep, d):
                if os.path.join(base, f) not in m["files"]:
                    bad.append(f"s{s}: {base}/{f} not bound")
        if m["files"].get(os.path.join(ep, "model_state_dict.pth")) != t["expect"]["ckpt_sha256"] or \
                m["files"].get(os.path.join(d, "model_state_dict.pth")) != t["expect"]["ckpt_sha256"]:
            bad.append(f"s{s}: endpoint / final checkpoint sha != expect")
        if m["files"].get(os.path.join(ep, "args.txt")) != t["args_sha256"] or m["files"].get(os.path.join(d, "args.txt")) != t["args_sha256"]:
            bad.append(f"s{s}: args.txt sha")
        try:
            if expect(ep, STOP) != t["expect"] or expect(d, STOP)["ckpt_sha256"] != t["expect"]["ckpt_sha256"]:
                bad.append(f"s{s}: sidecar expectation changed")
        except (AssertionError, KeyError, OSError) as ex:
            bad.append(f"s{s}: sidecar {ex}")
        try:                                                    # v2: sidecar identity re-applied (final extra + endpoint role)
            if sidecar_identity(ep, d, t["tag"], s) != t["sidecar_extra"]:
                bad.append(f"s{s}: sidecar identity changed")
        except (AssertionError, KeyError, OSError, TypeError, ValueError) as ex:
            bad.append(f"s{s}: sidecar identity {ex}")
        bad += [f"s{s}: {x}" for x in args_rule(os.path.join(ep, "args.txt"), t["comparison_args"], s)]
        a = args_txt(os.path.join(ep, "args.txt"))
        if {k: a.get(k) for k in KEYVALS} != t["args_key_values"]:
            bad.append(f"s{s}: args key values")
        if not (t["cell"].get("ok") is True and t["cell"].get("dir") == d):
            bad.append(f"s{s}: cell")
    if not all(f in m["files"] for f in SOURCE_CORE + CURT_RECORDS + [CELLS_OK]):
        bad.append("source / refit-record files not bound")
    if any(p == FORBIDDEN_ROOT or p.startswith(FORBIDDEN_ROOT + "/") for p in m["files"]):
        bad.append("a /data path is bound")
    try:
        src, sbad = source_identity(m["source_identity"]["launch_mtime_ns"], os.path.join(T, "PINS_CURT.txt"), ROT_PINS)
        bad += sbad
        if {f: r["sha256"] for f, r in src["files"].items()} != {f: r["sha256"] for f, r in m["source_identity"]["files"].items()}:
            bad.append("source identity changed since the manifest")
    except (OSError, KeyError) as ex:
        bad.append(f"source identity: {ex}")
    return bad


def static(m, msha):
    """structure + preflight re-applied on the bound files (load() already rehashed every file) + population + references + sources.
    (v2) the training-only part is static_training(), shared with the offline replay 'preflight'."""
    bad = static_training(m)
    if not all(f in m["files"] for f in INTERP_FILES):
        bad.append("part-C files not bound")
    bad += population_bad(m)
    try:
        if reference_consistency(m["files"]) != m["reference"]:
            bad.append("reference inputs changed")
    except (AssertionError, KeyError, OSError) as ex:
        bad.append(f"reference inputs: {ex}")
    print(json.dumps({"static": "OK" if not bad else "FAIL", "bad": bad}))
    return not bad


def encode(m, msha):
    """three encode processes (one per seed, one GPU each): OFF/codes/s<seed>/encode_report.json + <code_name>/extract_{query,db}.npz"""
    res = {"manifest_sha256": msha, "runs": {}}; ok = True
    pins = pin_map(os.path.join(T, "PINS_CURT.txt"))
    for t in m["targets"]:
        cd = os.path.join(OFF, "codes", f"s{t['seed']}"); rep = json.load(open(os.path.join(cd, "encode_report.json")))
        rok = rep["runs"] == [t["endpoint"]] and rep["limit"] == 0 and rep.get("tool") == "remote_test_codes" \
            and all(rep["splits"][s]["items"] == rep["splits"][s]["dataset_len"] for s in ("query", "db")) \
            and (rep["splits"]["query"]["items"], rep["splits"]["db"]["items"]) == tuple(EXPECT_N)
        rv, why = resolved_ok(rep, [t]); wv, wwhy = wiring_ok(rep, [t])
        rr = {"report_ok": bool(rok), "resolved": {"ok": rv, "reason": why, "entries": rep.get("resolved")}, "wiring": {"ok": wv, "reason": wwhy}}
        for s, n in zip(("query", "db"), EXPECT_N):
            p = os.path.join(cd, t["code_name"], f"extract_{s}.npz"); z = np.load(p); bi = z["base_indices"]
            rr[s] = {"path": p, "sha256": sha(p), "N": int(bi.shape[0]),
                     "ok": bool(bi.shape == (n, 15) and bi.min() >= 0 and bi.max() <= 3 and z["codebook_indices"].shape == (n, 5)
                                and len(z["image_paths"]) == n and len(set(z["image_paths"].tolist())) == n and z["multi_hot_labels"].shape == (n, 80))}
        others = sorted(set(os.listdir(cd)) - {"encode_report.json", t["code_name"]})
        lf = rep.get("loaded_files") or []; unp = [f for f in lf if pins.get(f) != sha(f)]
        rr["loaded_files"] = {"n": len(lf), "unpinned_or_changed": unp}; rr["unexpected_entries"] = others
        rr["ok"] = bool(rok and rv and wv and rr["query"]["ok"] and rr["db"]["ok"] and lf and not unp and not others)
        ok &= rr["ok"]; res["runs"][t["code_name"]] = rr
    res["pass"] = bool(ok); print(json.dumps({"pass": ok, "bad": [n for n, r in res["runs"].items() if not r["ok"]]}))
    if ok:
        with open(os.path.join(OFF, "encode_ok.json"), "x") as f:
            json.dump(res, f, indent=1)
    return ok


def score(m, msha):
    """after the runner moved each OFF/codes/s<seed>/<code_name> to OFF/codes/mscoco/: the npz bytes are those encode_ok bound; the GF scorer
    scored exactly the three runs with the global-first policy and no projection failure."""
    eo = json.load(open(os.path.join(OFF, "encode_ok.json")))
    res = {"manifest_sha256": msha, "encode_ok_sha256": sha(os.path.join(OFF, "encode_ok.json"))}
    moved = {t["code_name"]: all(sha(os.path.join(OFF, "codes", "mscoco", t["code_name"], f"extract_{s}.npz")) == eo["runs"][t["code_name"]][s]["sha256"]
                                 for s in ("query", "db")) for t in m["targets"]}
    sp = os.path.join(OFF, "score", "score_mscoco_gf.json"); s = json.load(open(sp)); by = {}
    for r in s["runs"]:
        by.setdefault(cname(str(r["run"])), []).append(r)
    want_n = [t["code_name"] for t in m["targets"]]
    res.update({"moved_codes_unchanged": moved, "sha256": sha(sp), "policy": s.get("projection_policy"),
                "scored_all": sorted(by) == sorted(want_n) and all(len(v) == 1 for v in by.values()),
                "seeds": {n: by[n][0].get("seed") for n in want_n if n in by},
                "no_proj_failure": all(all(int(v or 0) == 0 for v in (by[n][0].get("proj_failed") or [1])) for n in want_n if n in by)})
    res["pass"] = bool(all(moved.values()) and res["scored_all"] and res["no_proj_failure"] and "global" in str(res["policy"]).lower()
                       and res["seeds"] == {t["code_name"]: t["seed"] for t in m["targets"]})
    print(json.dumps({k: res[k] for k in ("moved_codes_unchanged", "scored_all", "no_proj_failure", "pass")}))
    if res["pass"]:
        with open(os.path.join(OFF, "score_ok.json"), "x") as f:
            json.dump(res, f, indent=1)
    return res["pass"]


# ------------------------------------------------------------------ value reproduction check
def flat(x, pre=""):
    out = {}
    if isinstance(x, dict) and x:
        for k, v in x.items():
            out.update(flat(v, f"{pre}.{k}" if pre else str(k)))
    elif isinstance(x, list) and x:
        for i, v in enumerate(x):
            out.update(flat(v, f"{pre}[{i}]"))
    else:
        out[pre] = x
    return out


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def compare_record(stored, new, excl_keys=(), excl_prefix=()):
    """every leaf of the stored record (minus the exclusions) must exist in the new record and be equal (same()); exact, no tolerance."""
    def keep(k):
        top = re.split(r"[.\[]", k, maxsplit=1)[0]
        return top not in excl_keys and not any(k == p or k.startswith(p + ".") or k.startswith(p + "[") for p in excl_prefix)
    fs, fn = flat(stored), flat(new)
    fields = sorted(k for k in fs if keep(k))
    missing = [k for k in fields if k not in fn]
    differ = [{"field": k, "stored": fs[k], "new": fn[k],
               "new_minus_stored": (fn[k] - fs[k]) if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (fs[k], fn[k])) else None}
              for k in fields if k in fn and not same(fs[k], fn[k])]
    extra = sorted(k for k in fn if keep(k) and k not in fs)
    return {"n_fields": len(fields), "n_equal": len(fields) - len(missing) - len(differ), "missing_in_new": missing, "differ": differ,
            "extra_in_new": extra, "reproduced": bool(fields) and not missing and not differ}


def one_row(rows, pred, what):
    hit = [r for r in rows if pred(r)]
    assert len(hit) == 1, f"{what}: {len(hit)} rows"
    return hit[0]


def reproduction(m, stored_gf, stored_cmp, new_gf, new_cmp):
    """per seed: the new GF scorer run record vs the stored 11-09 run record, the new compare ours_on row vs the stored one."""
    for c, what in ((stored_cmp, "stored compare"), (new_cmp, "new compare")):
        assert int(c["R"]) == 5000 and str(c["policy"]).startswith("global_first"), f"{what}: R / policy"
    assert new_cmp.get("ours_off") in ([], None) and new_cmp.get("baselines") == {}, "new compare: ours_off / baselines present"
    assert len(new_cmp["ours_on"]) == len(SEEDS), "new compare: ours_on rows"
    out = {"rule": RULE, "seeds": {}}
    for t in m["targets"]:
        s = t["seed"]
        sg = one_row(stored_gf["runs"], lambda r: int(r["seed"]) == s and f"_{ORIG_STEM}_s{s}+bs" in str(r["run"]), f"stored GF s{s}")
        ng = one_row(new_gf["runs"], lambda r: cname(str(r["run"])) == t["code_name"], f"new GF s{s}")
        assert int(ng["seed"]) == s, f"new GF s{s}: seed {ng.get('seed')}"
        sc = one_row(stored_cmp["ours_on"], lambda r: int(r["seed"]) == s, f"stored compare s{s}")
        nc = one_row(new_cmp["ours_on"], lambda r: int(r["seed"]) == s, f"new compare s{s}")
        assert os.path.basename(str(nc["dir"]).rstrip("/")) == t["code_name"], f"new compare s{s}: dir"
        assert nc["status"] == "ok" and nc["crosscheck"]["ok"] is True and int(nc["code_len"]) == 15, f"new compare s{s}: status / crosscheck"
        rec = lambda c, row: {"row": row, "R": c["R"], "policy": c["policy"], "canonical_rule": c["canonical_rule"]}
        g = compare_record(sg, ng, EXCL_GF, EXCL_GF_PREFIX)
        c = compare_record(rec(stored_cmp, sc), rec(new_cmp, nc), (), tuple(f"row.{x}" for x in EXCL_CMP))
        okk = g["reproduced"] and c["reproduced"]
        out["seeds"][str(s)] = {"tag": t["tag"], "orig_tag": t["orig_tag"], "status": "REPRODUCED" if okk else "NOT REPRODUCED",
                                "label": LABEL_OK if okk else LABEL_NOT, "gf_record": g, "compare_row": c,
                                "headline": {"stored_bio_mAP_at_R": sg["bio_mAP_at_R"], "new_bio_mAP_at_R": ng["bio_mAP_at_R"],
                                             "stored_compare_mAP_at_R": sc["mAP_at_R"], "new_compare_mAP_at_R": nc["mAP_at_R"]},
                                "artifacts_not_compared": {"stored": sg.get("full", {}).get("input_artifacts"), "new": ng.get("full", {}).get("input_artifacts")}}
    out["n_reproduced"] = sum(v["status"] == "REPRODUCED" for v in out["seeds"].values())
    out["all_reproduced"] = out["n_reproduced"] == len(SEEDS)
    return out


def repro(m, msha):
    """[released] writes OFF/repro/value_reproduction.json (exclusive) whatever the outcome; False only when the inputs are incomplete."""
    so = sha(os.path.join(OFF, "score_ok.json"))
    out = reproduction(m, json.load(open(STORED_GF)), json.load(open(STORED_CMP)),
                       json.load(open(os.path.join(OFF, "score", "score_mscoco_gf.json"))), json.load(open(os.path.join(OFF, "compare", "compare_mscoco.json"))))
    out.update({"manifest_sha256": msha, "score_ok_sha256": so, "complete": True,
                "inputs": {p: sha(p) for p in (STORED_GF, STORED_CMP, os.path.join(OFF, "score", "score_mscoco_gf.json"), os.path.join(OFF, "compare", "compare_mscoco.json"))}})
    os.makedirs(os.path.join(OFF, "repro"), exist_ok=True)
    with open(os.path.join(OFF, "repro", "value_reproduction.json"), "x") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({s: v["status"] for s, v in out["seeds"].items()}))
    return True


# ------------------------------------------------------------------ interp gate
def interp_models(m):
    """part-C models of this stage, in order: CURRENT s42 / s43 / s44 (new codes) and the control re-score of the CPDT CPD s42 codes."""
    return [(f"CURRENT_s{t['seed']}", os.path.join(OFF, "codes", "mscoco", t["code_name"])) for t in m["targets"]] + \
        [(m["reference"]["control_model"], m["reference"]["control_codes"])]


def close(a, b, tol):
    fa, fb = flat(a), flat(b)
    if set(fa) != set(fb):
        return False
    for k in fa:
        x, y = fa[k], fb[k]
        if isinstance(x, float) and isinstance(y, float) and tol > 0:
            if not (abs(x - y) <= tol or (math.isnan(x) and math.isnan(y))):
                return False
        elif not same(x, y):
            return False
    return True


def reference_control(m, sr, cs, rsr, rcs):
    """the control re-score (CTRL_CPD_s42_P) must equal ROT's stored CPD_s42_P row: SR exact (A, pairs, coverage, GF records, npz shas,
    population, coverage rows, axis status, own-slot list, tool bytes); CS: counts / tie exact-or-1e-12, s@k / s_rand |diff| <= 1e-12 (float64
    BLAS dot products), oracle, coverage, G3 pairs and the embedding sha. Pass -> table C may show the stored ROT / CPD reference rows."""
    c, r = m["reference"]["control_model"], m["reference"]["rot_row"]; d = {}
    a, b = sr["models"].get(c, {}), rsr["models"][r]
    strip = lambda x: {k: v for k, v in x.get("codes", {}).items() if k != "input"}
    d["sr_row"] = a.get("status") == "scored" and all(close(a.get(k), b.get(k), 0) for k in ("A", "pairs", "coverage")) and close(strip(a), strip(b), 0)
    d["sr_record"] = all(close(sr.get(k), rsr.get(k), 0) for k in ("population", "coverage_rows", "axis_status", "own_slot", "gf_policy"))
    d["sr_tools_same_bytes"] = sorted(sr["tools"].values()) == sorted(rsr["tools"].values())
    x, y = cs["models"].get(c, {}), rcs["models"][r]
    d["cs_row"] = x.get("status") == "scored" and close({k: v for k, v in x.items() if k != "codes"}, {k: v for k, v in y.items() if k != "codes"}, 1e-12)
    d["cs_record"] = close(cs.get("oracle"), rcs.get("oracle"), 1e-12) and close(cs.get("coverage"), rcs.get("coverage"), 0) \
        and cs["G3"]["pairs"] == rcs["G3"]["pairs"] and cs["emb"]["sha256"] == rcs["emb"]["sha256"] and cs.get("established") == rcs.get("established")
    d["pass"] = all(d.values())
    return d


def interp(m, msha):
    res = {"manifest_sha256": msha, "repro_sha256": sha(os.path.join(OFF, "repro", "value_reproduction.json"))}
    want_n = [n for n, _ in interp_models(m)]; cur = [n for n in want_n if n.startswith("CURRENT_")]
    p, q = os.path.join(OFF, "interp", "sr_coco.json"), os.path.join(OFF, "interp", "cs_coco.json")
    s, c = json.load(open(p)), json.load(open(q)); res["sr_sha256"], res["cs_sha256"] = sha(p), sha(q)
    pop = lambda x: (x["population"]["kind"], x["population"]["n_query"], x["population"]["n_gallery"]) == ("official", *EXPECT_N)
    res["sr_models"] = list(s["models"]) == want_n and all(s["models"][n].get("status") == "scored" for n in cur)
    res["sr_inputs"] = all((s["models"].get(n) or {}).get("codes", {}).get("input") == d for n, d in interp_models(m))
    res["cs_models"] = list(c["models"]) == want_n and all(c["models"][n].get("status") == "scored" for n in cur)
    res["cs_inputs"] = all((c["models"].get(n) or {}).get("codes", {}).get("input") == d for n, d in interp_models(m))
    res["sr_population"], res["cs_population"] = pop(s), pop(c)
    res["cs_g3"] = c["G3"]["pass"] is True; res["cs_emb"] = c["emb"]["path"] == m["reference"]["emb"] and c["emb"]["sha256"] == m["files"][m["reference"]["emb"]]
    res["unavailable"] = {n: v.get("reason") for n, v in list(s["models"].items()) + list(c["models"].items()) if v.get("status") != "scored"}
    res["cs_established"] = c.get("established")
    ok = all(res[k] for k in ("sr_models", "sr_inputs", "cs_models", "cs_inputs", "sr_population", "cs_population", "cs_g3", "cs_emb"))
    try:
        res["reference_control"] = reference_control(m, s, c, json.load(open(ROT_SR)), json.load(open(ROT_CS)))
    except (KeyError, TypeError) as ex:
        res["reference_control"] = {"pass": False, "error": f"{type(ex).__name__}: {ex}"}
    res["pass"] = bool(ok); print(json.dumps({"pass": ok, "reference_control": res["reference_control"]}))
    if ok:
        with open(os.path.join(OFF, "interp_ok.json"), "x") as f:
            json.dump(res, f, indent=1)
    return ok


PREFLIGHT_DEFERRED = [
    "population lists (MSCOCO setting1 test.txt / database.txt): hashed and compared with the ROT manifest -> released manifest only",
    "part-C files (lexicons, caption JSONs, instances): hashed and compared with the ROT manifest -> released manifest only",
    "stored official records (11-09 GF / compare) bound -> released manifest only",
    "ROT / CPDT reference records, CS embedding, control npz (reference_consistency) -> released manifest only",
    "static: population_bad, part-C binding, reference consistency; entry / phase gates -> released sequence only"]
PREFLIGHT_RAN = [
    "cells_ok mode == cells and the three RFR tags", "sha256 of cells_ok / cells.txt / PINS_CURT / PINS_ROT / refit records / core sources",
    "per seed: exactly one run dir across result roots; the passing cell; sha256 of endpoint + final weights / args / sidecars / run_identity / log / config / CPDRF args / cell log",
    "per seed: args rule vs the same-seed CPDRF args; endpoint args.txt == run args.txt",
    "per seed: expect(e044) (checkpoint sha == sidecar, epoch 44, epsilon schedule) and expect(final); final sha == e044 sha",
    "per seed: run_identity (seed, dataset, refit, stop 44, val 0.0)",
    "per seed: sidecar_identity (v2): endpoint role epoch_checkpoint_slim; final extra tag / random_seed / dataset",
    "retained source identity (sha == PINS_CURT == PINS_ROT, mtime before launch; pinned non-analysis files before launch)",
    "static_training on the replay record (structure, naming, re-applied preflight, source / refit-record binding, no /data, source identity)"]


def _official_refusal(opened):
    """audit hook: record every opened path; refuse (PermissionError) any official list / part-C file / stored official record / ROT or CPDT
    official output / this stage's out/official / /data. Installed only by 'preflight'."""
    forb = {os.path.abspath(p) for p in POP_LISTS + INTERP_FILES + [STORED_GF, STORED_CMP, CPDT_COMPARE, ROT_MANIFEST, ROT_COMPARE,
                                                                    ROT_INTERP_OK, ROT_SR, ROT_CS, ROT_EMB, ROT_EMB_JSON]}
    pre = tuple(os.path.abspath(p) + "/" for p in (ROT_OFF, CPDT_OFF, OFF, FORBIDDEN_ROOT))

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes)):
            q = os.path.abspath(os.fsdecode(args[0])); opened.append(q)
            if q in forb or q.startswith(pre) or os.path.basename(q) in ("test.txt", "database.txt"):
                raise PermissionError(f"preflight replay refuses an official / forbidden path: {q}")
    sys.addaudithook(hook)


def preflight(out):
    """(v2) TRAINING-ONLY offline replay against the real refit runs: bind_training() + static_training(), with every official path refused
    by an audit hook. Writes a labelled record (exclusive create) -- never an official manifest, never an 'all static passed' claim."""
    opened = []; _official_refusal(opened)
    files = {}; targets, src = bind_training(files)
    pseudo = {"files": files, "targets": targets, "source_identity": src}
    bad = static_training(pseudo)
    rec = {"kind": "CURT v2 TRAINING-ONLY preflight replay (not an official manifest; official paths refused by an audit hook)",
           "verdict": "TRAINING PREFLIGHT OK" if not bad else "TRAINING PREFLIGHT FAIL", "bad": bad, "ran": PREFLIGHT_RAN,
           "deferred_official_dependent": PREFLIGHT_DEFERRED, "targets": targets, "source_identity": src, "files": files,
           "opened_paths": sorted(set(opened))}
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({"preflight": rec["verdict"], "bad": bad, "files": len(files), "opened": len(rec["opened_paths"])}))
    return not bad


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "manifest":
        build(sys.argv[2]); sys.exit(0)
    if cmd == "preflight":
        sys.exit(0 if preflight(sys.argv[2]) else 1)
    if cmd == "template":
        template(sys.argv[2]); sys.exit(0)
    m = load(sys.argv[2], sys.argv[3])
    if cmd == "entry":
        print("entry OK", len(m["files"]), "files"); sys.exit(0)
    sys.exit(0 if {"static": static, "encode": encode, "score": score, "repro": repro, "interp": interp}[cmd](m, sys.argv[3]) else 1)
