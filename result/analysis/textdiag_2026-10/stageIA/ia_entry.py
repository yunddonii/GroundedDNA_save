"""IA entry wrapper (2026-11-03; supervision directive_independent_attention_20261103.txt). Pinned sources are not edited.
  ia_entry.py --ia 0|1 -- <script.py> <args...>
--ia 1 installs, in this process only:
  (i)   ia_reader: every SemanticSinkhornRouter call -> the independent attention reader (patch-direction softmax, TAU .1; no UOT / top-p /
        axis normalisation);
  (ii)  SigLIP2SemanticOTModel.__init__ wrapper: requires --routing_space clip_dense and --free_router anchors (K = frozen CLIP dense keys,
        Q = the 512-d image-only student); sets _free_router_stage2 = True WITHOUT freezing the student, so every training forward routes with
        the image-only query (captions stay targets), and _free_router_grad = True, so the main loss reaches the query;
  (iii) forward wrapper: on caption-bearing training forwards, free_teacher_anchors = the raw CLIP caption embeddings of the 4 local axes
        (cached_text_part_raw[:, 1:5], 512, detached) -> --lambda_anchor_distill stays active with the existing has_text row mask;
  (iv)  train_siglip2.py only: the free-router validator accepts --lambda_plan_distill 0 (IA has no plan to distil) after IA's own checks;
        every other free-router check of the original validator still runs (on a copy with lambda_plan_distill 1).
--ia 0 installs nothing (default-off parity through the same runner). train_siglip2.py runs as an imported module whose own __main__ block
is executed unchanged (so the validator patch is visible); any other script runs through runpy. Prints digests and reader statistics at
exit; with --ia 1 a script during which the reader never ran exits 1. The IA mode is NOT recorded in args.txt / the checkpoint: every later
load of an IA run must go through this entry (tags contain "IA")."""
import copy, hashlib, json, os, runpy, sys

WT = "/home/yschoi/gdna_textdiag"
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(WT, "scripts"), WT, HERE):
    sys.path.insert(0, p)                                     # final order: HERE, WT, WT/scripts
import ia_reader as IR                                        # noqa: E402
import model_siglip2 as MS                                    # noqa: E402
assert MS.__file__ == os.path.join(WT, "model_siglip2.py") and IR.SRM.__file__ == os.path.join(WT, "models", "semantic_router.py")
NL = 4
TEACHER = {"set": 0, "rows": 0}

argv = sys.argv[1:]
assert argv[:1] == ["--ia"] and argv[1] in ("0", "1") and argv[2:3] == ["--"], "usage: ia_entry.py --ia 0|1 -- <script> <args>"
ON = argv[1] == "1"; script = argv[3]
dg = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()

if ON:
    IR.install(True)
    _init, _fwd = MS.SigLIP2SemanticOTModel.__init__, MS.SigLIP2SemanticOTModel.forward

    def ia_init(self, *a, **kw):
        _init(self, *a, **kw)
        if self.free_router is None or self.routing_space != "clip_dense" or int(self.free_router.dim) != 512:
            raise RuntimeError("[IA] needs --free_router anchors and --routing_space clip_dense (512-d student on frozen CLIP dense keys)")
        self._free_router_stage2 = True                       # route every training forward with the image-only query (not frozen)
        self._free_router_grad = True                         # the main loss reaches the query

    def ia_fwd(self, *a, **kw):
        out = _fwd(self, *a, **kw)
        if self.training and out.get("free_anchor_tokens") is not None:
            if str(out.get("routing_mode")) == "text" or out.get("free_teacher_anchors") is not None:
                raise RuntimeError("[IA] a caption-routed training forward reached the IA path")
            tp, ht = kw.get("cached_text_part_raw"), kw.get("cached_has_text")
            if tp is not None and ht is not None and bool(ht.any()):
                sa = out["free_anchor_tokens"]
                out["free_teacher_anchors"] = tp[:, 1:1 + NL].to(device=sa.device, dtype=sa.dtype).detach()
                TEACHER["set"] += 1; TEACHER["rows"] += int(ht.sum())
        return out

    MS.SigLIP2SemanticOTModel.__init__ = ia_init
    MS.SigLIP2SemanticOTModel.forward = ia_fwd

print(f"[ia] ia={int(ON)} tau={IR.TAU}; ia_entry.py sha256={dg(__file__)}; ia_reader.py sha256={dg(IR.__file__)}; "
      f"model_siglip2.py sha256={dg(MS.__file__)}", flush=True)
sys.argv = argv[3:]
rc = 0
try:
    if os.path.basename(script) == "train_siglip2.py":
        os.chdir(WT)
        import train_siglip2 as T                                                 # noqa: E402
        assert T.__file__ == os.path.join(WT, "train_siglip2.py"), T.__file__
        if ON:
            _orig_v = T._validate_free_router_args

            def ia_validate_free_router_args(args):
                g = lambda k, d=None: getattr(args, k, d)
                pr = []
                if str(g("free_router", "none") or "none") != "anchors": pr.append("--free_router anchors")
                if str(g("routing_space", "adapted") or "adapted") != "clip_dense": pr.append("--routing_space clip_dense")
                if float(g("lambda_plan_distill", 0) or 0) != 0.0: pr.append("--lambda_plan_distill 0")
                if float(g("lambda_wasserstein", 0) or 0) != 0.0: pr.append("--lambda_wasserstein 0")
                if not float(g("lambda_anchor_distill", 0) or 0) > 0.0: pr.append("--lambda_anchor_distill > 0")
                if float(g("lambda_cibhash_kl", 0) or 0) != 0.0: pr.append("--lambda_cibhash_kl 0")
                if str(g("plan_distill_target", "premask") or "premask") != "premask" or str(g("plan_distill_select", "all") or "all") != "all":
                    pr.append("no plan-distill target / selection options")
                if int(g("free_router_freeze_epoch", 0) or 0) != 0: pr.append("--free_router_freeze_epoch 0")
                if bool(g("routing_adaptive_topp", False)) or g("routing_topp") is not None or g("routing_topk") is not None \
                        or bool(g("routing_ambiguity_topk", False)) or g("routing_sparse_ot_gamma_per_eps") is not None:
                    pr.append("no top-p / top-k / ambiguity / sparse-OT routing option")
                if str(g("anchor_ss_source", "image") or "image") == "free_router" or float(g("anchor_ss_p_end", 0) or 0) > 0:
                    pr.append("no anchor scheduled sampling")
                if str(g("router_type", "sinkhorn")) != "sinkhorn": pr.append("--router_type sinkhorn (its forward is replaced; cross_attn is a different structure)")
                if pr:
                    raise ValueError("[IA] the IA mode requires: " + "; ".join(pr))
                a2 = copy.copy(args); a2.lambda_plan_distill = 1.0
                _orig_v(a2)                                                       # every other free-router compatibility check

            T._validate_free_router_args = ia_validate_free_router_args
        src = open(T.__file__).read(); key = "if __name__ == '__main__':"
        assert src.count(key) == 1
        exec(compile("if True:" + src.split(key, 1)[1], T.__file__, "exec"), T.__dict__)
    else:
        runpy.run_path(script, run_name="__main__")
except SystemExit as e:
    if e.code not in (None, 0):
        raise
assert sys.modules["model_siglip2"] is MS, "a different model_siglip2 module was used"
st = IR.summary() | {"teacher_target_forwards": TEACHER["set"], "teacher_target_rows": TEACHER["rows"]}
print(f"[ia] ia={int(ON)}; reader calls {st['calls']}; stats {json.dumps(st)}", flush=True)
if ON and st["calls"] == 0:
    sys.exit(1)
