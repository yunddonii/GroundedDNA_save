"""stageWD/fidelity_harness.py -- record the first training step of the REAL trainer (plan_W_diagnosis_20261125.md v2, 2.4-1).

Runs /home/yschoi/gdna_textdiag/train_siglip2.py as __main__ (the way stageV8/storage_entry_r7.py does: compiled source,
__file__ under a route directory, cwd = the worktree) with the run's own command line, on CPU, with these patches only:
  (a) right after SigLIP2SemanticOTModel.__init__ returns, the epoch checkpoint is loaded (strict=False; only backbone.* may
      be missing) and the trainer's args object is recorded;
  (b) set_current_epoch, set_gumbel_tau, set_anchor_ss, set_anchor_mix_alpha and the criterion's `epoch` kwarg are forced to
      the target epoch E (the trainer's loop is at e = 0);
  (c) the first two training-mode forward calls: kwargs, tensor outputs, the torch / numpy / python RNG states right before
      the first call, model + criterion buffers before the first and after the second call;
  (d) the criterion call: kwargs (outputs excluded) and the loss dict;
  (e) the first optimizer.step(): per-parameter .grad of the model, then stop BEFORE stepping (no parameter is updated).
Everything the trainer writes goes to a fresh route directory under stageWD/harness_runs/ with a unique --tag; the real
run directories are never touched. Safety net: a third training forward or a second criterion call aborts.

  CUDA_VISIBLE_DEVICES='' GDNA_NUM_SEMANTIC_PARTS=5 python fidelity_harness.py --cmd_file CMD --ckpt_dir D --epoch E --out REC.pt
"""
import argparse
import os
import random
import shlex
import sys
import time
import types

import numpy as np
import torch

WT = "/home/yschoi/gdna_textdiag"
HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(WT, "scripts"), WT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise SystemExit("CPU only: run with CUDA_VISIBLE_DEVICES=''")
if os.environ.get("GDNA_NUM_SEMANTIC_PARTS") != "5":
    raise SystemExit("run with GDNA_NUM_SEMANTIC_PARTS=5")
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))

import model_siglip2 as MS   # noqa: E402
import loss_siglip2 as LS    # noqa: E402
for _m in (MS, LS):
    assert _m.__file__.startswith(WT + "/"), _m.__file__


class StopAfterFirstStep(Exception):
    pass


def tensors(d):
    return {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in d.items()
            if torch.is_tensor(v) or v is None or isinstance(v, (bool, int, float, str, list, tuple))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd_file", required=True); ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--epoch", type=int, required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ckpt = os.path.join(os.path.abspath(a.ckpt_dir), "model_state_dict.pth")
    E = int(a.epoch)
    toks = shlex.split(open(a.cmd_file).read())
    i = [k for k, t in enumerate(toks) if os.path.basename(t) == "train_siglip2.py"]
    assert len(i) == 1, "the command must name train_siglip2.py once"
    argv = toks[i[0] + 1:]
    j = argv.index("--tag")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    argv[j + 1] = argv[j + 1] + f"_WDH{E:03d}_{stamp}"
    route = os.path.join(HERE, "harness_runs", f"route_{os.path.basename(a.cmd_file).replace('.cmd', '')}_e{E:03d}_{stamp}")
    os.makedirs(os.path.join(route, "result"), exist_ok=False)
    assert "--no-post_eval_compositional" in argv

    rec = {"ckpt_dir": os.path.abspath(a.ckpt_dir), "epoch": E, "cmd_file": os.path.abspath(a.cmd_file), "argv": argv,
           "route": route, "fwd": [], "forced": []}
    st = {"model": None, "crit": None, "n_fwd": 0, "n_crit": 0}

    def snap():
        s = {"model:" + n: b.detach().clone() for n, b in st["model"].named_buffers()}
        if st["crit"] is not None:
            s.update({"crit:" + n: b.detach().clone() for n, b in st["crit"].named_buffers()})
        return s

    # (a) checkpoint right after construction
    o_init = MS.SigLIP2SemanticOTModel.__init__

    def init(self, args, *pa, **kw):
        o_init(self, args, *pa, **kw)
        res = self.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
        bad = [k for k in res.missing_keys if "backbone." not in k]
        assert not bad and not res.unexpected_keys, (bad[:5], res.unexpected_keys[:5])
        rec["trainer_args"] = {k: repr(v) for k, v in vars(args).items()}
        st["model"] = self
    MS.SigLIP2SemanticOTModel.__init__ = init

    # (b) per-epoch setters forced to E
    import math
    def tau_E(args):
        if not bool(getattr(args, "gumbel_tau_anneal", True)):
            return float(getattr(args, "gumbel_tau", 1.0))
        ti, tf = float(getattr(args, "gumbel_tau_init", 2.0)), float(getattr(args, "gumbel_tau_final", 0.3))
        return tf + (ti - tf) * 0.5 * (1.0 + math.cos(math.pi * (E / max(int(args.epoch) - 1, 1))))

    o_sce, o_tau = MS.SigLIP2SemanticOTModel.set_current_epoch, MS.SigLIP2SemanticOTModel.set_gumbel_tau
    o_ss, o_mix = MS.SigLIP2SemanticOTModel.set_anchor_ss, MS.SigLIP2SemanticOTModel.set_anchor_mix_alpha

    def sce(self, e):
        rec["forced"].append(("set_current_epoch", int(e), E)); return o_sce(self, E)

    def tau(self, t):
        args = sys.modules["__main__"].__dict__.get("args")
        v = tau_E(args) if args is not None else t
        rec["forced"].append(("set_gumbel_tau", float(t), float(v))); return o_tau(self, v)

    def ss(self, p, gen=None):
        args = sys.modules["__main__"].__dict__.get("args")
        trm = sys.modules["__main__"].__dict__
        v = trm["_anchor_ss_p_for_epoch"](E, args) if args is not None and "_anchor_ss_p_for_epoch" in trm else p
        rec["forced"].append(("set_anchor_ss", float(p), float(v))); return o_ss(self, v, gen)

    def mix(self, al):
        args = sys.modules["__main__"].__dict__.get("args")
        trm = sys.modules["__main__"].__dict__
        v = trm["_anchor_mix_alpha_for_epoch"](E, args) if args is not None and "_anchor_mix_alpha_for_epoch" in trm else al
        rec["forced"].append(("set_anchor_mix_alpha", float(al), float(v))); return o_mix(self, v)
    MS.SigLIP2SemanticOTModel.set_current_epoch = sce
    MS.SigLIP2SemanticOTModel.set_gumbel_tau = tau
    MS.SigLIP2SemanticOTModel.set_anchor_ss = ss
    MS.SigLIP2SemanticOTModel.set_anchor_mix_alpha = mix

    # (c) first two training forwards
    o_fwd = MS.SigLIP2SemanticOTModel.forward

    def fwd(self, *pa, **kw):
        if not self.training:
            return o_fwd(self, *pa, **kw)
        assert not pa, "positional forward args are not recorded"
        n = st["n_fwd"]; st["n_fwd"] += 1
        if n >= 2:
            raise RuntimeError("[harness] a third training forward before the first optimizer.step")
        if n == 0:
            rec["rng"] = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
            rec["buf0"] = snap()
        kws = tensors(kw)
        out = o_fwd(self, *pa, **kw)
        rec["fwd"].append({"kwargs": kws, "out": {k: v.detach().clone() for k, v in out.items() if torch.is_tensor(v)},
                           "routing_mode": out.get("routing_mode")})
        if n == 1:
            rec["buf1"] = snap()
        return out
    MS.SigLIP2SemanticOTModel.forward = fwd

    # (d) criterion
    o_cinit, o_cfwd = LS.DNACodonHashLoss.__init__, LS.DNACodonHashLoss.forward

    def cinit(self, *pa, **kw):
        o_cinit(self, *pa, **kw); st["crit"] = self
    LS.DNACodonHashLoss.__init__ = cinit

    def cfwd(self, *pa, **kw):
        if not self.training:
            return o_cfwd(self, *pa, **kw)
        st["n_crit"] += 1
        if st["n_crit"] > 1:
            raise RuntimeError("[harness] a second training criterion call before the first optimizer.step")
        assert not pa
        rec["forced"].append(("criterion_epoch", kw.get("epoch"), E))
        kw["epoch"] = E
        rec["crit_kwargs"] = tensors({k: v for k, v in kw.items() if not k.startswith("outputs") and k != "epoch"})
        rec["crit_kwargs"].update({k: None for k in ("outputs_notext", "outputs_notext_view2", "outputs_clean")
                                   if kw.get(k) is None})
        rec["crit_outputs_none"] = {k: kw.get(k) is None for k in ("outputs_notext", "outputs_notext_view2", "outputs_clean")}
        ld = o_cfwd(self, *pa, **kw)
        rec["loss"] = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in ld.items()}
        return ld
    LS.DNACodonHashLoss.forward = cfwd

    # (e) first optimizer.step: record grads, stop before stepping
    def step(self, *pa, **kw):
        m = st["model"]
        rec["grads"] = {n: (p.grad.detach().clone() if p.grad is not None else None)
                        for n, p in m.named_parameters() if p.requires_grad}
        rec["optimizer_param_count"] = sum(len(g["params"]) for g in self.param_groups)
        raise StopAfterFirstStep()
    torch.optim.Adam.step = step

    os.chdir(WT)
    sys.argv = ["train_siglip2.py"] + argv
    TRp = os.path.join(WT, "train_siglip2.py")
    mod = types.ModuleType("__main__")
    mod.__dict__.update(__file__=os.path.join(route, "train_siglip2.py"), __cached__=None, __loader__=None, __package__="",
                        __spec__=None)
    sys.modules["__main__"] = mod
    t0 = time.time()
    stopped = False
    try:
        exec(compile(open(TRp).read(), TRp, "exec"), mod.__dict__)
    except StopAfterFirstStep:
        stopped = True
    rec["stopped_at_first_step"] = stopped
    rec["seconds"] = round(time.time() - t0, 1)
    rec["n_train_forwards"], rec["n_criterion_calls"] = st["n_fwd"], st["n_crit"]
    assert stopped and len(rec["fwd"]) == 2 and "grads" in rec and "loss" in rec, "harness did not reach the first step"
    torch.save(rec, a.out)
    print(f"[harness] recorded first step: W {float(rec['loss']['loss_wasserstein']):.6f} loss {float(rec['loss']['loss']):.6f} "
          f"grads {len(rec['grads'])} forced {sorted(set(f[0] for f in rec['forced']))} ({rec['seconds']} s) -> {a.out}", flush=True)
    os._exit(0)    # DataLoader workers of the interrupted epoch must not keep the process alive


if __name__ == "__main__":
    main()
