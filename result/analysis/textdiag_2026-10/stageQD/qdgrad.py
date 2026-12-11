"""stageQD/qdgrad.py -- per-term gradients of quant / dna (entropy, base balance) on CURRENT-BU0 (user order 2026-12-06,
item 3: "quant와 dna가 역할이 겹친다면 ... gradient를 한 번 측정해보고"). CPU only, no training, no source change.

The forward is the 11-25 fidelity-checked trainer forward of stageWD/wdiag.py (imported, unchanged): fixed opt-train batches
(stageWD/batches, 8 x 64 rows, never a validation row), a fresh copy of the pristine model and a fresh criterion per batch,
the trainer's per-epoch setters, view 1 = cached aug0, view 2 = cached aug1, the normal EMA update between the views.

Terms (each multiplied by the weight the trainer uses):
  quant  = lambda_quant * loss_quant                     MSE(u, onehot(argmax u)), u = view-1 continuous_code [B, 15, 4]
  ent    = lambda_dna * loss_entropy                     mean per-position entropy of u
  bal    = lambda_dna * eta_base_balance * loss_base_balance   KL(U4 || batch-mean u) per position
  dna    = lambda_dna * loss_dna   (checked: = ent + bal)
  cj     = lambda_codon_joint * loss_codon_joint
  thn    = lambda_text_hash_ntxent * loss_text_hash_ntxent_add
  total  = the criterion's loss;  rest = total - quant - dna (from the same graph)
Readings
  parameter space, per group (all, codon_heads, visual_adapter, text_adapters, other): ||g_term||, ||g_term|| / ||g_total||,
    pairwise cosines (quant-ent, quant-bal, quant-dna, ent-bal, quant-rest, dna-rest, quant-cj, dna-cj, (quant+dna)-rest);
  u space (d term / d u, view 1): norms, the same cosines, split global slot (positions 0-2) / local (3-14) -- recorded but
    NOT the reading (u lives on the simplex; the softmax Jacobian removes part of these directions);
  logit space (d term / d logit = u * (g_u - <u, g_u>), exact since u = softmax(logits)): the same norms / cosines -- the reading;
  by max-probability bin of u ([.25,.4) [.4,.6) [.6,.8) [.8,.95) [.95,1]): share of positions, mean |d term / d logit| for
    quant, ent, bal and cos(quant, ent) in logit space -- where each term still pushes;
  u summary: mean max prob, mean entropy (nats, max ln 4), share of positions with max prob < .5.
Gate (per checkpoint, batch 0): this tool's total loss and g_total equal wdiag.run_batch(keep_detail=True) on the same
seed (|d| <= 1e-6 abs and 1e-5 rel) -- else exit 3. dna = ent + bal within 1e-6 rel, every number finite.
Not an Adam update share; no causal claim; a removal arm is the separate experiment.

  CUDA_VISIBLE_DEVICES='' GDNA_NUM_SEMANTIC_PARTS=5 python qdgrad.py --ckpt_dir D --epoch E --batches F --out OUT.json
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TD, "stageWD"))
import wdiag as W        # noqa: E402  (does the env / tree checks and imports MS, LS, TR from the worktree)

import copy              # noqa: E402
import random            # noqa: E402

import numpy as np       # noqa: E402
import torch             # noqa: E402

LS = W.LS
BINS = ((0.25, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.95), (0.95, 1.0000001))
PAIRS = (("quant", "ent"), ("quant", "bal"), ("quant", "dna"), ("ent", "bal"), ("quant", "rest"), ("dna", "rest"),
         ("quant", "cj"), ("dna", "cj"), ("qd", "rest"), ("quant", "thn"), ("dna", "thn"))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def grp(name):
    g = W.group_of(name)
    return "text_adapters" if g.startswith("text_adapter") else g


def cos(a, b):
    na, nb = float(a.norm()), float(b.norm())
    return float(torch.dot(a, b) / (na * nb)) if (na > 0 and nb > 0) else W.NA


def flat(gs, idx):
    return torch.cat([gs[i].flatten() for i in idx]).double()


def forward_terms(pristine, args, e, f1, f2, ck, seed):
    """the same steps as wdiag.run_batch up to the criterion call (same seed handling)."""
    model = copy.deepcopy(pristine)
    criterion = LS.DNACodonHashLoss(args).to("cpu")
    W.prepare_epoch(model, criterion, args, e)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    out1 = model(**f1)
    out2 = model(**f2)
    ld = criterion(outputs=out1, epoch=e, outputs_view2=out2, **ck)
    return model, criterion, out1, ld


def measure_batch(pristine, args, e, f1, f2, ck, seed):
    model, crit, out1, ld = forward_terms(pristine, args, e, f1, f2, ck, seed)
    lq, ld_, eta = float(crit.lambda_quant), float(crit.lambda_dna), float(crit.eta_base_balance)
    lcj, lthn = float(crit.lambda_codon_joint), float(crit.lambda_text_hash_ntxent)
    terms = {"quant": lq * ld["loss_quant"], "ent": ld_ * ld["loss_entropy"], "bal": ld_ * eta * ld["loss_base_balance"],
             "dna": ld_ * ld["loss_dna"], "cj": lcj * ld["loss_codon_joint"],
             "thn": lthn * ld["loss_text_hash_ntxent_add"], "total": ld["loss"]}
    for k, v in terms.items():
        W.require_finite_tensor(k, v)
    d_dna = abs(float(terms["dna"]) - float(terms["ent"] + terms["bal"]))
    if not d_dna <= 1e-6 * max(1.0, abs(float(terms["dna"]))):
        raise SystemExit(f"dna != ent + bal: {d_dna}")
    u = out1["continuous_code"]
    assert u is not None and u.dim() == 3 and u.shape[-1] == 4, None if u is None else tuple(u.shape)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    names, params = [n for n, _ in named], [p for _, p in named]
    order = ["quant", "ent", "bal", "dna", "cj", "thn", "total"]
    gp, gu = {}, {}
    for i, k in enumerate(order):
        t = terms[k]
        last = i == len(order) - 1
        if torch.is_tensor(t) and t.requires_grad:
            g = torch.autograd.grad(t, params + [u], retain_graph=not last, allow_unused=True)
        else:
            g = [None] * (len(params) + 1)
        gp[k] = [torch.zeros_like(p) if x is None else x.detach() for x, p in zip(g[:-1], params)]
        gu[k] = torch.zeros_like(u) if g[-1] is None else g[-1].detach()
        W.require_finite_grads(f"g_{k}", names, gp[k])
        W.require_finite_grads(f"du_{k}", ["u"], [gu[k]])
    gp["rest"] = [t - q - d for t, q, d in zip(gp["total"], gp["quant"], gp["dna"])]
    gp["qd"] = [q + d for q, d in zip(gp["quant"], gp["dna"])]
    gu["rest"] = gu["total"] - gu["quant"] - gu["dna"]
    gu["qd"] = gu["quant"] + gu["dna"]
    keys = order + ["rest", "qd"]
    # parameter space
    par = {}
    groups = sorted({grp(n) for n in names})
    for g in ["all"] + groups:
        idx = [i for i, n in enumerate(names) if g == "all" or grp(n) == g]
        fv = {k: flat(gp[k], idx) for k in keys}
        nt = float(fv["total"].norm())
        par[g] = {"n_elements": int(fv["total"].numel()),
                  "norm": {k: float(fv[k].norm()) for k in keys},
                  "rel_to_total": {k: (float(fv[k].norm()) / nt if nt > 0 else W.NA) for k in keys},
                  "cos": {f"{a}|{b}": cos(fv[a], fv[b]) for a, b in PAIRS}}
    # u space
    usp = {}
    for nm, sl in (("all", slice(None)), ("global", slice(0, 3)), ("local", slice(3, None))):
        fv = {k: gu[k][:, sl].flatten().double() for k in keys}
        nt = float(fv["total"].norm())
        usp[nm] = {"norm": {k: float(fv[k].norm()) for k in keys},
                   "rel_to_total": {k: (float(fv[k].norm()) / nt if nt > 0 else W.NA) for k in keys},
                   "cos": {f"{a}|{b}": cos(fv[a], fv[b]) for a, b in PAIRS}}
    ud = u.detach().double()
    # logit space: u = softmax(logits) in CodonHead, so d/dlogit = u * (g_u - <u, g_u>) (exact for every path through u;
    # the softmax Jacobian removes the constant-across-bases part that makes u-space directions misleading)
    gz = {k: ud * (gu[k].double() - (ud * gu[k].double()).sum(-1, keepdim=True)) for k in keys}
    lsp = {}
    for nm, sl in (("all", slice(None)), ("global", slice(0, 3)), ("local", slice(3, None))):
        fv = {k: gz[k][:, sl].flatten() for k in keys}
        nt = float(fv["total"].norm())
        lsp[nm] = {"norm": {k: float(fv[k].norm()) for k in keys},
                   "rel_to_total": {k: (float(fv[k].norm()) / nt if nt > 0 else W.NA) for k in keys},
                   "cos": {f"{a}|{b}": cos(fv[a], fv[b]) for a, b in PAIRS}}
    mx = ud.max(-1).values                                   # [B, P]
    ent = -(ud * (ud + 1e-12).log()).sum(-1)
    bins = {}
    for lo, hi in BINS:
        m = (mx >= lo) & (mx < hi)
        n = int(m.sum())
        row = {"share": n / mx.numel()}
        for k in ("quant", "ent", "bal"):
            row[f"mean_abs_dlogit_{k}"] = float(gz[k].norm(dim=-1)[m].mean()) if n else W.NA
        if n:
            a_, b_ = gz["quant"][m].flatten(), gz["ent"][m].flatten()
            row["cos_dlogit_quant_ent"] = cos(a_, b_)
        else:
            row["cos_dlogit_quant_ent"] = W.NA
        bins[f"{lo:.2f}-{min(hi, 1.0):.2f}"] = row
    res = {"lambdas": {"quant": lq, "dna": ld_, "eta_base_balance": eta, "codon_joint": lcj, "text_hash_ntxent": lthn},
           "values": {k: float(terms[k].detach()) for k in order},
           "raw": {k: float(ld[k].detach()) for k in ("loss_quant", "loss_entropy", "loss_base_balance", "loss_codon_joint")},
           "param": par, "u_space": usp, "logit_space": lsp, "logit_by_maxprob": bins,
           "u_summary": {"shape": list(u.shape), "mean_max_prob": float(mx.mean()), "mean_entropy_nats": float(ent.mean()),
                         "share_max_prob_lt_.5": float((mx < 0.5).double().mean())}}
    W.require_finite_stats({k: v for k, v in res.items()}, "res")
    return res, {"total": terms["total"].detach().clone(), "gt": dict(zip(names, gp["total"]))}


def gate_vs_wdiag(pristine, args, e, f1, f2, ck, seed, mine):
    r = W.run_batch(pristine, args, e, f1, f2, ck, seed=seed, keep_detail=True)
    det = r.pop("_detail")
    dt = abs(float(det["loss"]["loss"]) - float(mine["total"]))
    worst_abs, worst_rel, worst_key = 0.0, 0.0, None
    assert set(det["gt"]) == set(mine["gt"]), "parameter sets differ"
    for n, g in det["gt"].items():
        d = float((g.double() - mine["gt"][n].double()).abs().max()) if g.numel() else 0.0
        m = float(g.double().abs().max()) if g.numel() else 0.0
        rel = d / m if m > 0 else (0.0 if d == 0 else float("inf"))
        if d > worst_abs:
            worst_abs, worst_key = d, n
        worst_rel = max(worst_rel, rel)
    ok = bool(dt <= 1e-6 and worst_abs <= 1e-6 and worst_rel <= 1e-5)
    return {"total_abs_diff": dt, "g_total_max_abs": worst_abs, "g_total_max_rel": worst_rel, "worst_key": worst_key, "pass": ok}


def mean_tree(xs):
    """mean of numbers over batches, key by key (NA if any batch is NA)."""
    x0 = xs[0]
    if isinstance(x0, dict):
        return {k: mean_tree([x[k] for x in xs]) for k in x0}
    if isinstance(x0, list):
        return x0
    if any(isinstance(x, str) for x in xs):
        return W.NA
    return float(np.mean(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True); ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--batches", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch_ids", default=None)
    a = ap.parse_args()
    if os.path.lexists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    ckpt_dir = os.path.abspath(a.ckpt_dir)
    args = W.load_args(ckpt_dir)
    assert float(getattr(args, "lambda_bu", 0.0)) == 0.0, "this tool is for CURRENT-BU0 checkpoints"
    bat = json.load(open(a.batches))
    assert bat["dataset"] == W.ds_key(args)
    ids = [int(x) for x in a.batch_ids.split(",")] if a.batch_ids else list(range(W.N_BATCH))
    tr, _, _, _ = W.build_trainset(args)
    mp = os.path.join(ckpt_dir, "model_state_dict.pth")
    pristine = W.pristine_model(args, mp)
    out = {"ckpt_dir": ckpt_dir, "epoch": a.epoch, "model_sha256": sha256(mp), "tool_sha256": sha256(__file__),
           "wdiag_sha256": sha256(W.__file__), "batches_file": os.path.abspath(a.batches), "batch_ids": ids, "batches": {}}
    for j, b in enumerate(ids):
        rows = bat["trainset_index_batches"][b]
        W.assert_rows_opt(tr, rows, args)
        t0 = time.time()
        f1, f2, ck = W.trainer_inputs(W.collate(tr, rows), pristine)
        res, mine = measure_batch(pristine, args, a.epoch, f1, f2, ck, seed=1000 + b)
        if j == 0:
            out["gate_vs_wdiag"] = gate_vs_wdiag(pristine, args, a.epoch, f1, f2, ck, 1000 + b, mine)
            print("gate_vs_wdiag", json.dumps(out["gate_vs_wdiag"]), flush=True)
            if not out["gate_vs_wdiag"]["pass"]:
                W.dump_json(out, a.out + ".GATEFAIL.json")
                raise SystemExit(3)
        res["seconds"] = round(time.time() - t0, 1)
        out["batches"][str(b)] = res
        pa = res["param"]["all"]
        print(f"batch {b}: rel quant {pa['rel_to_total']['quant']:.4g} ent {pa['rel_to_total']['ent']:.4g} "
              f"bal {pa['rel_to_total']['bal']:.4g} cos(q,ent) {pa['cos']['quant|ent']} ({res['seconds']} s)", flush=True)
    out["mean"] = mean_tree([v for v in out["batches"].values()])
    W.require_finite_stats(out["mean"], "mean")
    W.dump_json(out, a.out + ".partial")
    os.replace(a.out + ".partial", a.out)


if __name__ == "__main__":
    main()
