"""stageEK/design/norms_probe.py -- design-time measurement for the Euclidean text_code_kl scale rule (before any EK code or run).
Read-only, CPU, opt-train batch 0 only (ED0 route B: fixed bank, no_grad). Prints token / codeword norms per local slot and, for the
current cosine logits and two candidate Euclidean logit scalings, the p_t confidence pass rate and the mode agreement with the
quantizer's Euclidean codeword.  usage: python -B norms_probe.py CKPT_DIR EPOCH BATCHES_JSON"""
import json, math, sys, os
sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageED0")
import ed0  # noqa: E402
W = ed0.W
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ckpt, ep, bf = sys.argv[1], int(sys.argv[2]), sys.argv[3]
args = W.load_args(ckpt); ed0.check_args(args)
bat = json.load(open(bf)); tr, _, _, _ = W.build_trainset(args)
pristine = W.pristine_model(args, os.path.join(ckpt, "model_state_dict.pth"))
rows = bat["trainset_index_batches"][0]; W.assert_rows_opt(tr, rows, args)
f1, f2, ck = W.trainer_inputs(W.collate(tr, rows), pristine)
out, bank, active, crit, info = ed0.route_b(pristine, args, ep, f1, 1000)
assert not info["quantizer_buffers_changed"] and info["bank_equals_pristine"]
zv = out["semantic_visual_tokens"].double(); zt = out["text_part_tokens"].double(); C = bank.double()
tv, tt, th = float(args.text_code_kl_tau_v), float(args.text_code_kl_tau_t), float(args.text_code_kl_conf_threshold)
res = {"ckpt": ckpt, "epoch": ep, "tau_v": tv, "tau_t": tt, "thr": th, "slots": {}}
def conf_of(lt, act):
    lt = lt.masked_fill(~act.unsqueeze(0), -1e9); p = F.softmax(lt, -1)
    H = -(p * p.clamp_min(1e-12).log()).sum(-1); return 1 - H / math.log(int(act.sum()))
for m in range(1, zv.shape[1]):
    act = active[m].bool(); c = C[m][act]; cn = c.norm(dim=-1)
    s2 = (cn ** 2).mean()
    r = {"n_active": int(act.sum()), "zv_norm_mean": float(zv[:, m].norm(dim=-1).mean()), "zv_norm_sd": float(zv[:, m].norm(dim=-1).std()),
         "zt_norm_mean": float(zt[:, m].norm(dim=-1).mean()), "zt_norm_sd": float(zt[:, m].norm(dim=-1).std()),
         "c_norm_mean": float(cn.mean()), "c_norm_min": float(cn.min()), "c_norm_max": float(cn.max()), "c_rms": float(s2.sqrt())}
    for side, z, tau in (("txt", zt[:, m], tt), ("img", zv[:, m], tv)):
        d2 = torch.cdist(z, C[m]) ** 2
        euc = d2.masked_fill(~act.unsqueeze(0), float("inf")).argmin(-1)
        cos = F.normalize(z, dim=-1) @ F.normalize(C[m], dim=-1).T
        cands = {"cosine": cos / tau, "euc_s2": -d2 / (2 * tau * s2),
                 "euc_zc": -d2 / (2 * tau * z.norm(dim=-1, keepdim=True) * s2.sqrt())}
        for k, lg in cands.items():
            cf = conf_of(lg, act); md = lg.masked_fill(~act.unsqueeze(0), -1e18).argmax(-1)
            r[f"{side}_{k}_conf_mean"] = float(cf.mean()); r[f"{side}_{k}_pass"] = float((cf > th).double().mean())
            r[f"{side}_{k}_mode_eq_euc"] = float((md == euc).double().mean())
    res["slots"][m] = r
print(json.dumps(res, indent=1))
