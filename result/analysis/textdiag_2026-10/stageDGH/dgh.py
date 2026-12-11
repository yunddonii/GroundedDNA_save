"""DGH (2026-11-02; supervision directive_dgh_20261102.txt). Direct global head on a frozen working parent.
Per image-only view: parent RAW 15 nt -> current global-first BIOG p = (p_g, s); s = the parent's FINAL BIOG local 12 nt (kept exactly).
F(s) = {g in 64 codons : [g, s] passes every bio constraint (is_valid_batch)}; p_g is always in F(s).
H: [z0 (parent pre-VQ global token, quantizer_input[:, 0], 768) ; onehot(s) (48)] -> Linear 816->128 -> GELU -> Linear 128->64 (last layer
weight / bias 0). logit_g = delta * 1[g = p_g] + H_g, infeasible g masked; delta = .01 -> step 0 argmax == p_g on every image (exact identity).
Final code = [codon(argmax_g logit_g), s] (valid by construction; global-first BIOG re-applied is the identity). Training (only H): masked
softmax (temperature 1) x the 64 x 3 x 4 codon one-hot table -> global soft marginals; STE hard + soft - sg(soft) on the global 3 nt; local
12 nt constant; DNACodonHashLoss._loss_ntxent_dna on the full 15 nt, tau .3; 200 steps, batch 64, Adam 1e-4, wd 0, half A, last step.
The parent stays in deployment (suffix, prior, z0): the new path bypasses the global VQ / codon head; it does not remove them.
  dgh.py train --result_dir PARENT --out_dir OUT --ids_json RCP_OUT.json [--smoke K]
  import dgh; dgh.install(H_PATH)   (deployment forward patch used by dgh_score.py / eval_dgh.py)"""
import argparse, hashlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stageGD"))
import numpy as np, torch                                   # noqa: E402
import torch.nn as nn                                       # noqa: E402
import torch.nn.functional as F                             # noqa: E402
import global_dna as GD                                     # noqa: E402  (worktree modules asserted there)
from dna_utils.bio_constraints import is_valid_batch        # noqa: E402
MS = GD.MS
DELTA, TEMP, HID = 0.01, 1.0, 128
CODONS = np.array([[c // 16, (c // 4) % 4, c % 4] for c in range(64)], dtype=np.int64)            # [64, 3]
TABLE = F.one_hot(torch.from_numpy(CODONS), 4).float()                                             # [64, 3, 4]


class Head(nn.Module):
    def __init__(self, d_z=768):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_z + 48, HID), nn.GELU(), nn.Linear(HID, 64))
        nn.init.zeros_(self.net[2].weight); nn.init.zeros_(self.net[2].bias)

    def forward(self, z0, s):
        return self.net(torch.cat([z0.float(), F.one_hot(s, 4).float().flatten(1)], 1))


def parent_final(raw):
    """raw [B,15] (any int array / tensor) -> BIOG [B,15] int64, p_g codon id [B], s [B,12], feasible mask [B,64] bool."""
    raw = raw.detach().cpu().numpy() if torch.is_tensor(raw) else np.asarray(raw)
    p = GD.batch_global_first(raw.astype(np.int8)).astype(np.int64)
    s = p[:, 3:]; pg = p[:, 0] * 16 + p[:, 1] * 4 + p[:, 2]
    cand = np.concatenate([np.broadcast_to(CODONS[None], (len(s), 64, 3)), np.broadcast_to(s[:, None], (len(s), 64, 12))], 2)
    mask = is_valid_batch(cand.reshape(-1, 15).astype(np.int8)).reshape(len(s), 64)
    assert mask[np.arange(len(s)), pg].all(), "parent prefix not feasible"
    return p, pg, s, mask


def logits(H, z0, pg, s, mask, device):
    lg = H(z0.to(device), torch.from_numpy(s).to(device)) + DELTA * F.one_hot(torch.from_numpy(pg).to(device), 64).float()
    return lg.masked_fill(~torch.from_numpy(mask).to(device), -1e9)


def final_code(H, z0, raw, device):
    p, pg, s, mask = parent_final(raw)
    with torch.no_grad():
        g = logits(H, z0, pg, s, mask, device).argmax(1).cpu().numpy()
    return np.concatenate([CODONS[g], s], 1), p


def ste_code(H, z0, raw, device):
    p, pg, s, mask = parent_final(raw)
    q = torch.softmax(logits(H, z0, pg, s, mask, device) / TEMP, 1)                                 # [B, 64]
    tab = TABLE.to(device); soft = torch.einsum("bk,kcf->bcf", q, tab)                              # [B, 3, 4]
    g = q.argmax(1); hard = tab[g]
    u = torch.cat([hard + soft - soft.detach(), F.one_hot(torch.from_numpy(s).to(device), 4).float()], 1)
    return u, np.concatenate([CODONS[g.cpu().numpy()], s], 1), p


STATE = {"H": None, "calls": 0, "rows": 0, "local_mismatch": 0, "biog_reapply_changed": 0}


def install(h_path):
    """Patch SigLIP2SemanticOTModel.forward: on deployment forwards (eval, no caption input) replace base_indices by the DGH final code."""
    ck = torch.load(h_path, map_location="cpu", weights_only=False)
    H = Head(); H.load_state_dict(ck["H"]); H.eval(); STATE["H"] = H
    orig = MS.SigLIP2SemanticOTModel.forward

    def fwd(self, *a, **kw):
        out = orig(self, *a, **kw)
        if not STATE.get("on", True) or self.training or kw.get("cached_text_part_raw") is not None or out.get("base_indices") is None:
            return out
        bi = out["base_indices"]; B = bi.shape[0]
        Hd = STATE["H"].to(bi.device)
        fin, p = final_code(Hd, out["quantizer_input"][:, 0].detach(), bi, bi.device)
        STATE["calls"] += 1; STATE["rows"] += B; STATE["local_mismatch"] += int((fin[:, 3:] != p[:, 3:]).any(1).sum())
        STATE["biog_reapply_changed"] += int((GD.batch_global_first(fin.astype(np.int8)) != fin).any(1).sum())
        t = torch.from_numpy(fin).to(device=bi.device, dtype=bi.dtype)
        out = dict(out); out["base_indices"] = t; out["base_indices_per_codebook"] = t.reshape(B, 5, 3).to(out["base_indices_per_codebook"].dtype)
        return out
    MS.SigLIP2SemanticOTModel.forward = fwd
    return ck


def view_out(model, b, v, dev):
    with torch.no_grad():
        o = GD.fwd(model, b[f"cached_visual_tokens_aug{v}"].to(dev), b[f"cached_visual_global_aug{v}"].to(dev))
    return o["base_indices"], o["quantizer_input"][:, 0].detach()


def plain(model, trainset, rows, dev, bs=64):
    R, Z = [], []
    with torch.no_grad():
        for s0 in range(0, len(rows), bs):
            smp = [trainset[int(i)] for i in rows[s0:s0 + bs]]
            o = GD.fwd(model, torch.stack([x["cached_visual_tokens_raw"] for x in smp]).to(dev), torch.stack([x["cached_visual_global"] for x in smp]).to(dev))
            R.append(o["base_indices"].cpu()); Z.append(o["quantizer_input"][:, 0].detach().cpu())
    return torch.cat(R).numpy(), torch.cat(Z)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["train"]); ap.add_argument("--result_dir", required=True)
    ap.add_argument("--out_dir", required=True); ap.add_argument("--ids_json", required=True); ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--smoke", type=int, default=0); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(a.seed); np.random.seed(a.seed)
    args, model, ck, chk, miss = GD.build(a.result_dir, dev)
    for p_ in model.parameters():
        p_.requires_grad_(False)
    trainset, opt, A, B, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.manual_seed(a.seed); H = Head().to(dev)
    steps = a.smoke if a.smoke else a.steps
    rep = {"result_dir": a.result_dir, "device": dev, "config": {k: getattr(a, k) for k in ("steps", "bs", "lr", "tau", "seed", "smoke")} | {"delta": DELTA, "temp": TEMP, "hidden": HID},
           "asserted_args": chk, "ids": ids, "fit_rows_half_A": int(len(rowsA)), "n_H_params": int(sum(p_.numel() for p_ in H.parameters()))}
    probe = rowsA[:256]; raw0, z0p = plain(model, trainset, probe, dev)
    rep["input_scale"] = {"z0_norm_mean": float(z0p.norm(dim=1).mean()), "z0_norm_sd": float(z0p.norm(dim=1).std()), "z0_abs_max": float(z0p.abs().max()),
                          "onehot_s_norm": float(np.sqrt(12))}
    p0, pg0, s0, m0 = parent_final(raw0)
    rep["feasible_set_size"] = {"mean": float(m0.sum(1).mean()), "min": int(m0.sum(1).min()), "max": int(m0.sum(1).max())}
    fin0, _ = final_code(H, z0p, raw0, dev)
    rep["step0_equals_current_biog_batch"] = bool((fin0 == p0).all())
    one = np.stack([final_code(H, z0p[i:i + 1], raw0[i:i + 1], dev)[0][0] for i in range(16)])
    rep["step0_equals_current_biog_singleton"] = bool((one == p0[:16]).all())
    rep["final_valid_fraction"] = float(is_valid_batch(fin0.astype(np.int8)).mean()); rep["final_length"] = int(fin0.shape[1])
    rep["biog_reapply_identity"] = bool((GD.batch_global_first(fin0.astype(np.int8)) == fin0).all())
    optm = torch.optim.Adam(H.parameters(), lr=a.lr, weight_decay=0.0)
    log, seen, t0, first = [], set(), time.time(), True
    for step, b in enumerate(GD.batches(trainset, rowsA, a.bs, a.seed, steps)):
        r1, z1 = view_out(model, b, 0, dev); r2, z2 = view_out(model, b, 1, dev)
        u1, f1, pp1 = ste_code(H, z1, r1, dev); u2, f2, pp2 = ste_code(H, z2, r2, dev)
        loss = GD.ntxent(u1, u2, a.tau)
        optm.zero_grad(set_to_none=True); loss.backward()
        if first:
            rep["step1_grad_norms"] = {n: float(p_.grad.norm()) if p_.grad is not None else None for n, p_ in H.named_parameters()}
            rep["step1_parent_params_with_grad"] = [n for n, p_ in model.named_parameters() if p_.grad is not None]
            z = torch.cat([u1, u2]).detach().cpu(); fj = np.concatenate([f1, f2])
            sim = torch.einsum("brc,src->bsr", z, z).mean(-1).numpy(); ham = (fj[:, None, :] != fj[None, :, :]).sum(-1)
            rep["hard_sim_equals_1_minus_hamming_over_15"] = bool(np.allclose(sim, 1 - ham / 15.0, atol=1e-6))
            rep["step1_local_equals_parent_final"] = bool((f1[:, 3:] == pp1[:, 3:]).all() and (f2[:, 3:] == pp2[:, 3:]).all())
            rep["step1_views_differ_rows"] = float((b["cached_visual_tokens_aug0"] != b["cached_visual_tokens_aug1"]).flatten(1).any(1).float().mean())
            first = False
        optm.step(); seen.update(np.asarray(b["_row"]).tolist())
        with torch.no_grad():
            pos = float((f1 == f2).mean()); g_agree = float((f1[:, :3] == f2[:, :3]).all(1).mean())
            g_moved = float(((f1[:, :3] != pp1[:, :3]).any(1)).mean())
        log.append({"step": step + 1, "loss": float(loss), "pos_sim": pos, "global_view_agreement": g_agree, "global_moved_from_parent": g_moved, "sec": round(time.time() - t0, 2)})
        if (step + 1) % 20 == 0 or step + 1 == steps or step < 3:
            print(f"[dgh] step {step + 1}/{steps} loss {float(loss):.4f} pos {pos:.4f} gview {g_agree:.3f} moved {g_moved:.3f} {time.time() - t0:.1f}s", flush=True)
    rep["train_seconds"] = round(time.time() - t0, 2); rep["sec_per_step"] = round(rep["train_seconds"] / max(1, steps), 3)
    rep["fit_rows_all_in_half_A"] = bool(seen <= set(rowsA.tolist())); rep["fit_rows_distinct"] = len(seen)
    rep["H_changed"] = {n: bool(p_.detach().abs().sum() > 0) for n, p_ in H.named_parameters() if n.startswith("net.2")}
    after = model.state_dict(); rep["parent_state_changed"] = [k for k, v in snap.items() if not torch.equal(v, after[k].detach().cpu())]
    fin1, p1 = final_code(H, z0p, raw0, dev)
    rep["probe_local_equals_parent_final"] = bool((fin1[:, 3:] == p0[:, 3:]).all()); rep["probe_global_moved"] = float((fin1[:, :3] != p0[:, :3]).any(1).mean())
    rep["probe_final_valid_fraction"] = float(is_valid_batch(fin1.astype(np.int8)).mean())
    rep["probe_biog_reapply_identity"] = bool((GD.batch_global_first(fin1.astype(np.int8)) == fin1).all()); rep["log"] = log
    os.makedirs(a.out_dir, exist_ok=True)
    tag = "smoke" if a.smoke else "final"
    if not a.smoke:
        hp = os.path.join(a.out_dir, "dgh_H.pt")
        torch.save({"H": {k: v.detach().cpu() for k, v in H.state_dict().items()}, "parent": a.result_dir, "config": rep["config"]}, hp)
        rep["H_path"] = hp; rep["H_sha256"] = hashlib.sha256(open(hp, "rb").read()).hexdigest()
    json.dump(rep, open(os.path.join(a.out_dir, f"dgh_train_{tag}.json"), "w"), indent=1, default=float)
    print("[dgh] done", json.dumps({k: v for k, v in rep.items() if k not in ("log", "step1_grad_norms")}, default=float), flush=True)


if __name__ == "__main__":
    main()
