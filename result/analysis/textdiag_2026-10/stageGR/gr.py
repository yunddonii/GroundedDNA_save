"""GR (2026-11-03; supervision directive_global_residual_20261103.txt). Matched G vs GR global-codon heads on a frozen working parent.
Per image-only view: parent RAW 15 nt -> global-first BIOG p = (p_g, s); s = the parent's FINAL BIOG local 12 nt (kept exactly).
g = the parent's pre-VQ global token quantizer_input[:, 0] (768, caption-free forward).
R (fit ONCE on opt_train half A, views clean + aug0 + aug1 with equal weight per image, each view paired with ITS OWN final local codons;
frozen and saved before any head is fitted):
  phi(s) = the 4 local codons' 64-way one-hots concatenated (256); mu_g, s_A = sqrt(mean ||g - mu_g||^2 / 768), mu_phi from half A only;
  y = (g - mu_g) / s_A, X = phi - mu_phi;  W = (X'X/n + .001 I)^-1 X'Y/n (float64 solve; an unobserved category is a zero column -> zero row).
Arm inputs: G = y;  GR = r = y - X W (same s_A; r is not re-normalised or whitened). Neither arm receives s, codeword ids or image ids as
features (s enters only phi -> R and the feasible mask).
H (both arms: identical init from the same seed, the same batches): Linear 768->128 -> GELU -> Linear 128->64 (last layer weight / bias 0).
logit_g = .01 * 1[g = p_g] + H_g(input); g outside F(s) = {g : [g, s] passes every bio constraint} masked -> step-0 argmax == p_g exactly.
Final = [codon(argmax), s]. Training (only H; parent frozen): masked softmax (temperature 1) -> global soft marginals; STE hard + soft - sg(soft)
on the global 3 nt; local 12 nt constant; DNACodonHashLoss._loss_ntxent_dna on the full 15 nt, tau .3; 200 steps, batch 64, Adam 1e-4, wd 0,
half A, last step. G and GR train in ONE process on the SAME batches (one parent forward per view) with independent optimizers.
  gr.py train --result_dir PARENT --out_dir OUT --ids_json RCP_OUT.json [--smoke K]
  import gr; gr.install(OUT[, which="final"|"init"]); gr.STATE["arm"] = None | "G" | "GR"   (deployment forward patch)"""
import argparse, hashlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "stageGD"))
import numpy as np, torch                                   # noqa: E402
import torch.nn as nn                                       # noqa: E402
import torch.nn.functional as F                             # noqa: E402
import global_dna as GD                                     # noqa: E402  (worktree modules asserted there)
from dna_utils.bio_constraints import is_valid_batch        # noqa: E402
MS = GD.MS
DELTA, TEMP, HID, RIDGE = 0.01, 1.0, 128, 1e-3
ARMS = ("G", "GR")
CODONS = np.array([[c // 16, (c // 4) % 4, c % 4] for c in range(64)], dtype=np.int64)            # [64, 3]
TABLE = F.one_hot(torch.from_numpy(CODONS), 4).float()                                             # [64, 3, 4]
VIEWS = (("clean", "cached_visual_tokens_raw", "cached_visual_global"), ("aug0", "cached_visual_tokens_aug0", "cached_visual_global_aug0"),
         ("aug1", "cached_visual_tokens_aug1", "cached_visual_global_aug1"))


class Head(nn.Module):
    def __init__(self, d_in=768):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, HID), nn.GELU(), nn.Linear(HID, 64))
        nn.init.zeros_(self.net[2].weight); nn.init.zeros_(self.net[2].bias)

    def forward(self, x):
        return self.net(x)


def parent_final(raw):
    """raw [B,15] (any int array / tensor) -> BIOG [B,15] int64, p_g codon id [B], s [B,12], feasible mask [B,64] bool."""
    raw = raw.detach().cpu().numpy() if torch.is_tensor(raw) else np.asarray(raw)
    p = GD.batch_global_first(raw.astype(np.int8)).astype(np.int64)
    s = p[:, 3:]; pg = p[:, 0] * 16 + p[:, 1] * 4 + p[:, 2]
    cand = np.concatenate([np.broadcast_to(CODONS[None], (len(s), 64, 3)), np.broadcast_to(s[:, None], (len(s), 64, 12))], 2)
    mask = is_valid_batch(cand.reshape(-1, 15).astype(np.int8)).reshape(len(s), 64)
    assert mask[np.arange(len(s)), pg].all(), "parent prefix not feasible"
    return p, pg, s, mask


def phi(s):
    """s [B,12] local BIOG bases -> [B,256] float64: the 4 local codons' 64-way one-hots (codon id = b0*16 + b1*4 + b2, as CODONS)."""
    s = np.asarray(s, dtype=np.int64).reshape(-1, 4, 3); idx = s[..., 0] * 16 + s[..., 1] * 4 + s[..., 2]
    out = np.zeros((len(s), 256)); out[np.arange(len(s))[:, None], np.arange(4)[None] * 64 + idx] = 1.0
    return out


def fit_R(g, s):
    """g [n,768], s [n,12] (half A views) -> frozen R: mu_g, s_A, mu_phi, W (float64)."""
    g = np.asarray(g, dtype=np.float64); X0 = phi(s); n, d = g.shape
    mu_g = g.mean(0); sA = float(np.sqrt(((g - mu_g) ** 2).sum(1).mean() / d))
    if not (np.isfinite(sA) and sA > 0):
        raise SystemExit(f"[gr] s_A = {sA}: zero / non-finite global scale, stop")
    mu_phi = X0.mean(0); Y = (g - mu_g) / sA; X = X0 - mu_phi
    W = np.linalg.solve(X.T @ X / n + RIDGE * np.eye(X.shape[1]), X.T @ Y / n)
    assert np.isfinite(W).all()
    return {"mu_g": mu_g, "s_A": np.float64(sA), "mu_phi": mu_phi, "W": W, "n": np.int64(n), "ridge": np.float64(RIDGE)}


def head_input(arm, R, g, s):
    """g [B,768] tensor (any device), s [B,12] numpy -> the arm's H input [B,768] float32 on g.device (float64 arithmetic)."""
    dev = g.device
    y = (g.detach().double() - torch.from_numpy(R["mu_g"]).to(dev)) / float(R["s_A"])
    if arm == "GR":
        y = y - torch.from_numpy(phi(s) - R["mu_phi"]).to(dev) @ torch.from_numpy(R["W"]).to(dev)
    else:
        assert arm == "G", arm
    return y.float()


def logits(H, x, pg, mask):
    dev = x.device
    lg = H(x) + DELTA * F.one_hot(torch.from_numpy(pg).to(dev), 64).float()
    return lg.masked_fill(~torch.from_numpy(mask).to(dev), -1e9)


def final_code(arm, H, R, g, raw):
    p, pg, s, mask = parent_final(raw)
    with torch.no_grad():
        k = logits(H, head_input(arm, R, g, s), pg, mask).argmax(1).cpu().numpy()
    return np.concatenate([CODONS[k], s], 1), p


def ste_code(arm, H, R, g, raw):
    p, pg, s, mask = parent_final(raw)
    q = torch.softmax(logits(H, head_input(arm, R, g, s), pg, mask) / TEMP, 1)                       # [B, 64]
    tab = TABLE.to(g.device); soft = torch.einsum("bk,kcf->bcf", q, tab)                              # [B, 3, 4]
    k = q.argmax(1); hard = tab[k]
    u = torch.cat([hard + soft - soft.detach(), F.one_hot(torch.from_numpy(s).to(g.device), 4).float()], 1)
    return u, np.concatenate([CODONS[k.cpu().numpy()], s], 1), p


def load_R(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


STATE = {"arm": None, "H": {}, "R": None, "calls": {"G": 0, "GR": 0}, "rows": {"G": 0, "GR": 0}, "local_mismatch": 0, "biog_reapply_changed": 0}


def install(h_dir, which="final"):
    """Patch SigLIP2SemanticOTModel.forward: on deployment forwards (eval, no caption input) with STATE["arm"] set, replace base_indices by
    that arm's final code. which = "final" (trained heads) or "init" (the zero-last-layer initial heads: an identity control)."""
    STATE["R"] = load_R(os.path.join(h_dir, "R.npz"))
    for arm in ARMS:
        ck = torch.load(os.path.join(h_dir, f"H_{arm}{'' if which == 'final' else '_init'}.pt"), map_location="cpu", weights_only=False)
        H = Head(); H.load_state_dict(ck["H"]); H.eval(); STATE["H"][arm] = H
    orig = MS.SigLIP2SemanticOTModel.forward

    def fwd(self, *a, **kw):
        out = orig(self, *a, **kw)
        arm = STATE["arm"]
        if arm is None or self.training or kw.get("cached_text_part_raw") is not None or out.get("base_indices") is None:
            return out
        bi = out["base_indices"]; B = bi.shape[0]
        Hd = STATE["H"][arm].to(bi.device)
        fin, p = final_code(arm, Hd, STATE["R"], out["quantizer_input"][:, 0], bi)
        STATE["calls"][arm] += 1; STATE["rows"][arm] += B; STATE["local_mismatch"] += int((fin[:, 3:] != p[:, 3:]).any(1).sum())
        STATE["biog_reapply_changed"] += int((GD.batch_global_first(fin.astype(np.int8)) != fin).any(1).sum())
        t = torch.from_numpy(fin).to(device=bi.device, dtype=bi.dtype)
        out = dict(out); out["base_indices"] = t; out["base_indices_per_codebook"] = t.reshape(B, 5, 3).to(out["base_indices_per_codebook"].dtype)
        return out
    MS.SigLIP2SemanticOTModel.forward = fwd


def collect(model, trainset, rows, dev, bs=64):
    """Caption-free parent forward on the clean / aug0 / aug1 views of `rows` (in order) -> {view: (g [n,768] cpu float32, RAW [n,15])}."""
    ld = torch.utils.data.DataLoader(GD.Rows(trainset, rows), batch_size=bs, shuffle=False, num_workers=6)
    out, seen = {v: ([], []) for v, _, _ in VIEWS}, []
    with torch.no_grad():
        for b in ld:
            seen += np.asarray(b["_row"]).tolist()
            for v, kt, kg in VIEWS:
                o = GD.fwd(model, b[kt].to(dev), b[kg].to(dev))
                out[v][0].append(o["quantizer_input"][:, 0].detach().float().cpu()); out[v][1].append(o["base_indices"].cpu())
    assert seen == [int(r) for r in rows], "row order"
    return {v: (torch.cat(a), torch.cat(b).numpy()) for v, (a, b) in out.items()}


def r_diag(R, views):
    """Technical R diagnostics on a set of collected views (reported, never used for any choice)."""
    d, ys, rs, xs = {}, {}, {}, {}
    for v, (g, raw) in views.items():
        s = parent_final(raw)[2]
        y = (g.double().numpy() - R["mu_g"]) / float(R["s_A"]); xw = (phi(s) - R["mu_phi"]) @ R["W"]
        ys[v], rs[v], xs[v] = y, y - xw, xw
    Y, Rr = np.concatenate(list(ys.values())), np.concatenate(list(rs.values()))
    d["R2_vs_halfA_centre"] = float(1 - (Rr ** 2).sum() / (Y ** 2).sum())
    d["R2_own_centre"] = float(1 - ((Rr - Rr.mean(0)) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())
    d["R2_per_view"] = {v: float(1 - (rs[v] ** 2).sum() / (ys[v] ** 2).sum()) for v in ys}
    d["norm_y_mean"] = float(np.linalg.norm(Y, axis=1).mean()); d["norm_r_mean"] = float(np.linalg.norm(Rr, axis=1).mean())
    d["norm_XW_mean"] = float(np.linalg.norm(np.concatenate(list(xs.values())), axis=1).mean())
    cos = lambda a, b: float((np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)).mean())
    d["aug0_aug1_cos"] = {"y": cos(ys["aug0"], ys["aug1"]), "r": cos(rs["aug0"], rs["aug1"]), "XW": cos(xs["aug0"], xs["aug1"])}
    s0, s1 = parent_final(views["aug0"][1])[2], parent_final(views["aug1"][1])[2]
    d["aug0_aug1_local12_equal_rows"] = float((s0 == s1).all(1).mean())
    return d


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
    os.makedirs(a.out_dir, exist_ok=True)
    steps = a.smoke if a.smoke else a.steps; t_all = time.time()
    rep = {"result_dir": a.result_dir, "device": dev, "config": {k: getattr(a, k) for k in ("steps", "bs", "lr", "tau", "seed", "smoke")}
           | {"delta": DELTA, "temp": TEMP, "hidden": HID, "ridge": RIDGE, "arms": ARMS}, "asserted_args": chk, "ids": ids,
           "fit_rows_half_A": int(len(rowsA)), "half_B": int(len(rowsB))}
    # 1. R on half A only (clean + aug0 + aug1, equal weight per image), frozen and saved before any head exists
    VA = collect(model, trainset, rowsA, dev)
    gA = np.concatenate([VA[v][0].double().numpy() for v, _, _ in VIEWS]); sA = np.concatenate([parent_final(VA[v][1])[2] for v, _, _ in VIEWS])
    R = fit_R(gA, sA); rp = os.path.join(a.out_dir, "R.npz"); np.savez(rp, **R)
    R = load_R(rp)
    rep["R"] = {"path": rp, "sha256": hashlib.sha256(open(rp, "rb").read()).hexdigest(), "n_fit_rows": int(R["n"]), "views": [v for v, _, _ in VIEWS],
                "s_A": float(R["s_A"]), "fit_rows_are_half_A": True, "unobserved_categories": int((R["mu_phi"] == 0).sum()),
                "zero_W_rows": int((np.abs(R["W"]).sum(1) == 0).sum()), "halfA": r_diag(R, VA)}
    print(f"[gr] R fit n={int(R['n'])} s_A={float(R['s_A']):.4f} R2(A)={rep['R']['halfA']['R2_vs_halfA_centre']:.4f} "
          f"|r|/|y| {rep['R']['halfA']['norm_r_mean'] / rep['R']['halfA']['norm_y_mean']:.4f} {time.time() - t_all:.1f}s", flush=True)
    # 2. heads: identical init (same seed), independent optimizers
    heads, opts = {}, {}
    for arm in ARMS:
        torch.manual_seed(a.seed); heads[arm] = Head().to(dev)
        opts[arm] = torch.optim.Adam(heads[arm].parameters(), lr=a.lr, weight_decay=0.0)
        torch.save({"H": {k: v.detach().cpu().clone() for k, v in heads[arm].state_dict().items()}, "parent": a.result_dir}, os.path.join(a.out_dir, f"H_{arm}_init.pt"))
    init = {arm: {k: v.detach().cpu().clone() for k, v in heads[arm].state_dict().items()} for arm in ARMS}
    rep["heads_identical_init"] = all(torch.equal(init["G"][k], init["GR"][k]) for k in init["G"])
    rep["n_H_params"] = int(sum(p_.numel() for p_ in heads["G"].parameters()))
    # 3. step-0 checks on fixed probe rows (half A, clean view)
    probe = rowsA[:256]; gp, rawp = VA["clean"][0][:256].to(dev), VA["clean"][1][:256]
    p0, pg0, s0, m0 = parent_final(rawp)
    rep["feasible_set_size"] = {"mean": float(m0.sum(1).mean()), "min": int(m0.sum(1).min()), "max": int(m0.sum(1).max())}
    rep["step0"] = {}
    for arm in ARMS:
        fin0, _ = final_code(arm, heads[arm], R, gp, rawp)
        one = np.stack([final_code(arm, heads[arm], R, gp[i:i + 1], rawp[i:i + 1])[0][0] for i in range(16)])
        rep["step0"][arm] = {"equals_current_biog_batch": bool((fin0 == p0).all()), "equals_current_biog_singleton": bool((one == p0[:16]).all()),
                             "valid_fraction": float(is_valid_batch(fin0.astype(np.int8)).mean()), "length": int(fin0.shape[1]),
                             "biog_reapply_identity": bool((GD.batch_global_first(fin0.astype(np.int8)) == fin0).all())}
    # 4. training: one parent forward per view, both arms on the same batch
    log = {arm: [] for arm in ARMS}; seen, t0, first = set(), time.time(), True
    for step, b in enumerate(GD.batches(trainset, rowsA, a.bs, a.seed, steps)):
        with torch.no_grad():
            o1 = GD.fwd(model, b["cached_visual_tokens_aug0"].to(dev), b["cached_visual_global_aug0"].to(dev))
            o2 = GD.fwd(model, b["cached_visual_tokens_aug1"].to(dev), b["cached_visual_global_aug1"].to(dev))
        g1, r1, g2, r2 = o1["quantizer_input"][:, 0].detach(), o1["base_indices"], o2["quantizer_input"][:, 0].detach(), o2["base_indices"]
        msg = []
        for arm in ARMS:
            u1, f1, pp1 = ste_code(arm, heads[arm], R, g1, r1); u2, f2, pp2 = ste_code(arm, heads[arm], R, g2, r2)
            loss = GD.ntxent(u1, u2, a.tau)
            opts[arm].zero_grad(set_to_none=True); loss.backward()
            if first:
                gn = {n: (float(p_.grad.norm()) if p_.grad is not None else None) for n, p_ in heads[arm].named_parameters()}
                rep.setdefault("step1", {})[arm] = {
                    "grad_norms": gn, "grads_finite": all(x is None or np.isfinite(x) for x in gn.values()),
                    "last_layer_grad_nonzero": bool(gn["net.2.weight"] and gn["net.2.weight"] > 0),
                    "parent_params_with_grad": [n for n, p_ in model.named_parameters() if p_.grad is not None],
                    "local_equals_parent_final": bool((f1[:, 3:] == pp1[:, 3:]).all() and (f2[:, 3:] == pp2[:, 3:]).all())}
                if arm == ARMS[-1]:
                    z = torch.cat([u1, u2]).detach().cpu(); fj = np.concatenate([f1, f2])
                    sim = torch.einsum("brc,src->bsr", z, z).mean(-1).numpy(); ham = (fj[:, None, :] != fj[None, :, :]).sum(-1)
                    rep["step1"]["hard_sim_equals_1_minus_hamming_over_15"] = bool(np.allclose(sim, 1 - ham / 15.0, atol=1e-6))
                    rep["step1"]["views_differ_rows"] = float((b["cached_visual_tokens_aug0"] != b["cached_visual_tokens_aug1"]).flatten(1).any(1).float().mean())
                    first = False
            opts[arm].step()
            with torch.no_grad():
                pos = float((f1 == f2).mean()); g_agree = float((f1[:, :3] == f2[:, :3]).all(1).mean()); g_moved = float(((f1[:, :3] != pp1[:, :3]).any(1)).mean())
            log[arm].append({"step": step + 1, "loss": float(loss), "pos_sim": pos, "global_view_agreement": g_agree, "global_moved_from_parent": g_moved})
            msg.append(f"{arm} loss {float(loss):.4f} gview {g_agree:.3f} moved {g_moved:.3f}")
        seen.update(np.asarray(b["_row"]).tolist())
        if (step + 1) % 20 == 0 or step + 1 == steps or step < 3:
            print(f"[gr] step {step + 1}/{steps} " + " | ".join(msg) + f" {time.time() - t0:.1f}s", flush=True)
    rep["train_seconds"] = round(time.time() - t0, 2); rep["sec_per_step"] = round(rep["train_seconds"] / max(1, steps), 3)
    rep["fit_rows_all_in_half_A"] = bool(seen <= set(rowsA.tolist())); rep["fit_rows_distinct"] = len(seen); rep["same_batches_both_arms"] = True
    rep["H_changed_from_init"] = {arm: {n: bool(not torch.equal(v.detach().cpu(), init[arm][n])) for n, v in heads[arm].state_dict().items()} for arm in ARMS}
    rep["H_finite"] = {arm: bool(all(torch.isfinite(v).all() for v in heads[arm].state_dict().values())) for arm in ARMS}
    after = model.state_dict(); rep["parent_state_changed"] = [k for k, v in snap.items() if not torch.equal(v, after[k].detach().cpu())]
    # 5. post-training checks (probe) and out-of-fit view diagnostics on half B (reported only; nothing is chosen from them)
    rep["probe"] = {}
    for arm in ARMS:
        fin1, _ = final_code(arm, heads[arm], R, gp, rawp)
        one = np.stack([final_code(arm, heads[arm], R, gp[i:i + 1], rawp[i:i + 1])[0][0] for i in range(16)])
        rep["probe"][arm] = {"local_equals_parent_final": bool((fin1[:, 3:] == p0[:, 3:]).all()), "global_moved": float((fin1[:, :3] != p0[:, :3]).any(1).mean()),
                             "valid_fraction": float(is_valid_batch(fin1.astype(np.int8)).mean()), "length": int(fin1.shape[1]),
                             "biog_reapply_identity": bool((GD.batch_global_first(fin1.astype(np.int8)) == fin1).all()),
                             "singleton_equals_batch": bool((one == fin1[:16]).all())}
    VB = collect(model, trainset, rowsB, dev)
    rep["R"]["halfB_out_of_fit"] = r_diag(R, VB)
    va = {}
    for lab, V in (("half_A", VA), ("half_B", VB)):
        c0, c1 = parent_final(V["aug0"][1])[0], parent_final(V["aug1"][1])[0]
        va[lab] = {"CURRENT": {"prefix": float((c0[:, :3] == c1[:, :3]).all(1).mean()), "full15": float((c0 == c1).all(1).mean())}}
        for arm in ARMS:
            f0 = np.concatenate([final_code(arm, heads[arm], R, V["aug0"][0][i:i + 512].to(dev), V["aug0"][1][i:i + 512])[0] for i in range(0, len(c0), 512)])
            f1 = np.concatenate([final_code(arm, heads[arm], R, V["aug1"][0][i:i + 512].to(dev), V["aug1"][1][i:i + 512])[0] for i in range(0, len(c0), 512)])
            va[lab][arm] = {"prefix": float((f0[:, :3] == f1[:, :3]).all(1).mean()), "full15": float((f0 == f1).all(1).mean())}
    rep["aug0_aug1_agreement"] = va; rep["log"] = log
    tag = "smoke" if a.smoke else "final"
    for arm in ARMS:
        hp = os.path.join(a.out_dir, f"H_{arm}.pt")
        torch.save({"H": {k: v.detach().cpu() for k, v in heads[arm].state_dict().items()}, "parent": a.result_dir, "config": rep["config"], "R_sha256": rep["R"]["sha256"]}, hp)
        rep.setdefault("H_files", {})[arm] = {"path": hp, "sha256": hashlib.sha256(open(hp, "rb").read()).hexdigest()}
    rep["total_seconds"] = round(time.time() - t_all, 2)
    json.dump(rep, open(os.path.join(a.out_dir, f"gr_train_{tag}.json"), "w"), indent=1, default=float)
    print("[gr] done", json.dumps({k: rep[k] for k in ("step0", "probe", "parent_state_changed", "heads_identical_init", "H_finite", "aug0_aug1_agreement")}, default=float), flush=True)
    print("[gr] R", json.dumps({k: v for k, v in rep["R"].items() if k not in ("path",)}, default=float), flush=True)


if __name__ == "__main__":
    main()
