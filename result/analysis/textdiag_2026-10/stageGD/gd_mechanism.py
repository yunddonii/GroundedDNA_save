"""GD-MECHANISM (2026-11-02; decision_gd_s42_and_mechanism_20261102.txt). No training. Seed 42, one dataset per call.
A. Fixed paired-view bank: the first 512 rows (original row order) of opt_train half A and of half B, fixed batches of 64, cached aug0 / aug1.
   For CURRENT (parent) and GD200 (candidate): the same final-BIOG full-DNA NT-Xent (tau .3, hard one-hot, no gradient), global codon view
   agreement, global codeword / codon usage entropy (both views). A and B reported separately; B was not used by the GD fit.
B. First A batch, CURRENT model: local RAW 12 nt and the global codebook / head fixed; every active global codeword's head codon replaces the
   global 3 nt; BIOG on each full 15-nt candidate. Records: current index reproduces the current BIOG; distinct final-DNA candidates per row
   (codewords merged by the head to one codon count once); local BIOG changed / validity per candidate; projection time; conditional row cost
   L_i(k) with every other code (other images, the positive view) fixed at its current BIOG; min-vs-current gap and improvable-row fraction.
   Not a joint optimum, not an oracle retrieval number; no candidate is deployed or retrieval-scored.
  gd_mechanism.py --parent PARENT_EPOCH_DIR --cand CAND_EPOCH_DIR --ids_json RCP_OUT.json --out OUT.json"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch                                   # noqa: E402
import torch.nn.functional as F                             # noqa: E402
import global_dna as GD                                     # noqa: E402  (worktree modules asserted there)
from dna_utils.bio_constraints import is_valid_batch        # noqa: E402
from rcp import codon_table                                 # noqa: E402
BS, TAU, NB = 64, 0.3, 512


def entropy(counts):
    p = counts / max(1.0, counts.sum()); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def views(model, trainset, rows, dev):
    """Hard BIOG codes [N,15] per view and the RAW codes, deployment forward, fixed batches of 64 in row order."""
    out = {}
    with torch.no_grad():
        for v in (0, 1):
            R = []
            for s0 in range(0, len(rows), BS):
                smp = [trainset[int(i)] for i in rows[s0:s0 + BS]]
                o = GD.fwd(model, torch.stack([s[f"cached_visual_tokens_aug{v}"] for s in smp]).to(dev), torch.stack([s[f"cached_visual_global_aug{v}"] for s in smp]).to(dev))
                R.append((o["base_indices"].cpu().numpy(), o["codebook_indices"].cpu().numpy()))
            raw = np.concatenate([r[0] for r in R]); cbi = np.concatenate([r[1] for r in R])
            out[v] = {"raw": raw, "biog": GD.batch_global_first(raw.astype(np.int8)).astype(np.int64), "cbi": cbi}
    return out


def ntxent_hard(b1, b2):
    """Per-batch NT-Xent (tau .3) on hard BIOG codes [B,15] int; returns (loss, pos_sim mean, global view agreement)."""
    u1 = F.one_hot(torch.from_numpy(b1), 4).float(); u2 = F.one_hot(torch.from_numpy(b2), 4).float()
    loss = float(GD.ntxent(u1, u2, TAU)); pos = float((b1 == b2).mean()); g = float((b1[:, :3] == b2[:, :3]).all(1).mean())
    return loss, pos, g


def bank_stats(V):
    n = len(V[0]["biog"]); per = []
    for s0 in range(0, n, BS):
        per.append(ntxent_hard(V[0]["biog"][s0:s0 + BS], V[1]["biog"][s0:s0 + BS]))
    per = np.array(per)
    g_cw = np.bincount(np.concatenate([V[0]["cbi"][:, 0], V[1]["cbi"][:, 0]]), minlength=64).astype(float)
    g_cd = np.concatenate([V[0]["biog"][:, :3], V[1]["biog"][:, :3]]); g_cd = np.bincount(g_cd[:, 0] * 16 + g_cd[:, 1] * 4 + g_cd[:, 2], minlength=64).astype(float)
    return {"rows": n, "batches": len(per), "ntxent_mean": float(per[:, 0].mean()), "ntxent_per_batch": per[:, 0].tolist(), "pos_sim_mean": float(per[:, 1].mean()),
            "global_view_agreement": float(per[:, 2].mean()), "local_view_agreement_rows": float((V[0]["biog"][:, 3:] == V[1]["biog"][:, 3:]).all(1).mean()),
            "global_codeword_entropy_bits": entropy(g_cw), "global_codeword_used": int((g_cw > 0).sum()), "global_codon_entropy_bits": entropy(g_cd),
            "global_codon_used": int((g_cd > 0).sum())}


def enumerate_global(model, V, ctab):
    """Part B on the first A batch (64 rows x 2 views; the anchor row = view-0 row i, positive = view-1 row i)."""
    b1, b2 = V[0]["biog"][:BS], V[1]["biog"][:BS]; raw1 = V[0]["raw"][:BS]; cbi1 = V[0]["cbi"][:BS, 0]
    K = ctab.shape[0]; cod = np.stack([ctab // 16, (ctab // 4) % 4, ctab % 4], 1)        # [K,3] head codon per global codeword
    t0 = time.time()
    cand_raw = np.repeat(raw1[:, None, :], K, 1).copy(); cand_raw[:, :, :3] = cod[None]      # [B,K,15]
    cand = GD.batch_global_first(cand_raw.reshape(-1, 15).astype(np.int8)).astype(np.int64).reshape(BS, K, 15)
    t_proj = time.time() - t0
    repro = bool((cand[np.arange(BS), cbi1] == b1).all())
    valid = is_valid_batch(cand.reshape(-1, 15).astype(np.int8)).reshape(BS, K)
    local_changed = (cand[:, :, 3:] != raw1[:, None, 3:]).any(-1)                            # vs the RAW local (projection moved a local base)
    local_vs_current = (cand[:, :, 3:] != b1[:, None, 3:]).any(-1)                           # vs the CURRENT BIOG local
    distinct = [len({r.tobytes() for r in cand[i]}) for i in range(BS)]
    distinct_codon = len(np.unique(ctab))
    # conditional row cost: z = [b1; b2] fixed, row i (view 0) replaced by candidate k
    z = np.concatenate([b1, b2]); N = 2 * BS
    def row_cost(i, code):
        sim = (code[None, :] == z).mean(1) / TAU; sim[i] = -1e9
        return float(-sim[i + BS] + np.log(np.exp(sim).sum()))
    Lcur = np.array([row_cost(i, b1[i]) for i in range(BS)])
    Lk = np.array([[row_cost(i, cand[i, k]) for k in range(K)] for i in range(BS)])
    gap = Lk.min(1) - Lcur; best = Lk.argmin(1)
    return {"K": int(K), "head_distinct_codons": int(distinct_codon), "current_index_reproduces_current_biog": repro, "projection_seconds_64x64": round(t_proj, 3),
            "distinct_final_dna_per_row": {"mean": float(np.mean(distinct)), "min": int(min(distinct)), "max": int(max(distinct))},
            "valid_fraction": float(valid.mean()), "candidates_local_moved_by_projection": float(local_changed.mean()),
            "candidates_local_differs_from_current_biog": float(local_vs_current.mean()),
            "cond_row_cost": {"current_mean": float(Lcur.mean()), "min_mean": float(Lk.min(1).mean()), "gap_mean": float(gap.mean()),
                              "gap_quantiles_10_50_90": [float(np.quantile(gap, q)) for q in (.1, .5, .9)],
                              "rows_improvable_gt_1e-3": float((gap < -1e-3).mean()), "rows_improvable_gt_0.1": float((gap < -0.1).mean()),
                              "best_equals_current_index": float((best == cbi1).mean()),
                              "best_local_biog_differs_from_current": float(local_vs_current[np.arange(BS), best].mean()),
                              "best_global_codon_equals_positive_view": float((cand[np.arange(BS), best, :3] == b2[:, :3]).all(1).mean()),
                              "current_global_codon_equals_positive_view": float((b1[:, :3] == b2[:, :3]).all(1).mean())}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parent", required=True); ap.add_argument("--cand", required=True)
    ap.add_argument("--ids_json", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    args, mp, _, _, _ = GD.build(a.parent, dev); _, mc, _, _, _ = GD.build(a.cand, dev)
    trainset, opt, A, B, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    bankA, bankB = rowsA[:NB], rowsB[:NB]
    assert not set(bankA.tolist()) & set(bankB.tolist())
    out = {"parent": a.parent, "cand": a.cand, "ids": ids, "bank": {"A_rows": int(len(bankA)), "B_rows": int(len(bankB)), "batch": BS, "tau": TAU}, "A": {}, "B": {}}
    VA = {}
    for lab, m in (("CURRENT", mp), ("GD200", mc)):
        for half, rows in (("A", bankA), ("B", bankB)):
            V = views(m, trainset, rows, dev); out[half][lab] = bank_stats(V)
            if half == "A":
                VA[lab] = V
    out["A"]["global_codeword_changed_rows_CURRENT_vs_GD200"] = float((VA["CURRENT"][0]["cbi"][:, 0] != VA["GD200"][0]["cbi"][:, 0]).mean())
    C0 = mp.quantizer.get_effective_codebooks().detach().float().cpu()
    assert bool(mp.quantizer.get_effective_active_mask()[0].all())
    ctab = codon_table(mp.cpu(), C0[0], 0).numpy()
    out["B_enum_first_A_batch_CURRENT"] = enumerate_global(mp, VA["CURRENT"], ctab)
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("[gdm]", json.dumps({h: {l: {k: out[h][l][k] for k in ("ntxent_mean", "global_view_agreement", "global_codeword_entropy_bits", "global_codon_entropy_bits")} for l in ("CURRENT", "GD200")} for h in ("A", "B")}),
          json.dumps(out["B_enum_first_A_batch_CURRENT"]), out["seconds"], flush=True)


if __name__ == "__main__":
    main()
