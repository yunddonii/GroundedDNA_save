"""Addendum GATE G7 / G4b (2026-10-31): offline codeword -> codon tables and a scorer wrapper that uses them.
  build:  codon_map.py build --result_dir <epoch dir> --out MAP.npz        (CURRENT, REPAIR, GEOM tables, [5, K] codon ids 0..63)
  score:  codon_map.py score --map MAP.npz --variant CURRENT|REPAIR|GEOM --slots all|global -- <scorer.py> <args>
The score mode wraps SigLIP2SemanticOTModel.forward: on deployment forwards (not training, no caption) the bases of the chosen slots are
replaced by table[slot][codebook_index], then the adopted global-first projection is applied (as postbio_score.py --mode BIOG)."""
import os, runpy, sys

WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, HERE)
import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402
import model_siglip2 as MS                                    # noqa: E402
from slot_aware_projection import batch_global_first          # noqa: E402
assert MS.__file__.startswith(WT + "/"), MS.__file__
HAM = np.array([[sum(((a >> s) & 3) != ((b >> s) & 3) for s in (0, 2, 4)) for b in range(64)] for a in range(64)])   # base-Hamming of codon ids


def load_model(d):
    from slot_role_probe import parse_args_txt
    from dna_utils.runtime_state import apply_inference_epoch
    args = parse_args_txt(os.path.join(d, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
    m = MS.SigLIP2SemanticOTModel(args).eval(); ck = os.path.join(d, "model_state_dict.pth")
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(m, ck, args)
    return m


def build(d, out):
    from scipy.optimize import linear_sum_assignment
    m = load_model(d)
    with torch.no_grad():
        cb = m.quantizer.get_effective_codebooks().float(); act = m.quantizer.get_effective_active_mask().bool()
        M, K, _ = cb.shape
        cur = np.zeros((M, K), dtype=np.int64)
        for s in range(M):
            b = m.codon_heads[s].decode_codeword(cb[s]).argmax(-1).numpy()          # [K, 3]
            cur[s] = b[:, 0] * 16 + b[:, 1] * 4 + b[:, 2]
        use = None
        for name in ("ema_cluster_size", "cluster_size", "_ema_cluster_size"):
            t = getattr(m.quantizer, name, None)
            if isinstance(t, torch.Tensor) and t.shape[:2] == (M, K):
                use = t.float().numpy(); break
    use = np.ones((M, K)) if use is None else np.maximum(use, 0) + 1e-6
    rep = np.zeros_like(cur); geo = np.zeros_like(cur); stats = {}
    for s in range(M):
        cost = HAM[cur[s]] + 1e-3 * np.arange(64)[None, :] / 64                       # stay near the current codon
        r, c = linear_sum_assignment(cost); rep[s, r] = c
        e = torch.nn.functional.normalize(cb[s], dim=-1).numpy(); C = e @ e.T; C = C - C[np.triu_indices(K, 1)].mean()
        w = use[s] / use[s].sum(); W = np.outer(w, w) * C; np.fill_diagonal(W, 0)
        J = lambda p: float((W * (3 - HAM[p][:, p])).sum())
        p = rep[s].copy(); best = J(p); rng = np.random.default_rng(s)
        for it in range(20000):
            i, j = rng.integers(0, K, 2)
            if i == j:
                continue
            p[i], p[j] = p[j], p[i]; v = J(p)
            if v > best:
                best = v
            else:
                p[i], p[j] = p[j], p[i]
        geo[s] = p
        stats[s] = {"current_distinct": int(len(set(cur[s][act[s].numpy()]))), "J_current": J(cur[s]), "J_repair": J(rep[s]), "J_geom": best,
                    "moved_by_repair": int((rep[s] != cur[s]).sum()), "moved_by_geom": int((geo[s] != cur[s]).sum())}
    np.savez(out, CURRENT=cur, REPAIR=rep, GEOM=geo, active=act.numpy())
    print("[codon_map] built", out, stats, flush=True)


def score(map_path, variant, slots, rest):
    T = np.load(map_path); tab = torch.from_numpy(T[variant]).long(); sel = list(range(5)) if slots == "all" else [0]
    cnt = {"fw": 0}
    orig = MS.SigLIP2SemanticOTModel.forward

    def fwd(self, *a, **kw):
        out = orig(self, *a, **kw)
        if self.training or kw.get("cached_text_part_raw") is not None or out.get("base_indices_per_codebook") is None:
            return out
        bpc = out["base_indices_per_codebook"]; B = bpc.shape[0]; cbi = out["codebook_indices"].long().cpu()
        new = bpc.detach().cpu().long().clone()
        for s in sel:
            c = tab[s][cbi[:, s]]
            new[:, s] = torch.stack([c // 16, (c // 4) % 4, c % 4], -1)
        proj = torch.from_numpy(batch_global_first(new.reshape(B, -1).numpy().astype(np.int8)).astype(np.int64))
        out = dict(out); out["base_indices"] = proj.to(out["base_indices"].device, out["base_indices"].dtype)
        out["base_indices_per_codebook"] = proj.reshape(B, 5, 3).to(bpc.device, bpc.dtype); cnt["fw"] += 1
        return out
    MS.SigLIP2SemanticOTModel.forward = fwd
    sys.argv = [rest[0]] + rest[1:]
    try:
        g = runpy.run_path(rest[0], run_name="__main__")
    except SystemExit as e:
        if e.code not in (None, 0):
            raise
    print(f"[codon_map] variant {variant} slots {slots}: deployment forwards patched {cnt['fw']}", flush=True)
    if cnt["fw"] == 0:
        sys.exit(3)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "build":
        build(a[a.index("--result_dir") + 1], a[a.index("--out") + 1])
    else:
        k = a.index("--"); opts = a[1:k]
        score(opts[opts.index("--map") + 1], opts[opts.index("--variant") + 1], opts[opts.index("--slots") + 1], a[k + 1:])
