"""U2 rigid codebook — code-isolated synthetic checks (2026-11-13, supervision audit_rigid_u2_tiera_20261113 b95be1f6, section 2).
Synthetic tensors only: no caption, cache, checkpoint, model forward or training. The loss terms below are REPLICAS of the formulas in
loss_siglip2.py (codebook / commitment MSE 2067-2068, cosine KL on normalize(codebooks) 1300-1343, STE q_st = z + (q - z).detach() in
model_siglip2.py 1195); the real-code contract tests belong to the implementation and are not claimed here.

Design under test (U2_DESIGN r2): local bank m: C = s * E @ Q, E [K, P] unit rows (frozen buffer), Q [P, D] with Q Q^T = I (orthogonal
parametrisation), s fixed (= 1, not a parameter), b = 0."""
import itertools, math, sys
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils.parametrizations import orthogonal

torch.manual_seed(0); torch.set_default_dtype(torch.float64)
K, P, D, B = 64, 512, 768, 32
FAIL = []
pd = lambda X: (X[:, None, :] - X[None, :, :]).norm(dim=-1)   # exact pairwise L2 (torch.cdist uses the |a|^2+|b|^2-2ab form for many rows; its cancellation error ~3e-8 failed run 1)
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}"); (None if ok else FAIL.append(name))


class Rigid(nn.Module):
    def __init__(self, E, s=1.0):
        super().__init__()
        self.register_buffer("E", F.normalize(E, dim=-1))
        self.lin = orthogonal(nn.Linear(P, D, bias=False))          # weight [D, P] with orthonormal columns -> Q = weight^T, Q Q^T = I_P
        self.s = float(s)
    def Q(self):
        return self.lin.weight.T                                     # [P, D]
    def forward(self):
        return self.s * self.E @ self.Q()                            # [K, D]


E0 = torch.randn(K, P); E0 = E0 - E0.mean(0); R = Rigid(E0)
check("E has no gradient", not R.E.requires_grad)
check("Q Q^T = I at init", torch.allclose(R.Q() @ R.Q().T, torch.eye(P), atol=1e-10))

# --- invariants over optimiser steps (VQ codebook term on random tokens) ---
opt = torch.optim.Adam(R.parameters(), lr=1e-2)
C0 = R().detach(); D0 = pd(C0); G0 = F.normalize(C0, dim=-1) @ F.normalize(C0, dim=-1).T
for _ in range(50):
    z = torch.randn(B, D) * 2.0 + 0.5
    C = R(); idx = torch.cdist(z, C).argmin(1); q = C[idx]
    loss = F.mse_loss(q, z.detach()); opt.zero_grad(); loss.backward(); opt.step()
C1 = R().detach()
check("Q Q^T = I after 50 Adam steps", torch.allclose(R.Q() @ R.Q().T, torch.eye(P), atol=1e-8))
check("pairwise L2 distances invariant", torch.allclose(pd(C1), D0, atol=1e-8), f"max |diff| {float((pd(C1) - D0).abs().max()):.2e}")
G1 = F.normalize(C1, dim=-1) @ F.normalize(C1, dim=-1).T
check("codeword cosines = caption-centroid cosines", torch.allclose(G1, F.normalize(R.E) @ F.normalize(R.E).T, atol=1e-8))
check("codebook moved (rotation learned)", float((C1 - C0).abs().max()) > 1e-3)
z = torch.randn(256, D) * 3.0 + 1.0; C = R().detach()
check("equal norms: L2-nearest == cosine-max", bool((torch.cdist(z, C).argmin(1) == (F.normalize(z, dim=-1) @ F.normalize(C, dim=-1).T).argmax(1)).all()))

# --- why b = 0: a free offset changes the origin-cosine geometry used by text_code_kl ---
b = torch.randn(D) * 5.0; Cb = C + b
Gb = F.normalize(Cb, dim=-1) @ F.normalize(Cb, dim=-1).T
check("free b keeps L2 shape", torch.allclose(pd(Cb), pd(C), atol=1e-8), f"max |diff| {float((pd(Cb) - pd(C)).abs().max()):.2e}")
check("free b changes cosine geometry (expected True)", float((Gb - G1).abs().max()) > .1, f"max |dcos| {float((Gb - G1).abs().max()):.3f}, mean off-diag cos {float(Gb[~torch.eye(K, dtype=bool)].mean()):.3f}")

# --- gradient contract per replica loss ---
def grads(loss_fn):
    R.zero_grad(); z = (torch.randn(B, D) * 2.0).requires_grad_(True)
    loss = loss_fn(z, R()); loss.backward()
    gq = R.lin.parametrizations.weight.original.grad
    return (0.0 if gq is None else float(gq.abs().max())), (0.0 if z.grad is None else float(z.grad.abs().max()))
def vq_codebook(z, C):
    q = C[torch.cdist(z.detach(), C.detach()).argmin(1)]; return F.mse_loss(q, z.detach())
def vq_commit(z, C):
    q = C[torch.cdist(z.detach(), C.detach()).argmin(1)]; return F.mse_loss(z, q.detach())
def cos_kl(z, C, s=None, tau=.1):
    pv = F.log_softmax(F.normalize(z, dim=-1) @ F.normalize(C, dim=-1).T / tau, -1)
    pt = F.softmax(torch.randn(z.shape[0], K, generator=torch.Generator().manual_seed(1)), -1)
    return F.kl_div(pv, pt.detach(), reduction="batchmean")
def ste_dna(z, C):
    q = C[torch.cdist(z.detach(), C.detach()).argmin(1)]; q_st = z + (q - z).detach()
    head = torch.ones(D, 12) / D; return (q_st @ head).pow(2).sum()
for name, fn, want_q, want_z in (("VQ codebook term", vq_codebook, True, False), ("VQ commitment", vq_commit, False, True),
                                 ("cosine KL (normalize(C))", cos_kl, True, True), ("STE DNA path", ste_dna, False, True)):
    gq, gz = grads(fn)
    check(f"{name}: Q grad {'non-zero' if want_q else 'zero'}, token grad {'non-zero' if want_z else 'zero'}", (gq > 0) == want_q and (gz > 0) == want_z, f"(|dQ| {gq:.2e}, |dz| {gz:.2e})")
z = torch.randn(B, D)
k1 = cos_kl(z, R().detach()); R.s = 2.0; k2 = cos_kl(z, R().detach()); R.s = 1.0
check("cosine KL invariant to s", torch.allclose(k1, k2, atol=1e-12))

print(f"\n{'ALL PASS' if not FAIL else 'FAILED: ' + ', '.join(FAIL)}")
sys.exit(1 if FAIL else 0)
