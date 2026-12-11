"""Synthetic check (no data, no model): what the BU term does on one spherical local slot under three distance units at tau = .1.
Tokens u on the sphere of radius sqrt(D), K = 64 near-orthogonal codewords of the same radius. Two token sets:
  A 'smoke-like': 1,000 tokens, hard assignments on 31 codewords with a top bucket of ~27 %, cosine to the assigned codeword ~ .48
  B 'collapsed, low margin': hard assignments on 5 codewords only, cosine to the assigned codeword ~ .10, noise orthogonal to all codewords
Units: d = 2D(1-cos) (as implemented), 2(1-cos) (divided by D), (1-cos) (divided by 2D; then softmax(-d/tau) = softmax(cos/tau)).
Reported: mean max P (saturation), hard-used vs effective soft usage (perplexity of the mean P), cb_balance, cb_uncorr, and the gradient norm
on the tokens of lambda_bu * bu (lambda .02, rho .1) relative to lambda_vq * beta * commitment (.25 * .25) and lambda_kl * KL (.05, tau_v .1)."""
import math, torch, torch.nn.functional as F
torch.manual_seed(0); D, K, B, tau = 768, 64, 1000, .1; s = math.sqrt(D)
C = F.normalize(torch.randn(K, D, dtype=torch.float64), dim=-1)                      # near-orthogonal (random in 768-d)
def tokens(n_used, top, cos_a, clean=False):
    w = torch.tensor([top] + [(1 - top) / (n_used - 1)] * (n_used - 1), dtype=torch.float64)
    k = torch.multinomial(w, B, replacement=True); noise = F.normalize(torch.randn(B, D, dtype=torch.float64), dim=-1)
    if clean:                                                                         # noise orthogonal to every codeword: the other cosines are exactly 0
        Qc, _ = torch.linalg.qr(C.T); noise = noise - (noise @ Qc) @ Qc.T
    noise = F.normalize(noise - (noise * C[k]).sum(-1, keepdim=True) * C[k], dim=-1)
    return (s * (cos_a * C[k] + math.sqrt(1 - cos_a ** 2) * noise)).requires_grad_(True), k
def report(name, n_used, top, cos_a, clean=False):
    u, k = tokens(n_used, top, cos_a, clean); cos = F.normalize(u, dim=-1) @ C.T; hard = cos.argmax(-1)
    hu = torch.bincount(hard, minlength=K).double() / B
    print(f"\n{name}: hard used {int((hu > 0).sum())} of {K}, top bucket {float(hu.max()):.3f}, mean cos to assigned {float(cos.max(-1).values.mean()):.3f}")
    commit = F.mse_loss(u, (s * C[hard]).detach()); g_c = torch.autograd.grad(.25 * .25 * commit, u)[0].norm()
    tgt = F.one_hot(k, K).double() * .98 + .02 / K; kl = F.kl_div(F.log_softmax(cos / .1, -1), tgt, reduction="batchmean"); g_k = torch.autograd.grad(.05 * kl, u, retain_graph=True)[0].norm()
    for label, d in (("2D(1-cos)  [as implemented]", 2 * D * (1 - cos)), ("2(1-cos)   [/ D]", 2 * (1 - cos)), ("(1-cos)    [/ 2D]", 1 - cos)):
        P = F.softmax(-d / tau, -1); usage = P.mean(0); pp = float(torch.exp(-(usage * usage.clamp_min(1e-300).log()).sum()))
        bal = F.mse_loss(usage, torch.full_like(usage, 1 / K)); G = (K / B) * P.T @ P; unc = ((G * (1 - torch.eye(K, dtype=torch.float64))) ** 2).mean()
        g = torch.autograd.grad(.02 * (bal + .1 * unc), u, retain_graph=True)[0].norm()
        print(f"  d = {label:30s} mean max P {float(P.max(-1).values.mean()):.3f} | soft-usage perplexity {pp:5.1f} | cb_balance {float(bal):.2e} cb_uncorr {float(unc):.2e} | "
              f"|grad lambda*bu| / |grad commit| {float(g / g_c):.2e}  / |grad KL| {float(g / g_k):.2e}")
report("A smoke-like (31 used, top ~.27, cos ~.48)", 31, .27, .48)
report("B collapsed with low margin (5 used, cos ~.10, other cosines ~0)", 5, .40, .10, clean=True)
