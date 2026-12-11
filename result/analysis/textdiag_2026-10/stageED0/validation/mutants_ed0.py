"""ED0 gate mutants (each must make ed0.main exit with its gate code): M1 tau_t x1.1 in the recompute -> G2 (4);
M2 route B without the freeze -> G3 (5); control (no patch) -> rc 0."""
import os, sys, runpy
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import ed0
mode, out = sys.argv[1], sys.argv[2]
ckpt = sys.argv[3]
if mode == "M1":
    orig = ed0.kl_recompute
    def kl_m(crit, *a):
        crit.text_code_kl_tau_t = float(crit.text_code_kl_tau_t) * 1.1
        return orig(crit, *a)
    ed0.kl_recompute = kl_m
elif mode == "M2":
    orig_b = ed0.route_b
    def rb(pristine, args, e, f1, seed):
        import copy, torch, numpy as np, random
        model = copy.deepcopy(pristine); crit = ed0.LS.DNACodonHashLoss(args).to("cpu")
        ed0.W.prepare_epoch(model, crit, args, e); q = model.quantizer
        before = {n: b.detach().clone() for n, b in q.named_buffers()}
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        with torch.no_grad():
            o = model(**f1)
        ch = [n for n, b in q.named_buffers() if n in before and not torch.equal(before[n], b) and n != "_revive_step"]
        bank = q.get_effective_codebooks().detach().clone()
        return o, bank, q.get_effective_active_mask().detach().clone(), crit, {
            "quantizer_buffers_changed": ch, "bank_equals_pristine": bool(torch.equal(bank, pristine.quantizer.get_effective_codebooks()))}
    ed0.route_b = rb
sys.argv = ["ed0.py", "--ckpt_dir", ckpt, "--epoch", "44", "--batches", os.path.join(os.path.dirname(HERE), "stageWD/batches/coco.json"),
            "--out", out, "--batch_ids", "0"]
try:
    ed0.main(); print("EXIT 0")
except SystemExit as e:
    print("EXIT", e.code)
