"""R7 mutation battery on a scratch copy (never the worktree). Each mutant: exact-string edits (each must match once) -> the two focused
test files -> restore. Records rc and the failing tests as observed. Usage: battery.py TREE OUT.json"""
import json, os, re, subprocess, sys
TREE, OUT = sys.argv[1], sys.argv[2]
assert "/scratchpad/r7_mut/tree" in os.path.realpath(TREE), "mutants run on the scratch copy only"
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
TESTS = ["tests/test_slot_recon.py", "tests/test_routing_pool_hard.py"]
MS, LS = "model_siglip2.py", "loss_siglip2.py"
MUT = {
 "H1 argmax -> argmin": [(MS, "_top = _Pl.argmax(dim=-1)", "_top = _Pl.argmin(dim=-1)")],
 "H2 row mass dropped (simple mean)": [(MS, "_H = (_oh * _r.unsqueeze(-1)).detach()", "_H = _oh.detach()")],
 "H3 empty-slot fallback removed": [(MS, "torch.where(_empty.unsqueeze(-1), local_semantic_visual_tokens, _z_hard)", "_z_hard")],
 "H4 straight-through term dropped": [(MS, "_W = _H + (_Pl - _Pl.detach())", "_W = _H")],
 "H5 hard rule skipped in eval": [(MS, 'if self.routing_pool_mode == "hard_top1":\n                # (2026-11-23', 'if self.routing_pool_mode == "hard_top1" and self.training:\n                # (2026-11-23')],
 "H6 zero-mass rows counted for slot 1": [(MS, "_oh = F.one_hot(_top, num_classes=_Pl.shape[-1]).to(_Pl.dtype) * _has.unsqueeze(-1).to(_Pl.dtype)", "_oh = F.one_hot(_top, num_classes=_Pl.shape[-1]).to(_Pl.dtype)")],
 "H7 per-axis fallback rate reads axis 1 for every axis": [(MS, 'out[f"routing_pool_empty_frac_s{_m + 1}"] = _empty[:, _m].to(_Pl.dtype)', 'out[f"routing_pool_empty_frac_s{_m + 1}"] = _empty[:, 0].to(_Pl.dtype)')],
 "H8 the plan is overwritten by the hard weights": [(MS, "_slot_pool_w = torch.where(_empty.unsqueeze(1), _P_pool.detach(), _H)", "_slot_pool_w = torch.where(_empty.unsqueeze(1), _P_pool.detach(), _H); local_routing_matrix = _H")],
 "S1 target keeps its gradient": [(MS, "y = patch_raw.detach().float()", "y = patch_raw.float()"), (MS, "t = ((u - mu) / sigma).detach()", "t = ((u - mu) / sigma)")],
 "S2 q not normalised over patches": [(MS, "q = (w / mass.clamp_min(1e-12).unsqueeze(1)).transpose(1, 2)", "q = w.transpose(1, 2)")],
 "S3 shuffle is the identity": [(MS, "slot_tokens.detach().roll(shifts=-1, dims=0)", "slot_tokens.detach().roll(shifts=0, dims=0)")],
 "S4 global slot decoded instead of the locals": [(MS, 'slot_recon_terms(self.slot_decoder, semantic_visual_tokens[:, 1:, :], feats', 'slot_recon_terms(self.slot_decoder, semantic_visual_tokens[:, :-1, :], feats')],
 "S5 term not added to the total": [(LS, "total = total + self.lambda_slot_recon * loss_slot_recon", "total = total + 0.0 * loss_slot_recon")],
 "S6a term missing in the single-view eval forward (model)": [(MS, "if self.slot_decoder is not None:\n            # (2026-11-23", "if self.slot_decoder is not None and self.training:\n            # (2026-11-23")],
 "S6b single-view value replaced by zero (loss)": [(LS, "loss_slot_recon = sum(o[\"slot_recon_loss\"] for o in _sr_fw) / _k", "loss_slot_recon = (sum(o[\"slot_recon_loss\"] for o in _sr_fw) / _k) * (1.0 if outputs_view2 is not None else 0.0)")],
 "S7 zero-output baseline as a uniform mean": [(MS, "l0 = ((t.pow(2).mean(dim=-1).unsqueeze(1) * q).sum(dim=-1) * act).sum() / n_act", "l0 = t.pow(2).mean()")],
 "S8 pooling weights keep their gradient": [(MS, "w = pool_w.detach().float()", "w = pool_w.float()")],
 "S9 one scalar sigma instead of per feature": [(MS, "sigma = (u - mu).pow(2).mean(dim=(0, 1), keepdim=True).sqrt().clamp_min(1e-6)", "sigma = (u - mu).pow(2).mean().sqrt().clamp_min(1e-6)")],
 "S10 view 2 ignored in the paired mean": [(LS, "_sr_fw = [outputs] + ([outputs_view2] if outputs_view2 is not None else [])", "_sr_fw = [outputs]")],
 "S11 global RNG not restored after building the decoder": [(MS, "            torch.random.set_rng_state(_rng)\n", "")],
 "S12 inactive slots counted in the mean": [(MS, "n_act = active.sum().clamp_min(1).to(t.dtype)", "n_act = torch.tensor(float(active.numel()))")],
 "S13 decoder input detached (no gradient to the adapter)": [(MS, "pred = decoder(s.float())", "pred = decoder(s.detach().float())")],
 "S14 positional encoding not added": [(MS, "x = slot_tokens[:, :, None, :] + self.slot_emb[None, :, None, :] + self.pos_emb[None, None, :, :]", "x = slot_tokens[:, :, None, :] + self.slot_emb[None, :, None, :] + 0.0 * self.pos_emb[None, None, :, :]")],
}
env = dict(os.environ, GDNA_NUM_SEMANTIC_PARTS="5", OMP_NUM_THREADS="8", CUDA_VISIBLE_DEVICES=""); env.pop("PYTHONPATH", None)
def run():
    r = subprocess.run([PY, "-m", "pytest", *TESTS, "-q", "-p", "no:cacheprovider", f"--basetemp={os.path.dirname(TREE)}/pt"], cwd=TREE, env=env, capture_output=True, text=True, timeout=900)
    failed = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+)", r.stdout, re.M)))
    tail = [l for l in r.stdout.strip().splitlines() if l.strip()][-1] if r.stdout.strip() else ""
    return r.returncode, failed, tail
res = {"baseline": dict(zip(("rc", "failed", "tail"), run()))}
assert res["baseline"]["rc"] == 0, res["baseline"]
for name, edits in MUT.items():
    orig = {}
    try:
        for f, a, b in edits:
            p = os.path.join(TREE, f); s = orig.setdefault(f, open(p).read()); cur = open(p).read()
            assert cur.count(a) == 1, (name, f, a[:60], cur.count(a))
            open(p, "w").write(cur.replace(a, b))
        rc, failed, tail = run()
    finally:
        for f, s in orig.items():
            open(os.path.join(TREE, f), "w").write(s)
    res[name] = {"rc": rc, "failed": failed, "tail": tail, "detected": rc == 1 and len(failed) > 0}
    print(f"{'DETECTED' if res[name]['detected'] else 'SURVIVED'} | {name} | rc {rc} | {len(failed)} failing: {[x.split('::')[-1] for x in failed][:4]}", flush=True)
res["after"] = dict(zip(("rc", "failed", "tail"), run()))
print("baseline:", res["baseline"]["tail"], "| after restore:", res["after"]["tail"])
n = sum(1 for k, v in res.items() if k not in ("baseline", "after") and v["detected"]); print(f"{n} of {len(MUT)} detected")
json.dump(res, open(OUT, "w"), indent=1)
