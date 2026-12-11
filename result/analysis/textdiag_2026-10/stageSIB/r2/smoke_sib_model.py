"""SIB model-level smoke (CPU; directive section 1 minimal list) on a 1-epoch SIB smoke checkpoint:
EMA / revival: clean training forward +1, each caption-free auxiliary forward with _ema_skip_once +0 (quantizer buffers unchanged);
UOT teacher / student kept (clean routing_mode text, free_plan_premask present); beta arms share every component (only beta * R differs);
SIB terms give finite non-zero gradients on the local codon heads and the visual adapter; repeated eval forward identical, BIOG valid 15 nt.
  smoke_sib_model.py RUN_DIR GRAPH.npz RCP.json OUT.json"""
import json, os, sys
TD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.join(TD, "stageGD")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import global_dna as GD, sib_core as S
from dna_utils.bio_constraints import is_valid_batch
run, gpath, ids_json, out = sys.argv[1:5]
torch.manual_seed(0); args, model, *_ = GD.build(run, "cpu")
trainset, opt, A_, B_, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, ids_json)
S.STATE.update(on=True, graph=S.load_graph(gpath), graph_path=gpath)
smp = S.BalancedSampler(opt, 32, S.STATE["graph"]); rows = next(iter(smp))
items = [dict(trainset[r]) for r in rows]; st = lambda k: torch.stack([x[k] for x in items])
tp, ht = st("cached_text_part_raw"), torch.tensor([bool(x["has_text"]) for x in items])
q = model.quantizer; bufs = lambda: {k: v.detach().clone() for k, v in q.named_buffers()}
model.train(); rep = {"rows": len(rows)}
b0 = bufs(); r0 = int(q._revive_step)
oc = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=st("cached_visual_tokens_raw"),
           cached_visual_global=st("cached_visual_global"), cached_text_part_raw=tp, cached_has_text=ht)
b1 = bufs(); r1 = int(q._revive_step)
aux = []
for v in (0, 1):
    q._ema_skip_once = True
    aux.append(model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=st(f"cached_visual_tokens_aug{v}"),
                     cached_visual_global=st(f"cached_visual_global_aug{v}"), cached_text_part_raw=None, cached_has_text=None))
b2 = bufs(); r2 = int(q._revive_step)
rep["revive_step_clean_plus"] = r1 - r0; rep["revive_step_aux_plus"] = r2 - r1
rep["clean_changed_quantizer_buffers"] = [k for k in b0 if not torch.equal(b0[k], b1[k])]
rep["aux_changed_quantizer_buffers"] = [k for k in b1 if not torch.equal(b1[k], b2[k])]
rep["clean_routing_mode"] = str(oc.get("routing_mode")); rep["clean_free_plan_premask_present"] = oc.get("free_plan_premask") is not None
rep["aux_routing_mode"] = [str(a.get("routing_mode")) for a in aux]
res = {}
for beta in (0.0, 0.1):
    S.STATE["beta"] = beta; S.STATE["stats"] = {}; crit = S.make_criterion(args)
    res[beta] = crit(outputs=oc, epoch=0, sib_aux=aux, sib_rows=rows)
R = S.STATE["stats"][0]["R"]
rep["components_equal_between_beta_arms"] = all(torch.equal(res[0.0][k].detach(), res[0.1][k].detach()) for k in ("loss_cibhash_ntxent", "loss_text_hash_ntxent_add"))
rep["total_diff_minus_beta_R"] = float((res[0.1]["loss"] - res[0.0]["loss"]).detach()) - 0.1 * R
model.zero_grad(set_to_none=True); res[0.1]["loss"].backward()
gn = lambda pre: [float(p.grad.norm()) for n, p in model.named_parameters() if n.startswith(pre) and p.grad is not None]
for pre in ("codon_heads.1.", "codon_heads.2.", "visual_adapter.", "free_router."):
    g = gn(pre); rep[f"grad_{pre}"] = {"n": len(g), "finite": bool(all(np.isfinite(g))), "max": max(g) if g else None}
model.eval()
with torch.no_grad():
    e1 = GD.fwd(model, st("cached_visual_tokens_raw"), st("cached_visual_global")); e2 = GD.fwd(model, st("cached_visual_tokens_raw"), st("cached_visual_global"))
raw = e1["base_indices"].numpy(); bi = GD.batch_global_first(raw.astype(np.int8))
rep["eval_repeat_identical"] = bool((raw == e2["base_indices"].numpy()).all()); rep["biog_valid_fraction"] = float(is_valid_batch(bi.astype(np.int8)).mean()); rep["length"] = int(bi.shape[1])
rep["sib_stats_step"] = {k: v for k, v in S.STATE["stats"][0].items()}
rep["pass"] = (rep["revive_step_clean_plus"] == 1 and rep["revive_step_aux_plus"] == 0 and not rep["aux_changed_quantizer_buffers"] and rep["clean_changed_quantizer_buffers"]
               and rep["clean_routing_mode"] == "text" and rep["clean_free_plan_premask_present"] and rep["components_equal_between_beta_arms"]
               and abs(rep["total_diff_minus_beta_R"]) < 1e-5 and all(rep[f"grad_{p}"]["finite"] and rep[f"grad_{p}"]["n"] > 0 for p in ("codon_heads.1.", "visual_adapter."))
               and rep["eval_repeat_identical"] and rep["biog_valid_fraction"] == 1.0 and rep["length"] == 15)
json.dump(rep, open(out, "w"), indent=1, default=float); print(json.dumps(rep, default=float))
