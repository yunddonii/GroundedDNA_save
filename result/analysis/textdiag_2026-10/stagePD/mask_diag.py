"""Read-only: teacher (caption-routed) vs student plans before / after the confidence-adaptive top-p mask, on a PD checkpoint."""
import os, sys, json
WT = "/home/yschoi/gdna_textdiag"; sys.path.insert(0, WT); sys.path.insert(0, WT + "/scripts")
import numpy as np, torch
import model_siglip2 as MS; import dataloaders as DL
from dna_utils.runtime_state import apply_inference_epoch
assert MS.__file__.startswith(WT)
from slot_role_probe import parse_args_txt
rd, n_rows = sys.argv[1], int(sys.argv[2])
args = parse_args_txt(os.path.join(rd, "args.txt")); args.device = "cpu"; args.lambda_mec = 0.0
m = MS.SigLIP2SemanticOTModel(args)
ck = os.path.join(rd, "model_state_dict.pth")
m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
apply_inference_epoch(m, ck, args)
assert float(getattr(args, "adapter_dropout", 0.0)) == 0.0
cache = args.siglip2_feature_cache_dir
opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
tr, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                           load_database=False, load_test=False, return_index=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
                           siglip2_feature_cache_dir=cache)
rows = np.asarray(tr._feat_cache_rows); idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt)][:n_rows]
q = m.quantizer; saved = q.update_mode; q.update_mode = "frozen_for_diag"
TP, TQ, SP, SQ = [], [], [], []
with torch.no_grad():
    for s0 in range(0, len(idx), 50):
        smp = [tr[i] for i in idx[s0:s0 + 50]]
        kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                  cached_visual_tokens_raw=torch.stack([s["cached_visual_tokens_raw"] for s in smp]),
                  cached_visual_global=torch.stack([s["cached_visual_global"] for s in smp]))
        m.train(True)
        a = m(**kw, cached_text_part_raw=torch.stack([s["cached_text_part_raw"] for s in smp]),
              cached_has_text=torch.stack([torch.as_tensor(s["has_text"]) for s in smp]).bool())
        assert a["routing_mode"] == "text"
        m.train(False)
        b = m(**kw, cached_text_part_raw=None, cached_has_text=None)
        assert b["routing_mode"] in ("free_router", "codebook_mean")
        TP.append(a["routing_matrix_premask"]); TQ.append(a["local_routing_matrix"])
        SP.append(b["routing_matrix_premask"]); SQ.append(b["local_routing_matrix"])
q.update_mode = saved
TP, TQ, SP, SQ = (torch.cat(x).float() for x in (TP, TQ, SP, SQ))
valid = TP.sum(-1) > 0
rn = lambda P: P / P.sum(-1, keepdim=True).clamp_min(1e-12)
tp, tq, sp, sq = rn(TP), rn(TQ), rn(SP), rn(SQ)
ent = lambda p: (-(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum(-1) / np.log(4))
kt, ks = (TQ > 0), (SQ > 0)
jac = (kt & ks).sum(-1).float() / (kt | ks).sum(-1).clamp_min(1).float()
kl = lambda p, r: (p * (p.clamp_min(1e-12).log() - r.clamp_min(1e-12).log())).sum(-1)
v = lambda x: float(x[valid].mean())
out = {"run": os.path.basename(rd), "rows": len(idx), "routing_mode_deployed": b["routing_mode"],
       "kept_slots_teacher_post": v(kt.sum(-1).float()), "kept_slots_student_post": v(ks.sum(-1).float()),
       "pmax_teacher_pre": v(tp.max(-1).values), "pmax_student_pre": v(sp.max(-1).values),
       "entropy_teacher_pre": v(ent(tp)), "entropy_teacher_post": v(ent(tq)), "entropy_student_pre": v(ent(sp)), "entropy_student_post": v(ent(sq)),
       "top1_agree": v((tp.argmax(-1) == sp.argmax(-1)).float()), "kept_set_jaccard": v(jac),
       "student_post_mass_on_teacher_kept": v((sq * kt.float()).sum(-1)),
       "KL_teacherpre_studentpre (current loss)": v(kl(tp, sp)), "KL_teacherpost_studentpre": v(kl(tq, sp)),
       "teacher_post_mass_dropped_by_mask": v((tp * (~kt).float()).sum(-1))}
print(json.dumps(out))
