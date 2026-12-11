"""(2026-12-01, step-3 remainder) caption intervention on the fixed case set (cases/cases_20261201.json), CURRENT COCO s42 e044
(CUR-B run = CURRENT). Same student input (the image's plain-view cached tokens). For each case, the slot-3 (action) caption raw
feature is replaced by the frozen CLIP text feature of: the original Qwen C_action (control: equals the cached feature, cos >= .999),
a meaning-preserving paraphrase, a meaning-changing sentence (all texts and their truth judgements were fixed in the case file before
this run). Measured per text: teacher action anchor (cos to the original), teacher post-mask plan (training-mode copy forward;
action-column TV of the column-normalised weight, row TV over patches), and, injecting these teacher anchors into the deployment
forward, the action codeword and the final action codon. The student input and path are fixed by design (student outputs under the different captions are NOT separately recorded).
Usage: rd_intervene.py OUT.json"""
import copy, json, os, sys
WT = "/home/yschoi/gdna_textdiag"; TD = os.path.join(WT, "result/analysis/textdiag_2026-10")
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, os.path.join(TD, "stageRA"))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F  # noqa: E402
import model_siglip2 as MS, dataloaders as DL, train_siglip2 as TR  # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch  # noqa: E402
from dna_utils import build_clip_text_tokenizer  # noqa: E402
from models.pretrained_backbone import coerce_pooled_to_tensor  # noqa: E402
from slot_role_probe import parse_args_txt  # noqa: E402
from slot_aware_projection import batch_global_first  # noqa: E402
import glob  # noqa: E402
RUN = glob.glob("/home/yschoi/GroundedDNA/result/*coco*CURB_N59_s42+*")[0] + "/epoch_ckpt/e044"
cases = [c for c in json.load(open(os.path.join(TD, "stageRD/cases/cases_20261201.json")))["cases"] if c["intervention"]]
dev = "cuda"; torch.manual_seed(0)
args = parse_args_txt(os.path.join(RUN, "args.txt")); args.device = dev; args.lambda_mec = 0.0
m = MS.SigLIP2SemanticOTModel(args); ck = os.path.join(RUN, "model_state_dict.pth")
m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False); apply_inference_epoch(m, ck, args); m.to(dev).eval()
ts, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"), test_transform=TR.get_transform("test"),
                           load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
                           qwen_text_cache_path=args.qwen_text_cache_path, siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
tok = build_clip_text_tokenizer(); clipm = m.backbone.model


def tfeat(t):
    e = tok([t], padding="max_length", truncation=True, max_length=64, return_tensors="pt", return_attention_mask=True).to(dev)
    with torch.no_grad():
        return coerce_pooled_to_tensor(clipm.get_text_features(input_ids=e["input_ids"], attention_mask=e["attention_mask"])).float()


INJ = {"a": None}; orig_fr = m.free_router.forward
m.free_router.forward = lambda *a, **k: INJ["a"].to(orig_fr(*a, **k).dtype) if INJ["a"] is not None else orig_fr(*a, **k)
out = {"run": RUN, "cases": []}
for c in cases:
    b = ts[c["row"]]; vt = b["cached_visual_tokens_raw"][None].to(dev); vg = b["cached_visual_global"][None].to(dev)
    tp = b["cached_text_part_raw"][None].to(dev); ht = torch.as_tensor([bool(b["has_text"])]).to(dev)
    res = {"case": c["case"], "row": c["row"]}; texts = c["intervention"]; per = {}
    for kind in ("orig", "paraphrase", "change"):
        raw = tfeat(texts[kind])
        if kind == "orig":
            res["control_orig_reencode_cos"] = float(F.cosine_similarity(raw, tp[:, 3].float(), dim=-1))
        tm = copy.deepcopy(m); tm.free_router.forward = orig_fr.__get__(tm.free_router) if False else tm.free_router.forward; tm.train()
        for mod in tm.modules():
            if isinstance(mod, nn.Dropout):
                mod.eval()
        tpx = tp.clone(); tpx[:, 3] = raw.to(tp.dtype); INJ["a"] = None
        rs = torch.get_rng_state(); rsc = torch.cuda.get_rng_state_all()
        with torch.no_grad():
            ot = tm(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=vt,
                    cached_visual_global=vg, cached_text_part_raw=tpx, cached_has_text=ht)
        torch.set_rng_state(rs); torch.cuda.set_rng_state_all(rsc); del tm
        A = ot["free_teacher_anchors"].detach(); P = ot["local_routing_matrix"][0].detach().float().cpu().numpy()
        INJ["a"] = A
        with torch.no_grad():
            o = m(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=vt,
                  cached_visual_global=vg, cached_text_part_raw=None, cached_has_text=None)
        INJ["a"] = None
        raw15 = o["base_indices"].detach().cpu().numpy().astype(np.int8); bio = batch_global_first(raw15)[0].reshape(5, 3)
        per[kind] = {"anchor3": A[0, 2].float(), "anchors": A[0].float(), "plan": P, "cw3": int(o["codebook_indices"][0, 3]), "codon3": bio[3].tolist()}
    def colw(P):
        return P[:, 2] / max(P[:, 2].sum(), 1e-12)
    def rown(P):
        s = P.sum(1, keepdims=True); return np.where(s > 1e-9, P / np.maximum(s, 1e-12), 0)
    for kind in ("paraphrase", "change"):
        res[kind] = {"text": texts[kind], "truth": texts[f"{kind}_truth"],
                     "action_anchor_cos_to_orig": float(F.cosine_similarity(per[kind]["anchor3"], per["orig"]["anchor3"], dim=0)),
                     "other_anchors_max_abs_change": float((per[kind]["anchors"][[0, 1, 3]] - per["orig"]["anchors"][[0, 1, 3]]).abs().max()),
                     "action_column_TV": float(.5 * np.abs(colw(per[kind]["plan"]) - colw(per["orig"]["plan"])).sum()),
                     "row_TV_mean": float((.5 * np.abs(rown(per[kind]["plan"]) - rown(per["orig"]["plan"])).sum(1)).mean()),
                     "action_codeword_same": per[kind]["cw3"] == per["orig"]["cw3"], "action_final_codon_same": per[kind]["codon3"] == per["orig"]["codon3"]}
    res["orig"] = {"text": texts["orig"], "truth": texts["orig_truth"] if "orig_truth" in texts else c["T2"]["orig_truth"], "cw3": per["orig"]["cw3"], "codon3": per["orig"]["codon3"]}
    out["cases"].append(res); print(json.dumps(res), flush=True)
json.dump(out, open(sys.argv[1], "x"), indent=1)
