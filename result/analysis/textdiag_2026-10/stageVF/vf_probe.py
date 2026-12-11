"""(2026-11-30 user order item 2a) action-word foil test, VB2D0 vs the matched frozen-suffix control FZ (COCO, seed 42, e044).
No training. Same images (SR validation queries, 1000), same captions, same foils, same frozen CLIP text encoder and tokenizer
(padding max_length 64, as extract_clip_text_features.py) for both models.
Foil = ONE action word replaced (nouns and length kept): the first action-lexicon word w (stageSR/lexicon_action.txt) of the
caption is replaced by the most frequent lexicon word c in the opt_train human captions with the same '-ing' form that occurs in
NONE of the image's 5 human COCO captions and not in the caption itself ('verified absent'). Caption non-mention is not proof
that c is false; the flag is reported. Exact ties of the score are counted as 'not preferring true'.
Levels:
  T1 CLIP image-text (feature level): image embedding = the model's vision suffix (blocks 10-11; VB2D0 = trained, FZ = frozen
     original) run on the cached layer-10 input, CLS -> frozen post_layernorm -> frozen visual_projection; text = the frozen CLIP
     text feature of a human caption (the first of the 5 that contains a lexicon word) and of its foil. score = cos(img,true) -
     cos(img,foil). Positive control: FZ's embedding == the cached frozen CLIP image feature (cos >= .999).
  T2 model slot level (deployed features): the deployed action-slot token (quantizer input, slot 3, pre-VQ, eval forward on the
     layer-10 cache through the model's own suffix) vs the model's own caption token of the Qwen C_action field and of its foil (the
     caption anchor this model builds in training: free_teacher_anchors of a training-mode forward of a COPY with slot-3 raw text
     replaced). Positive control: the re-encoded true C_action == the cached slot-3 text feature (cos >= .999).
Valid subset (primary): T1 rows with a foil; T2 rows whose Qwen action word is named by >= 2 of the 5 human captions (support
flag) and whose foil word is absent from all 5. Reported: P(score > 0), mean score, paired VB2D0 - FZ per image with a 1000-sample
image bootstrap interval. A global-feature gain is evidence at that feature level only, not that the 15-nt DNA keeps the relation.
Usage: vf_probe.py --out OUT.json"""
import argparse, copy, json, os, re, sys, time
WT = "/home/yschoi/gdna_textdiag"; TD = os.path.join(WT, "result/analysis/textdiag_2026-10")
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, os.path.join(TD, "stageSR"))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F  # noqa: E402
import model_siglip2 as MS, dataloaders as DL, train_siglip2 as TR  # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch  # noqa: E402
from dna_utils import build_clip_text_tokenizer  # noqa: E402
from models.pretrained_backbone import coerce_pooled_to_tensor  # noqa: E402
from slot_role_probe import parse_args_txt  # noqa: E402
from val_split import carve_val_indices, get_train_labels  # noqa: E402
from torch.utils.data import Subset, DataLoader  # noqa: E402
import sr_data as D, sr_text as T  # noqa: E402
R = "/home/yschoi/GroundedDNA/result"
RUNS = {"VB2D0": R + "/261127+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15VB2D0_N44_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044",
        "FZ": R + "/261125+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15FZ_N44_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044"}
WORD = re.compile(r"[a-z]+")


def load(run, dev):
    args = parse_args_txt(os.path.join(run, "args.txt")); args.device = dev; args.lambda_mec = 0.0
    m = MS.SigLIP2SemanticOTModel(args); ck = os.path.join(run, "model_state_dict.pth")
    res = m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), strict=False)
    assert not [k for k in res.missing_keys if "backbone." not in k] and not res.unexpected_keys
    apply_inference_epoch(m, ck, args); m.to(dev).eval(); assert m.clip_vision_suffix is not None
    return m, args


def make_foil(text, human, vocab_rank):
    toks = WORD.findall(text.lower()); ws = [t for t in toks if t in vocab_rank]
    if not ws:
        return None
    w = ws[0]; hum = set(sum((WORD.findall(h.lower()) for h in human), []))
    for c in sorted(vocab_rank, key=vocab_rank.get):
        if c != w and c.endswith("ing") == w.endswith("ing") and c not in hum and c not in toks:
            foil = re.sub(rf"\b{w}\b", c, text, count=1, flags=re.IGNORECASE)
            support = sum(w in WORD.findall(h.lower()) for h in human)
            return {"w": w, "c": c, "foil": foil, "true_support": support}
    return None


def boot(v, B=1000):
    v = np.asarray(v, float); r = np.random.default_rng(0); m = v[r.integers(0, len(v), (B, len(v)))].mean(1)
    return [round(float(v.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4), int(len(v))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); assert not os.path.exists(a.out)
    dev = "cuda"; torch.manual_seed(0); t0 = time.time()
    models = {k: load(v, dev) for k, v in RUNS.items()}
    m0, args = models["FZ"]
    trainset, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
        test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False, return_index=True,
        return_paired_aug_img=True, qwen_text_cache_path=args.qwen_text_cache_path, siglip2_feature_cache_dir=args.siglip2_feature_cache_dir,
        force_pixel_decode=False)
    opt_idx, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    paths_all, _ = D.train_split("coco")
    vpaths = [paths_all[i] for i in val_idx]; opaths = [paths_all[i] for i in opt_idx]
    caps = D.coco_captions(vpaths + opaths)
    lex = set(T_ for T_ in open(os.path.join(TD, "stageSR/lexicon_action.txt")).read().split("\n") if T_ and " " not in T_)
    freq = {}
    for p in opaths:
        for c in caps[p]:
            for t in set(WORD.findall(c.lower())):
                if t in lex:
                    freq[t] = freq.get(t, 0) + 1
    rank = {w: i for i, (w, _) in enumerate(sorted(freq.items(), key=lambda x: -x[1]))}
    qwen = {}
    for line in open(args.qwen_text_cache_path):
        d = json.loads(line); qwen[d["image_id"]] = d["codebook_texts"]["C_action"]
    tok = build_clip_text_tokenizer()
    clipm = m0.backbone.model

    def tfeat(texts):
        enc = tok(texts, padding="max_length", truncation=True, max_length=64, return_tensors="pt", return_attention_mask=True).to(dev)
        with torch.no_grad():
            return coerce_pooled_to_tensor(clipm.get_text_features(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])).float()
    items = []
    for i, p in zip(val_idx, vpaths):
        hum = caps[p]; t1 = None
        for h in hum:
            f = make_foil(h, hum, rank)
            if f:
                t1 = dict(f, true=h); break
        t2 = make_foil(qwen[p], hum, rank); t2 = dict(t2, true=qwen[p]) if t2 else None
        items.append({"row": int(i), "path": p, "t1": t1, "t2": t2})
    keep = [k for k, it in enumerate(items) if it["t1"] or it["t2"]]
    dl = DataLoader(Subset(trainset, [items[k]["row"] for k in keep]), batch_size=64, shuffle=False, num_workers=0)
    res = {k: {"t1": [], "t2": []} for k in models}; ctrl = {"fz_cls_vs_cached_global_min_cos": 1.0, "true_qwen_reencode_min_cos": 1.0}
    pos = 0
    for batch in dl:
        b = len(batch["has_text"]); its = [items[k] for k in keep[pos:pos + b]]; pos += b
        h10 = batch["cached_visual_tokens_raw"].to(dev); vg = batch["cached_visual_global"].to(dev).float()
        tp = batch["cached_text_part_raw"].to(dev); ht = batch["has_text"].to(dev)
        assert h10.shape[1] == 197, h10.shape
        t1_true = tfeat([it["t1"]["true"] if it["t1"] else "a photo" for it in its]); t1_foil = tfeat([it["t1"]["foil"] if it["t1"] else "a photo" for it in its])
        q_true = tfeat([it["t2"]["true"] if it["t2"] else "a photo" for it in its]); q_foil = tfeat([it["t2"]["foil"] if it["t2"] else "a photo" for it in its])
        has2 = torch.tensor([it["t2"] is not None for it in its], device=dev)
        if has2.any():
            ctrl["true_qwen_reencode_min_cos"] = min(ctrl["true_qwen_reencode_min_cos"], float(F.cosine_similarity(q_true[has2], tp[has2, 3].float(), dim=-1).min()))
        for name, (m, _) in models.items():
            with torch.no_grad():
                b10, b11 = m.clip_vision_suffix[0], m.clip_vision_suffix[1]
                hl = b11(b10(h10.to(b10.layer_norm1.weight.dtype), None), None)
                img = m.backbone.model.visual_projection(m.backbone.model.vision_model.post_layernorm(hl[:, 0])).float()
                if name == "FZ":
                    ctrl["fz_cls_vs_cached_global_min_cos"] = min(ctrl["fz_cls_vs_cached_global_min_cos"], float(F.cosine_similarity(img, vg, dim=-1).min()))
                s1 = F.cosine_similarity(img, t1_true, dim=-1) - F.cosine_similarity(img, t1_foil, dim=-1)
                rec = {}
                hook = m.quantizer.register_forward_hook(lambda mod, i, o: rec.__setitem__("q", i[0].detach()))
                o = m(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=h10,
                      cached_visual_global=batch["cached_visual_global"].to(dev), cached_text_part_raw=None, cached_has_text=None)
                hook.remove(); assert o["routing_mode"] == "free_router"
                slot3 = rec["q"][:, 3].float()
                anc = {}
                for kind, raw3 in (("true", tp[:, 3]), ("foil", q_foil.to(tp.dtype))):
                    tm = copy.deepcopy(m); tm.train()
                    for mod in tm.modules():
                        if isinstance(mod, nn.Dropout):
                            mod.eval()
                    tpx = tp.clone(); tpx[:, 3] = raw3
                    rs = torch.get_rng_state(); rsc = torch.cuda.get_rng_state_all()
                    ot = tm(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_visual_tokens_raw=h10,
                            cached_visual_global=batch["cached_visual_global"].to(dev), cached_text_part_raw=tpx, cached_has_text=ht)
                    torch.set_rng_state(rs); torch.cuda.set_rng_state_all(rsc); del tm
                    anc[kind] = ot["free_teacher_anchors"][:, 2].float()
                s2 = F.cosine_similarity(slot3, anc["true"], dim=-1) - F.cosine_similarity(slot3, anc["foil"], dim=-1)
            for j, it in enumerate(its):
                if it["t1"]:
                    res[name]["t1"].append((it["row"], float(s1[j])))
                if it["t2"]:
                    res[name]["t2"].append((it["row"], float(s2[j]), it["t2"]["true_support"]))
        print(f"{pos}/{len(keep)} {time.time() - t0:.0f}s", flush=True)
    out = {"controls": ctrl, "n_items": len(items), "n_t1": sum(1 for i in items if i["t1"]), "n_t2": sum(1 for i in items if i["t2"]),
           "examples": [it for it in items[:12]], "foil_pairs_t2": {}, "results": {}}
    for it in items:
        if it["t2"]:
            k = f"{it['t2']['w']}->{it['t2']['c']}"; out["foil_pairs_t2"][k] = out["foil_pairs_t2"].get(k, 0) + 1
    for lvl in ("t1", "t2"):
        A = {n: {r[0]: r for r in res[n][lvl]} for n in models}; common = sorted(set(A["VB2D0"]) & set(A["FZ"]))
        subsets = {"all": common}
        if lvl == "t2":
            subsets["valid_support>=2"] = [r for r in common if A["FZ"][r][2] >= 2]
            subsets["support==0"] = [r for r in common if A["FZ"][r][2] == 0]
        for sn, rows in subsets.items():
            if not rows:
                continue
            d = {}
            for n in models:
                sc = np.array([A[n][r][1] for r in rows]); d[n] = {"P(prefer_true)": boot(sc > 0), "mean_score": boot(sc)}
            dv = np.array([A["VB2D0"][r][1] for r in rows]) - np.array([A["FZ"][r][1] for r in rows])
            pv = (np.array([A["VB2D0"][r][1] > 0 for r in rows]).astype(float) - np.array([A["FZ"][r][1] > 0 for r in rows]).astype(float))
            d["VB2D0_minus_FZ"] = {"mean_score_diff": boot(dv), "prefer_true_diff": boot(pv)}
            out["results"][f"{lvl}/{sn}"] = d
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(a.out, "x"), indent=1, default=str)
    print(json.dumps({"controls": ctrl, "results": out["results"]}, indent=1))


if __name__ == "__main__":
    main()
