"""Tier A, stage 1 (2026-11-19; user order 2026-11-18 23:50 via supervision, plan v8 "병행"; design stageV7/TIERA_DESIGN_20261113_r2.md +
R2_AMEND1_20261113.md; pre-registration stageTA/PREREGISTRATION_TIERA.md). Frozen CURRENT COCO, one seed per call. No training, no
official / sealed split: DB = the 1,000 held-out training rows (val_split carve of the run's own args), final BIOG codes.

Query: object A -> CLIP text feature of the fixed template "a photo of a/an {A}" (the cache's own text encoder, max_length 64) placed in
text column m -> the model's per-slot whitening (column m) -> text_adapter[m] -> quantizer -> codon head m -> argmax = RAW query codon
q_m(A), m in {1, 2} (object slots). Score D(A, B; x) = min over the two distinct-slot placements of the base Hamming sums against the
image's FINAL BIOG codons at slots 1 and 2 (stageV7/synth/tiera_scorer.evaluate_pair_query; tie-aware AND AP / P@10 / P@50).
Every unordered pair of the 80 COCO categories is scored (no query selection); strata by opt_train co-occurrence of the pair
(labels of opt_train rows only): frequent >= 30, rare 1-4, zero 0 (r2); 5-29 reported as 'mid' (outside the r2 strata). R_AND = 0 on
the held-out rows -> unavailable (every metric None, counted). Controls with the same AND relevance: A-only / B-only single-object
queries (min over the two object slots); all-tie chance; CLIP reference = cosine of the pair template "a photo of a/an {A} and a/an {B}"
with the cached CLIP image embedding (higher = closer, fixed). Top-50 expected composition both / A-only / B-only / neither (tie-aware).
Positive controls (fail-closed, exit 3): PC1 the explicit query path equals the model's own training-mode text path on real captions
(codebook indices and argmax codons, slots 1-4); PC2 held-out labels = COCO instances categories (alphabetical columns) by image id and
the image-id order is the same for every seed (checked by the summariser); PC3 re-encoding the first batch gives the same codes and
every final code satisfies the bio constraints; PC4 planted codes: rows with both labels get exactly (q1(A), q2(B)) -> AP = 1.
Usage: tiera_eval.py --run_dir RUN --seed S --out OUT.json   (env TIERA_WT = the read-only code snapshot)"""
import argparse, copy, hashlib, json, os, sys

WT = os.environ.get("TIERA_WT")
assert WT and os.path.isdir(WT), "set TIERA_WT to the read-only code snapshot"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, os.path.join(WT, "_analysis"))
import numpy as np, torch                                    # noqa: E402
import model_siglip2 as MS                                   # noqa: E402
import dataloaders as DL                                     # noqa: E402
import train_siglip2 as TR                                   # noqa: E402
import extraction_siglip2 as EX                              # noqa: E402
from dna_utils.runtime_state import apply_inference_epoch    # noqa: E402
from dna_utils.bio_constraints import batch_project_to_valid  # noqa: E402,F401  (constraint reference)
import val_split as VS                                       # noqa: E402
import models.pretrained_backbone_clip as PBC                # noqa: E402
from models.pretrained_backbone_clip import CLIPBackbone  # noqa: E402
from models.pretrained_backbone import coerce_pooled_to_tensor  # noqa: E402
from dna_utils import build_clip_text_tokenizer  # noqa: E402
from slot_aware_projection import batch_global_first         # noqa: E402
import slot_aware_projection as SAP                          # noqa: E402
import tiera_scorer as TS                                    # noqa: E402
from slot_role_probe import parse_args_txt                   # noqa: E402  (last: it may prepend the main tree to sys.path)
for _m in (MS, DL, TR, EX, TS, VS, PBC, SAP):
    assert os.path.realpath(_m.__file__).startswith(os.path.realpath(WT) + "/"), _m.__file__

COCO_ANN = ("/home/yschoi/GroundedDNA/dataset/MSCOCO/annotations/instances_train2014.json",
            "/home/yschoi/GroundedDNA/dataset/MSCOCO/annotations/instances_val2014.json")   # the training cache holds both (6,766 / 3,234)
KS = (10, 50); STRATA = (("frequent", 30, 10 ** 9), ("mid", 5, 29), ("rare", 1, 4), ("zero", 0, 0))


def art(w):
    return "an" if w[0].lower() in "aeiou" else "a"


def load_model(run_dir, dev):
    args = parse_args_txt(os.path.join(run_dir, "args.txt"))
    args.device = dev; args.lambda_mec = 0.0
    model = MS.SigLIP2SemanticOTModel(args)
    ckpt = os.path.join(run_dir, "model_state_dict.pth")
    res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
    assert not res.unexpected_keys and not any("free_router" in k for k in res.missing_keys), (res.missing_keys, res.unexpected_keys)
    apply_inference_epoch(model, ckpt, args)
    return args, model.to(dev).eval(), res.missing_keys


def clip_text(texts, dev):
    bb = CLIPBackbone("openai/clip-vit-base-patch16").to(dev).eval(); tok = build_clip_text_tokenizer("openai/clip-vit-base-patch16")
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], padding="max_length", truncation=True, max_length=64, return_tensors="pt", return_attention_mask=True).to(dev)
            out.append(coerce_pooled_to_tensor(bb.model.get_text_features(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])).float().cpu())
    return torch.cat(out)


def text_codons(model, raw):
    """raw [Q, 5, 512] cached-space text features -> (argmax codons [Q, 5, 3], codebook indices [Q, 5]) through the training text path."""
    with torch.no_grad():
        x = model._whiten_slots(raw.to(next(model.parameters()).device), 0).to(raw.dtype)
        if model.codebook_text_prompts is not None:
            x = x + model.codebook_text_prompts.unsqueeze(0)
        tok = torch.stack([model.text_adapter[m](x[:, m, :]) for m in range(x.shape[1])], dim=1)
        o = model._encode_text_tokens_to_dna(tok, allow_mm_ema=False)
        Q = raw.shape[0]
        return o["continuous_code"].reshape(Q, 5, 3, 4).argmax(-1).cpu().numpy(), o["codebook_indices"].cpu().numpy()


def pc1_query_path(model, batch, dev):
    """the explicit path vs the model's own training-mode text path on the same real captions (state restored afterwards)."""
    keep = copy.deepcopy(model.state_dict()); rng = torch.get_rng_state()
    model.train()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.eval()
    model.quantizer._ema_skip_once = True
    with torch.no_grad():
        out = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                    cached_visual_tokens_raw=batch["cached_visual_tokens_raw"].to(dev), cached_visual_global=batch["cached_visual_global"].to(dev),
                    cached_text_part_raw=batch["cached_text_part_raw"].to(dev), cached_has_text=torch.ones(len(batch["idx"]), dtype=torch.bool, device=dev))
    model.load_state_dict(keep); model.eval(); torch.set_rng_state(rng)
    B = len(batch["idx"])
    ref_c = out["text_continuous_code"].reshape(B, 5, 3, 4).argmax(-1).cpu().numpy(); ref_k = out["text_codebook_indices"].cpu().numpy()
    got_c, got_k = text_codons(model, batch["cached_text_part_raw"].float())
    return {"rows": B, "codon_equal": bool((ref_c[:, 1:] == got_c[:, 1:]).all()), "index_equal": bool((ref_k[:, 1:] == got_k[:, 1:]).all()),
            "codon_agree_frac": float((ref_c[:, 1:] == got_c[:, 1:]).all(-1).mean())}


def bio_ok(code):
    gc = np.isin(code, (1, 2)).mean(1)                       # A C G T = 0 1 2 3: C, G count
    run = np.ones(len(code), int); cur = np.ones(len(code), int)
    for j in range(1, code.shape[1]):
        cur = np.where(code[:, j] == code[:, j - 1], cur + 1, 1); run = np.maximum(run, cur)
    return (gc >= 0.40 - 1e-9) & (gc <= 0.60 + 1e-9) & (run <= 3)


def topk_composition(scores, pa, pb, k):
    """expected counts of both / A-only / B-only / neither among the top k (ascending score; tie groups cut proportionally)."""
    cat = np.where(pa & pb, 0, np.where(pa, 1, np.where(pb, 2, 3))); res = np.zeros(4); left = k
    for v in np.unique(scores):
        g = scores == v; n = int(g.sum()); take = min(n, left)
        res += take / n * np.bincount(cat[g], minlength=4); left -= take
        if left == 0:
            break
    return dict(zip(("both", "A_only", "B_only", "neither"), res.tolist()))


def metrics(scores, rel):
    return {"ap": TS.tie_ap(scores, rel), "p": {k: TS.tie_p_at_k(scores, rel, k) for k in KS}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run_dir", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); assert not os.path.exists(a.out), "written once"
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0)
    args, model, missing = load_model(a.run_dir, dev)
    assert int(args.random_seed) == a.seed and args.dataset == "MSCOCO" and args.num_semantic_parts == 5
    trainset, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
                                     test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False,
                                     return_index=True, return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
                                     siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    carve_val_indices, get_train_labels = VS.carve_val_indices, VS.get_train_labels
    Ltr = np.asarray(get_train_labels(trainset))
    opt_idx, val_idx, _ = carve_val_indices(Ltr, ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    ids = json.load(open(os.path.join(args.siglip2_feature_cache_dir, "image_ids.json"))); fr = np.asarray(trainset._feat_cache_rows)
    val_ids = [str(ids[int(fr[int(i)])]) for i in val_idx]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, val_idx.tolist()), batch_size=args.batch_size, shuffle=False, num_workers=0)
    enc = EX.encode_split(model, loader, dev, "tiera_val")
    raw = enc["base_indices"].astype(np.int8); lab = enc["multi_hot_labels"].astype(bool)
    assert raw.shape == (len(val_idx), 15) and lab.shape == (len(val_idx), 80)
    final = np.asarray(batch_global_first(raw)).astype(np.int64)
    P = {}
    # PC2: labels vs COCO instances by image id (alphabetical category columns)
    inst, names = {}, None                                   # file name -> category names (train2014 and val2014)
    for p in COCO_ANN:
        coco = json.load(open(p)); nm = sorted(c["name"] for c in coco["categories"]); assert names in (None, nm); names = nm
        id2name = {c["id"]: c["name"] for c in coco["categories"]}; id2fn = {im["id"]: im["file_name"] for im in coco["images"]}
        for im in coco["images"]:
            inst.setdefault(im["file_name"], set())
        for an in coco["annotations"]:
            inst[id2fn[an["image_id"]]].add(id2name[an["category_id"]])
    mism = 0; missing_img = 0
    for r, iid in enumerate(val_ids):
        fn = os.path.basename(iid)
        if fn not in inst:
            missing_img += 1; mism += 1; continue
        want = np.zeros(80, bool); want[[names.index(n) for n in inst[fn]]] = True
        mism += int(not np.array_equal(want, lab[r]))
    P["pc2_images_not_in_annotations"] = missing_img
    P["pc2_label_mismatch_rows"] = mism; P["pc2_person_column"] = names.index("person")
    # PC3: determinism of the first batch + constraints of every final code
    first = next(iter(loader))
    with torch.no_grad():
        o = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                  cached_visual_tokens_raw=first["cached_visual_tokens_raw"].to(dev), cached_visual_global=first["cached_visual_global"].to(dev),
                  cached_text_part_raw=None, cached_has_text=None)
    P["pc3_reencode_equal"] = bool(np.array_equal(o["base_indices"].cpu().numpy(), enc["base_indices"][:len(first["idx"])]))
    P["pc3_final_constraints_ok"] = bool(bio_ok(final).all()); P["pc3_raw_constraints_ok_frac"] = float(bio_ok(raw.astype(np.int64)).mean())
    # PC1: query path
    P["pc1"] = pc1_query_path(model, first, dev)
    # queries
    feats = clip_text([f"a photo of {art(n)} {n}" for n in names], dev)                                  # [80, 512]
    qraw = feats[:, None, :].expand(80, 5, 512).clone()
    qc, qk = text_codons(model, qraw)                                                                     # [80, 5, 3]
    pair_names = [(names[i], names[j]) for i in range(80) for j in range(i + 1, 80)]
    pf = clip_text([f"a photo of {art(x)} {x} and {art(y)} {y}" for x, y in pair_names], dev)
    vg = np.load(os.path.join(args.siglip2_feature_cache_dir, "visual_global.f16.npy"), mmap_mode="r")
    V = torch.from_numpy(np.asarray(vg[fr[val_idx]], dtype=np.float32)); V = V / V.norm(dim=1, keepdim=True)
    cosm = (torch.nn.functional.normalize(pf, dim=1) @ V.T).numpy()                                      # [pairs, N]
    db = {1: final[:, 3:6], 2: final[:, 6:9]}
    # PC4: planted codes
    i_a, i_b = names.index("dog"), names.index("frisbee"); rel = lab[:, i_a] & lab[:, i_b]
    planted = {1: db[1].copy(), 2: db[2].copy()}; planted[1][rel] = qc[i_a, 1]; planted[2][rel] = qc[i_b, 2]
    allc = np.array([[x, y, z] for x in range(4) for y in range(4) for z in range(4)])
    far = next((c1, c2) for c1 in allc for c2 in allc                                                      # both placements >= 1
               if TS.hamming(c1[None], qc[i_a, 1])[0] + TS.hamming(c2[None], qc[i_b, 2])[0] > 0
               and TS.hamming(c1[None], qc[i_b, 1])[0] + TS.hamming(c2[None], qc[i_a, 2])[0] > 0)
    planted[1][~rel] = far[0]; planted[2][~rel] = far[1]
    pq = TS.evaluate_pair_query(("dog", "frisbee"), {("dog", 1): qc[i_a, 1], ("dog", 2): qc[i_a, 2], ("frisbee", 1): qc[i_b, 1], ("frisbee", 2): qc[i_b, 2]},
                                planted, {"dog": lab[:, i_a], "frisbee": lab[:, i_b]})
    P["pc4_planted_R"] = pq["R_and"]; P["pc4_planted_ap"] = pq["ap"]
    ok = (P["pc1"]["codon_equal"] and P["pc1"]["index_equal"] and mism == 0 and P["pc3_reencode_equal"] and P["pc3_final_constraints_ok"]
          and pq["R_and"] > 0 and pq["ap"] == 1.0)
    # co-occurrence strata on opt_train labels only
    Lopt = Ltr[opt_idx].astype(bool); co = Lopt.T.astype(np.int64) @ Lopt.astype(np.int64)
    rows = []
    for (x, y), cs in zip(pair_names, cosm):
        i, j = names.index(x), names.index(y); c = int(co[i, j]); st = next(s for s, lo, hi in STRATA if lo <= c <= hi)
        pa, pb = lab[:, i], lab[:, j]; rel = pa & pb
        q = TS.evaluate_pair_query((x, y), {(x, 1): qc[i, 1], (x, 2): qc[i, 2], (y, 1): qc[j, 1], (y, 2): qc[j, 2]}, db, {x: pa, y: pb}, ks=KS)
        r = {"a": x, "b": y, "co_opt": c, "stratum": st, "R_and": q["R_and"], "eligible": q["eligible"], "person": "person" in (x, y)}
        if q["eligible"]:
            s_pair = TS.pair_scores({("A", 1): qc[i, 1], ("A", 2): qc[i, 2], ("B", 1): qc[j, 1], ("B", 2): qc[j, 2]}, db)
            s_a = np.minimum(TS.hamming(db[1], qc[i, 1]), TS.hamming(db[2], qc[i, 2]))
            s_b = np.minimum(TS.hamming(db[1], qc[j, 1]), TS.hamming(db[2], qc[j, 2]))
            r.update({"pair": {"ap": q["ap"], "p": q["p"], "oracle_p": q["oracle_p"], "ndcg": q["ndcg"]},
                      "a_only": metrics(s_a, rel), "b_only": metrics(s_b, rel), "chance": metrics(np.zeros(len(rel)), rel),
                      "clip": metrics(-cs, rel), "top50": topk_composition(s_pair, pa, pb, 50)})
        rows.append(r)
    out = {"seed": a.seed, "run_dir": a.run_dir, "device": dev, "n_db": int(len(val_idx)), "val_ids_sha": hashlib.sha256("\n".join(val_ids).encode()).hexdigest(),
           "missing_keys": missing, "names": names, "query_codons": qc[:, 1:3].tolist(), "query_indices": qk[:, 1:3].tolist(),
           "positive_controls": P, "positive_controls_ok": bool(ok), "pairs": (rows if ok else "withheld: a positive control failed"),
           "snapshot": WT, "templates": {"single": "a photo of {a|an} {A}", "pair_clip": "a photo of {a|an} {A} and {a|an} {B}"}}
    json.dump(out, open(a.out, "w"), default=lambda v: v.item() if hasattr(v, "item") else str(v))
    print(json.dumps({"seed": a.seed, "positive_controls": P, "ok": ok, "eligible": sum(r["eligible"] for r in rows), "pairs": len(rows)}, default=str), flush=True)
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
