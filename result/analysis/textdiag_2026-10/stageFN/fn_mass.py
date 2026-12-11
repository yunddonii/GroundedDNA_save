"""Offline false-negative diagnostic (2026-11-03; directive_independent_attention_20261103 section 7 + decision_ia_tau_launch_20261103). No
training. Run through ia_entry.py (--ia 0 for a CURRENT parent, --ia 1 for an IA run):
  ia_entry.py --ia 0|1 -- stageFN/fn_mass.py --result_dir EPOCH_DIR --ids_json RCP.json --axes v6o|v6c --out OUT.json
Rows (fixed before reading): opt_train half A of the RC-P split, permuted with numpy default_rng(0), first 1024 = 16 batches of 64.
Per batch: two TRAINING-mode forwards (aug0 / aug1, the run's own caption inputs, exactly as the trainer feeds view 2), no gradient, on a
throw-away model copy (training-mode quantizer buffers move; nothing is saved). The per-slot instance NT-Xent of the loss
(cibhash, source visual_token): 2B x 2B cosine of the pre-VQ slot tokens / tau_ij, tau_ij = T (1 + alpha cos(t_i^m, t_j^m)) on the raw
slot captions (T, alpha from args.txt); also the static tau = T for comparison. For anchor i on local axis m:
  same-element negatives = the other images' views whose axis-m caption shares >= 1 element word with image i's (the a3_v2 rules of the
  axes: v6o COCO / v6c NUS-Flickr; words used by > 20 % of the 1024 rows do not define a pair), training-row captions only;
  coverage = share of anchors with a non-empty element set; count share = same-element negatives / all negatives;
  mass share = their softmax mass / all negative mass (mean over covered anchors); ratio = mass share / count share (> 1: harder negatives).
Codon sharing on the same rows (deployment forward, clean view, final BIOG): P(same local codon | same element) and | no shared element.
Limits: elements come from the same pseudo-caption generator used for training (caption-supervised; not independent verification);
a low average does not rule out a problem on specific semantic pairs."""
import argparse, copy, json, os, sys

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(TD, "stageGD"), os.path.join(TD, "stageS2"), TD):
    sys.path.insert(0, p)
import numpy as np, torch                                   # noqa: E402
import torch.nn.functional as F                             # noqa: E402
import global_dna as GD                                     # noqa: E402
import a3_v2 as A3                                          # noqa: E402


def element_rules(axes, ref_dir):
    if axes == "v6c":
        import a3_v2_s2c as C
        slots = ["C_primary_object", "C_condition", "C_action", "C_scene_type"]
        kind = {"C_primary_object": "noun", "C_condition": "cond", "C_action": "cond", "C_scene_type": "noun"}
        return slots, kind, C.elements_s2c
    import a3_v2_v6o as V
    m = json.load(open(os.path.join(ref_dir, "SLOT_MAP.json")))["slots"][:5]
    slots = m[1:]; kind = {"C_primary_object": "noun", m[2]: "list", "C_action": "cond", "C_scene_type": "noun"}
    return slots, kind, V.elements_v6o


def main():
    ap = argparse.ArgumentParser()
    for k in ("--result_dir", "--ids_json", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--axes", required=True, choices=["v6o", "v6c"]); ap.add_argument("--max_df", type=float, default=0.20); a = ap.parse_args()
    torch.set_grad_enabled(False)
    args, model, *_ = GD.build(a.result_dir, "cpu")
    trainset, opt, A_, B_, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    rows = rowsA[np.random.default_rng(0).permutation(len(rowsA))[:1024]]
    cache = args.siglip2_feature_cache_dir; image_ids = json.load(open(os.path.join(cache, "image_ids.json")))
    fr = np.asarray(trainset._feat_cache_rows); iid = [str(image_ids[int(fr[int(r)])]) for r in rows]
    caps = {}
    for line in open(args.qwen_text_cache_path):
        x = json.loads(line); caps[str(x["image_id"])] = x.get("descriptions") or x.get("codebook_texts") or {}
    slots, kind, elem = element_rules(a.axes, cache)
    E = {ax: [elem((caps.get(i) or {}).get(ax, ""), kind[ax]) for i in iid] for ax in slots}
    for ax in slots:                                                                  # a3_v2 max_df filter over these rows
        cnt = {}
        for s in E[ax]:
            for w in s:
                cnt[w] = cnt.get(w, 0) + 1
        ok = set(w for w, c in cnt.items() if c / len(rows) <= a.max_df); E[ax] = [s & ok for s in E[ax]]
    T = float(getattr(args, "cibhash_temperature", 0.3)); alpha = min(float(getattr(args, "cibhash_dynamic_tau_alpha", 0.0)), 0.999)
    dyn = bool(getattr(args, "cibhash_dynamic_tau", False)) and alpha > 0
    tm = copy.deepcopy(model).train()
    acc = {ax: {k: [] for k in ("cover", "count", "count_cond", "mass_dyn", "mass_static", "mass_dyn_cond", "mass_static_cond", "ppos_dyn")} for ax in slots}
    cw_rows, codon_rows = [], []
    for b0 in range(0, len(rows), 64):
        smp = [trainset[int(r)] for r in rows[b0:b0 + 64]]; B = len(smp)
        st = lambda k: torch.stack([x[k] for x in smp])
        tp, ht = st("cached_text_part_raw"), torch.tensor([bool(x["has_text"]) for x in smp])
        kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_text_part_raw=tp, cached_has_text=ht)
        o1 = tm(**kw, cached_visual_tokens_raw=st("cached_visual_tokens_aug0"), cached_visual_global=st("cached_visual_global_aug0"))
        o2 = tm(**kw, cached_visual_tokens_raw=st("cached_visual_tokens_aug1"), cached_visual_global=st("cached_visual_global_aug1"))
        z1 = o1.get("cibhash_visual_tokens"); z1 = o1["semantic_visual_tokens"] if z1 is None else z1
        z2 = o2.get("cibhash_visual_tokens"); z2 = o2["semantic_visual_tokens"] if z2 is None else z2
        od = GD.fwd(model, st("cached_visual_tokens_raw"), st("cached_visual_global"))
        cw_rows.append(od["codebook_indices"].numpy()); codon_rows.append(GD.batch_global_first(od["base_indices"].numpy().astype(np.int8)).astype(np.int64))
        idx = np.arange(b0, b0 + B)
        for m, ax in enumerate(slots, start=1):
            z = F.normalize(torch.cat([z1[:, m], z2[:, m]]).float(), dim=-1); sim = z @ z.T
            tn = F.normalize(tp[:, m].float(), dim=-1); ctt = (tn @ tn.T).clamp(-1, 1).repeat(2, 2)
            se = torch.tensor([[len(E[ax][i] & E[ax][j]) > 0 for j in idx] for i in idx]).repeat(2, 2)
            N = 2 * B; eye = torch.eye(N, dtype=torch.bool); pos = torch.cat([torch.arange(B, N), torch.arange(0, B)])
            posm = torch.zeros(N, N, dtype=torch.bool); posm[torch.arange(N), pos] = True
            img = torch.arange(N) % B; same_img = img[:, None] == img[None, :]
            neg = ~eye & ~same_img; se = se & neg
            cov = torch.tensor([len(E[ax][int(i)]) > 0 for i in idx]).repeat(2)
            for name, tau in (("dyn", T * (1 + alpha * ctt).clamp_min(1e-4) if dyn else torch.full((N, N), T)), ("static", torch.full((N, N), T))):
                p = (sim / tau).masked_fill(eye, -1e9).softmax(-1)
                nm = (p * neg).sum(-1); sm = (p * se).sum(-1); share = sm / nm.clamp_min(1e-12)
                cond = cov & (se.sum(-1) > 0)
                acc[ax][f"mass_{name}"] += share[cov].tolist()                   # matched population: every covered anchor (0 included)
                acc[ax][f"mass_{name}_cond"] += share[cond].tolist()             # separately matched conditioned population
                if name == "dyn":
                    acc[ax]["ppos_dyn"] += p[torch.arange(N), pos].tolist()
            cs = se.sum(-1).float() / neg.sum(-1).float()
            acc[ax]["cover"] += cov.float().tolist(); acc[ax]["count"] += cs[cov].tolist(); acc[ax]["count_cond"] += cs[cov & (se.sum(-1) > 0)].tolist()
    cw, cd = np.concatenate(cw_rows), np.concatenate(codon_rows); n = len(rows); iu = np.triu(np.ones((n, n), dtype=bool), 1)
    rep = {"result_dir": a.result_dir, "ids": ids, "rows_rule": "half A, default_rng(0) permutation, first 1024 (16 x 64)", "T": T, "alpha": alpha,
           "dynamic_tau": dyn, "axes": {}}
    for m, ax in enumerate(slots, start=1):
        sel = np.array([[len(E[ax][i] & E[ax][j]) > 0 for j in range(n)] for i in range(n)]) & iu
        none = np.array([[len(E[ax][i]) > 0 and len(E[ax][j]) > 0 and not (E[ax][i] & E[ax][j]) for j in range(n)] for i in range(n)]) & iu
        same_codon = (cd[:, 3 * m:3 * m + 3][:, None, :] == cd[:, 3 * m:3 * m + 3][None, :, :]).all(-1)
        same_cw = cw[:, m][:, None] == cw[:, m][None, :]
        r = acc[ax]; mean = lambda k: float(np.mean(r[k])) if r[k] else None
        cnt, md, cc, mc = mean("count"), mean("mass_dyn"), mean("count_cond"), mean("mass_dyn_cond")
        rep["axes"][ax] = {"coverage_anchor_views": float(np.mean(r["cover"])), "anchor_views_total": len(r["cover"]), "images_total": len(r["cover"]) // 2,
                           "covered_anchor_views": len(r["count"]), "covered_anchor_views_with_same_element_negative": len(r["count_cond"]),
                           "same_element_negative_count_share": cnt, "same_element_negative_mass_share_dyn_tau": md,
                           "same_element_negative_mass_share_static_tau": mean("mass_static"),
                           "mass_over_count_ratio_dyn": (md / cnt) if md is not None and cnt else None,
                           "conditioned_count_share": cc, "conditioned_mass_share_dyn_tau": mc,
                           "conditioned_mass_over_count_ratio_dyn": (mc / cc) if mc is not None and cc else None,
                           "positive_prob_mean_dyn": float(np.mean(r["ppos_dyn"])),
                           "pairs_same_element": int(sel.sum()), "pairs_no_shared_element": int(none.sum()),
                           "P_same_codon_given_same_element": float(same_codon[sel].mean()) if sel.any() else None,
                           "P_same_codon_given_no_shared_element": float(same_codon[none].mean()) if none.any() else None,
                           "P_same_codeword_given_same_element": float(same_cw[sel].mean()) if sel.any() else None,
                           "P_same_codeword_given_no_shared_element": float(same_cw[none].mean()) if none.any() else None}
    json.dump(rep, open(a.out, "w"), indent=1)
    print("[fn_mass]", json.dumps({ax: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()} for ax, d in rep["axes"].items()}), flush=True)


if __name__ == "__main__":
    main()
