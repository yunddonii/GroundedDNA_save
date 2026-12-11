"""Stage DA: put the new training-free references (out/ref_*.json) beside the stored code-side readings. Reads only; writes SUMMARY_REF_LADDER.md."""
import glob, json, os, numpy as np
TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); J = lambda p: json.load(open(os.path.join(TD, p)))
DS = {"coco": dict(ref="coco", cur="coco_T10W15", off="stageRA/ctlw/out/decoding/coco_OFFW15_s4?.json", g="coco_base"),
      "nus": dict(ref="nus", cur="nus_base", off="stageV6/v6f_nus/decoding/*S2cK64G0OFF_N9_s4?__e009.json", g="nus_base"),
      "flickr25k": dict(ref="flickr25k", cur="flickr25k_base", off="stageV6/v6f_flickr25k/decoding/*OFF_N9_s4?__e009.json", g="flickr25k_base")}
f3 = lambda x: "—" if x is None else f"{x:.3f}"
out = ["# Stage DA — reference ladder for the decoding AP (validation rows; descriptive, no test)", "",
       "New rows (seed-free or one k-means seed, `stageDA/ref_ladder.py`, pre-note `PRENOTE_REF_LADDER.md`): prior, random, CLIP k-means, CLIP semantic, CLIP probe, label oracle.",
       "Stored rows: shuffled floor / other-slot / own-slot codon / own-slot codeword of CURRENT (seeds 42-44 mean, `stageV7/out_v4/CURRENT/decoding`);",
       "text-OFF own-slot codon (3 seeds; COCO = OFF at W .15, NUS / Flickr = the matched OFF of the v6 captions); G5 P2 and G1 OWN (v6 base, seeds 42-44; on COCO the v6 base, not T10W15).", ""]
agg = {}
for ds, c in DS.items():
    R = J(f"stageDA/out/ref_{c['ref']}.json"); axes = list(R["axes"])
    cur = [J(p[len(TD) + 1:]) for p in sorted(glob.glob(os.path.join(TD, f"stageV7/out_v4/CURRENT/decoding/{c['cur']}_s4?.json")))]
    off = [J(p[len(TD) + 1:]) for p in sorted(glob.glob(os.path.join(TD, c["off"])))]
    assert len(cur) == 3, (ds, len(cur))
    for o in off:
        assert o["text_supervision_disabled"] is True and o["vocab_sizes"] == cur[0]["vocab_sizes"] and o["caption_sha256"] == cur[0]["caption_sha256"], (ds, o["result_dir"])
    def m(runs, lev, fn):
        return None if not runs else np.mean([fn(np.array(r[lev]["D_slot_by_axis"]), np.array(r[lev]["D_shuffled"])) for r in runs], 0)
    own = lambda D, S: np.diag(D); oth = lambda D, S: (D.sum(0) - np.diag(D)) / 3; shf = lambda D, S: np.diag(S)
    g5 = [J(p[len(TD) + 1:]) for p in sorted(glob.glob(os.path.join(TD, f"stageRA/g5/{c['g']}_s4?.json")))]
    g1 = [J(p[len(TD) + 1:]) for p in sorted(glob.glob(os.path.join(TD, f"stageRA/g1/{c['g']}_s4?.json")))]
    rows = [("prior (no image information)", [R["axes"][a]["R0_prior"]["AP"] for a in axes]),
            ("random 64-state code (control)", [R["axes"][a]["Rr_random"]["AP"] for a in axes]),
            ("CURRENT, codes shuffled across images (stored floor)", m(cur, "codon", shf)),
            ("frozen CLIP global, k-means 64 (no text, no training)", [R["axes"][a]["Rc_clip_kmeans"]["AP"] for a in axes]),
            (f"text-OFF model, own-slot codon (n={len(off)})", m(off, "codon", own)),
            ("CURRENT, other slots' codon (mean of 3)", m(cur, "codon", oth)),
            ("**CURRENT, own-slot codon**", m(cur, "codon", own)),
            ("CURRENT, own-slot codeword", m(cur, "codeword", own)),
            (f"slot token, k-means 64 on caption-word scores (G5 P2, n={len(g5)})", None if not g5 else np.mean([[g["axes"][a]["P2_kmeans_wordscores"]["AP"] for a in axes] for g in g5], 0)),
            ("frozen CLIP global, k-means 64 on caption-word scores", [R["axes"][a]["Rs_clip_semantic"]["AP"] for a in axes]),
            (f"slot token, linear probe (G1 OWN, n={len(g1)})", None if not g1 else np.mean([[g["axes"][a]["OWN"] for a in axes] for g in g1], 0)),
            ("frozen CLIP global, linear probe", [R["axes"][a]["Rp_clip_probe"]["AP"] for a in axes]),
            ("label oracle, 64 cells (uses held-out labels)", [R["axes"][a]["Ro_label_oracle"]["AP"] for a in axes])]
    out += [f"## {ds} (n_train {R['n_train']}, n_heldout {R['n_heldout']}; axes {' / '.join(a[2:] for a in axes)})", "",
            "| reading | " + " | ".join(a[2:] for a in axes) + " | mean |", "|---|" + "---|" * (len(axes) + 1)]
    for nm, v in rows:
        out.append(f"| {nm} | " + (" | ".join(f3(x) for x in v) + f" | {f3(float(np.mean(v)))} |" if v is not None else " | ".join("—" for _ in axes) + " | — |"))
    d = dict(rows); P, O, C = np.array(d["prior (no image information)"]), np.array(d["label oracle, 64 cells (uses held-out labels)"]), d["**CURRENT, own-slot codon**"]
    F = d[f"text-OFF model, own-slot codon (n={len(off)})"]; S = np.array(d["frozen CLIP global, k-means 64 on caption-word scores"]); Kc = np.array(d["frozen CLIP global, k-means 64 (no text, no training)"])
    pos = lambda x: (np.array(x) - P) / (O - P)
    out += ["", "| position in the prior → oracle span | " + " | ".join(a[2:] for a in axes) + " | mean |", "|---|" + "---|" * (len(axes) + 1)]
    for nm, v in (("CLIP k-means", Kc), ("text-OFF", F), ("CURRENT own-slot codon", C), ("CLIP semantic 64", S)):
        if v is not None:
            out.append(f"| {nm} | " + " | ".join(f"{x:.2f}" for x in pos(v)) + f" | {pos(v).mean():.2f} |")
    out += ["", "| difference | " + " | ".join(a[2:] for a in axes) + " | mean |", "|---|" + "---|" * (len(axes) + 1)]
    for nm, v in (("CURRENT − text-OFF", None if F is None else C - F), ("CURRENT − CLIP k-means", C - Kc), ("CLIP semantic 64 − CURRENT", S - C), ("oracle − CURRENT", O - C)):
        if v is not None:
            out.append(f"| {nm} | " + " | ".join(f"{x:+.3f}" for x in v) + f" | {np.mean(v):+.3f} |")
    out += ["", "valid-query share (held-out images with ≥ 1 vocabulary word on the axis): " + " / ".join(f"{R['axes'][a]['valid_query_share']:.2f}" for a in axes)
            + "; words per valid image: " + " / ".join(f"{R['axes'][a]['words_per_valid_image']:.2f}" for a in axes) + "; vocabulary: " + " / ".join(str(R['axes'][a]['vocab']) for a in axes), ""]
    agg[ds] = {"n_off": len(off), "n_g5": len(g5), "n_g1": len(g1)}
out += ["## Scope and limits (2026-11-24; includes the supervision's five notes on this diagnostic)", "",
        "- CPU diagnostic with no GroundedDNA retraining and no model forward. It is not training-free in the plain sense: the scaler, k-means, ridge and the lookup table are fitted on opt_train rows, and the CLIP-semantic and CLIP-probe rows use the caption words as labels. They are references, not unsupervised baselines of the model's own training regime.",
        "- The label oracle picks its cells from the held-out images' true words. k-means does not maximise the decoding AP, so the oracle is a reference construction, not a proven upper bound of a 64-state code; the prior → oracle span is a reference span, not the metric's full range, and a position in it is not a statement of how much room is left.",
        "- A low CLIP-probe value means this ridge probe on the global feature extracts little; probe capacity, regularisation, sample size, pseudo-labels and the global / patch difference remain. It is not evidence that the backbone lacks the information.",
        "- CLIP semantic ≥ CURRENT means this 64-state construction from the frozen global feature and caption supervision reaches that AP. It weakens a claim that the backbone makes the level impossible; it does not identify CURRENT's bottleneck.",
        "- Parity with the stored CURRENT decoding files was checked on n_train, n_heldout, the axis list, vocabulary sizes and the first 15 vocabulary words per axis (same loader, same scorer functions, PYTHONHASHSEED 0). Row-by-row identity and the full vocabulary / label matrices were not compared.",
        "- The CLIP k-means row is one image-level code read on every axis. It cannot be a four-slot retrieval code and says nothing about mAP@R, collisions, E1 / precision or Slot Specificity.",
        "- One k-means seed; validation rows; caption words are VLM pseudo-labels; descriptive, no test, no verdict.", ""]
open(os.path.join(TD, "stageDA/SUMMARY_REF_LADDER.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out)); print(agg)
