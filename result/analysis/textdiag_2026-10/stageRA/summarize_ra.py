"""Router analysis summary (2026-10-22): seed means (SD) of router_probe.py / router_grad.py outputs in out/ -> SUMMARY_RA.md, summary_ra.json.
Descriptive, n = 3 seeds, no test."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(HERE, "out")
DS = [("nus", "NUS N9"), ("flickr", "Flickr N9"), ("coco", "COCO N44")]
SEEDS = (42, 43, 44)


def jl(n):
    p = os.path.join(O, n + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def ms(v, d=3):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "—"
    return f"{np.mean(v):.{d}f}" + (f" ({np.std(v, ddof=1):.{d}f})" if len(v) > 1 else "")


def g(d, *ks):
    for k in ks:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def main():
    S = {}; L = ["# Router analysis — do the slots read only a few similar patches? (2026-10-22)", "",
                 "Held-out rows (train_all − opt_train), 1,000 per run (COCO: the 1,000 held-out rows with GT maps); final checkpoints of the "
                 "adopted v6 recipe (NUS/Flickr V6fK64apG0PS N9, COCO V6c1fK64apG0PS N44) and the matched text-OFF runs; seeds 42–44, mean (SD over "
                 "seeds). Modes: T = caption-anchor routing (what the losses saw in training), D = deployment (student router; OFF = codebook mean), "
                 "C = the same checkpoint with the student removed (codebook-mean anchors). Descriptive, no test.", ""]
    rowsdef = [("patch mass spread exp(H(a))/196 (1 = all patches equal)", ("eff_patch_frac", "mean")),
               ("mass in the 39 heaviest patches (uniform .199)", ("top20_mass", "mean")),
               ("slots per patch after the mask (of 4)", ("k_mean", "mean")), ("patches routed to one slot", ("k1_frac", "mean")),
               ("slot overlap, histogram intersection (1 = same patches)", ("HI_pairs_mean", "mean")),
               ("slot overlap, cos of weight maps", ("cos_w_pairs_mean", "mean")),
               ("slot-token cosine z_m (pre-VQ)", ("slot_token_cos", "mean")),
               ("  same patches, random equal split", ("partition_random_cos", "mean")),
               ("  same patches, 2x2 quadrants", ("partition_quadrant_cos", "mean")),
               ("  same patches, k-means (k=4)", ("partition_kmeans_cos", "mean")),
               ("patch-patch cos within slot (argmax)", ("within_slot_cos", "mean")), ("patch-patch cos across slots", ("across_slot_cos", "mean")),
               ("  k-means within / across", ("within_kmeans_cos", "mean")), ("  ", ("across_kmeans_cos", "mean")),
               ("slot centroid distance (grid units)", ("centroid_dist", "mean")),
               ("patch homogeneity, raw CLIP", ("homog_raw", "mean")), ("patch homogeneity, after visual adapter", ("homog_adapted", "mean"))]
    for ds, lab in DS:
        on = {s: jl(f"{ds}_on_s{s}") for s in SEEDS}; off = {s: jl(f"{ds}_off_s{s}") for s in SEEDS}; e4 = {s: jl(f"{ds}_on_e004_s{s}") for s in SEEDS}
        S[ds] = {"on": on, "off": off, "e004": e4}
        cols = [("T", on, "T"), ("D (student)", on, "D"), ("C (cb mean)", on, "C"), ("OFF D", off, "D")]
        L += [f"## {lab}: patch selection, slot overlap, feature geometry", "", "| reading | " + " | ".join(c[0] for c in cols) + " |",
              "|---|" + "---|" * len(cols)]
        for name, path in rowsdef:
            L.append(f"| {name} | " + " | ".join(ms([g(R[s], "modes", m, *path) for s in SEEDS if R[s]]) for _, R, m in cols) + " |")
        L.append("| per-slot weight spread exp(H(w_m))/196, slots 1–4 | " + " | ".join(
            " / ".join(f"{np.mean([R[s]['modes'][m]['eff_frac_per_slot'][k] for s in SEEDS if R[s]]):.2f}" for k in range(4)) for _, R, m in cols) + " |")
        L.append("| slot mass share, slots 1–4 | " + " | ".join(
            " / ".join(f"{np.mean([R[s]['modes'][m]['slot_mass_per_slot'][k] for s in SEEDS if R[s]]):.2f}" for k in range(4)) for _, R, m in cols) + " |")
        ini = on[42]["modes"].get("INIT") if on[42] else None
        if ini:
            L.append(f"| untrained model (s42): homogeneity raw / adapted, k-means / random split cos | {ini['homog_raw']['mean']:.3f} / "
                     f"{ini['homog_adapted']['mean']:.3f}, {ini['partition_kmeans_cos']['mean']:.3f} / {ini['partition_random_cos']['mean']:.3f} | | | |")
        L.append("")
        if ds == "coco":
            L += ["### COCO GT maps: mass ratio on the target per slot (chance 1; slot 1 primary / 2 other object / 3 action / 4 scene)", "",
                  "| target | mode | slot 1 | slot 2 | slot 3 | slot 4 | all patches (patch mass) | n |", "|---|---|---|---|---|---|---|---|"]
            for t in ("primary", "other", "fg"):
                for cname, R, m in cols:
                    ps = [g(R[s], "modes", m, f"mass_ratio_{t}") for s in SEEDS if R[s]]
                    ps = [p for p in ps if p]
                    if not ps:
                        continue
                    L.append(f"| {t} | {cname} | " + " | ".join(ms([p["per_slot"][k]["mean"] for p in ps], 2) for k in range(4))
                             + f" | {ms([p['patch_mass']['mean'] for p in ps], 2)} | {ps[0]['n']} |")
            L.append("")
        L += [f"### {lab}: epoch 4 vs final (seed mean)", "", "| mode | reading | e004 | final |", "|---|---|---|---|"]
        for m in ("T", "D"):
            for name, path in (("slot overlap HI", ("HI_pairs_mean", "mean")), ("slot-token cos", ("slot_token_cos", "mean")),
                               ("slots per patch", ("k_mean", "mean")), ("homogeneity adapted", ("homog_adapted", "mean"))):
                L.append(f"| {m} | {name} | {ms([g(e4[s], 'modes', m, *path) for s in SEEDS if e4[s]])} | {ms([g(on[s], 'modes', m, *path) for s in SEEDS if on[s]])} |")
        L.append("")
    # gradients
    L += ["## Gradients of each loss term on the routing plan P and the adapted patches V (training forward, caption routing, both views)", "",
          "share = norm of (λ x term) gradient / sum over terms; common = M‖mean_m d_m‖² / Σ_m‖d_m‖² of the desired mass maps d_m = −∂L/∂P[:, m] "
          "centred over patches (1 = all slots pushed toward the same patches, ≈ .25 = unrelated, < .25 = pushed apart). 10 batches x 64 held-out rows.", ""]
    TERMS = ["loss_cibhash_ntxent", "TEXT_SUM", "loss_text_hash_ntxent_add", "loss_text_code_kl", "loss_xmodal_commit", "loss_wasserstein", "loss_dna",
             "loss_vq", "loss_codon_joint"]
    for ds, lab in DS:
        for ep, tag in (("final", ""), ("e004", "_e004")):
            G = {s: jl(f"grad_{ds}{tag}_s{s}") for s in SEEDS}; S.setdefault(ds, {})[f"grad_{ep}"] = G
            if not any(G.values()):
                continue
            L += [f"### {lab}, {ep} (sum-check rel. error {ms([G[s]['sum_check_rel_error'] for s in SEEDS if G[s]], 6)}; cos(cibhash, text) on P "
                  f"{ms([g(G[s], 'cos', 'cos_cib_text_P') for s in SEEDS if G[s]])}, on V {ms([g(G[s], 'cos', 'cos_cib_text_V') for s in SEEDS if G[s]])})", ""]
            hdr = "| term | share P | share V | common |" + (" r primary s1 / s2 / s3 / s4 | r other s2 | r primary common | r ‖∂V‖ primary |" if ds == "coco" else "")
            L += [hdr, "|---|---|---|---|" + ("---|---|---|---|" if ds == "coco" else "")]
            for t in TERMS:
                es = [g(G[s], "terms", t) for s in SEEDS if G[s]]; es = [e for e in es if e]
                if not es:
                    continue
                row = f"| {t.replace('loss_', '')} | {ms([e['shareP'] for e in es])} | {ms([e['shareV'] for e in es])} | {ms([e.get('common_frac') for e in es])} |"
                if ds == "coco":
                    row += " " + " / ".join(ms([e.get(f"r_primary_slot{k}") for e in es]) for k in range(1, 5)) + f" | {ms([e.get('r_other_slot2') for e in es])} | " \
                           f"{ms([e.get('r_primary_common') for e in es])} | {ms([e.get('r_patchgrad_primary') for e in es])} |"
                L.append(row)
            L.append("")
    open(os.path.join(HERE, "SUMMARY_RA.md"), "w").write("\n".join(L) + "\n")
    json.dump(S, open(os.path.join(HERE, "summary_ra.json"), "w"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    main()
