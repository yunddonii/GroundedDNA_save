"""FNE-LEO prechecks P1 / P2 / P3 on one REAL batch of the dataset's CURRENT seed-42 parent (2026-11-03; decision_fne_leo_screen_20261103
clarification 2-3). CPU, no training, nothing saved except the JSON report.
  checks.py --core FNE_CORE.py --parent RUN_DIR --relation REL.npz --out OUT.json
Batch: 64 opt rows (numpy default_rng(1) permutation; offline), two training-mode forwards (aug0 / aug1, own captions) of a throw-away copy of
the parent model -> pre-VQ slot tokens; text features = outputs["text_global_feat"] (the loss's raw dynamic-tau source).
  P1  S = 0 (batch_masks patched to all-False) and rows = None: FNE loss and dL/dz equal the pinned method BITWISE.
  P2  real NONEMPTY mask: batch mask == an independent set-intersection predicate from the stored incidence; masked locations == -1e9,
      every other logit unchanged, self / positive never masked, symmetric and == S.repeat(2, 2), slot 0 untouched; per-slot loss == an
      independent logsumexp reference; nonzero loss effect (masked CE < unmasked CE on every axis with a mask); zero derivative wrt every
      excluded logit; all-negatives-removed rows give exactly 0 loss (fixture + the real code path with an all-True mask).
  P3  Subset(Rows(trainset), opt) vs Subset(trainset, opt) under the same seed: identical batches for the first 3 steps, '_row' == the
      sampled positions, identical global RNG state afterwards.
Exit 1 with "FAIL <check>: ..." lines if any check fails."""
import argparse, copy, importlib.util, json, os, sys, time

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(TD, "stageGD"), TD):
    sys.path.insert(0, p)
import numpy as np, torch                                   # noqa: E402
import torch.nn.functional as F                             # noqa: E402
import global_dna as GD                                     # noqa: E402
from loss_siglip2 import DNACodonHashLoss                   # noqa: E402

FAILS = []


def check(name, ok, msg=""):
    if not ok:
        FAILS.append(f"FAIL {name}: {msg}"); print(f"FAIL {name}: {msg}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    for k in ("--core", "--parent", "--relation", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("fne_core", a.core); C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
    rel = C.load_relation(a.relation)
    args, model, *_ = GD.build(a.parent, "cpu")
    trainset, _, _ = GD.DL.load_dataset(
        args.dataset_dir, args.dataset, setting="setting1", train_transform=GD.TR.get_transform("train"), test_transform=GD.TR.get_transform("test"),
        load_train=True, load_database=False, load_test=False, return_index=True, return_paired_aug_img=True,
        qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
    from val_split import carve_val_indices, get_train_labels
    opt, _, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
    C.STATE.update(on=True, rel=rel, rel_path=a.relation); C.bind(trainset, opt, args)
    rows = np.asarray(opt)[np.random.default_rng(1).permutation(len(opt))[:64]]
    smp = [trainset[int(r)] for r in rows]; st = lambda k: torch.stack([x[k] for x in smp])
    tp, ht = st("cached_text_part_raw"), torch.tensor([bool(x["has_text"]) for x in smp])
    kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True, cached_text_part_raw=tp, cached_has_text=ht)
    tm = copy.deepcopy(model).train()
    with torch.no_grad():
        o1 = tm(**kw, cached_visual_tokens_raw=st("cached_visual_tokens_aug0"), cached_visual_global=st("cached_visual_global_aug0"))
        o2 = tm(**kw, cached_visual_tokens_raw=st("cached_visual_tokens_aug1"), cached_visual_global=st("cached_visual_global_aug1"))
    pick = lambda o: o["cibhash_visual_tokens"] if o.get("cibhash_visual_tokens") is not None else o["semantic_visual_tokens"]
    Z1, Z2, TT = pick(o1).detach().float(), pick(o2).detach().float(), o1["text_global_feat"].detach()
    base = DNACodonHashLoss(args); fne = C.FNELoss(args)
    T = float(args.cibhash_temperature); alpha = float(args.cibhash_dynamic_tau_alpha) if args.cibhash_dynamic_tau else 0.0
    kwl = dict(temperature=T, text_part_raw=TT, dynamic_tau_alpha=alpha, dynamic_tau_skip_global=bool(args.cibhash_dynamic_tau_skip_global),
               local_target=args.cibhash_local_target, local_target_tau=float(args.cibhash_local_target_tau), axis_text=None, queue=None,
               slot_negatives=getattr(args, "cibhash_slot_negatives", "none"))
    rep = {"parent": a.parent, "relation": a.relation, "core": a.core, "rows_sha": GD.hashlib.sha256(rows.tobytes()).hexdigest()[:16]}

    def run(L, rows_or_none):
        z1, z2 = Z1.clone().requires_grad_(), Z2.clone().requires_grad_()
        if isinstance(L, C.FNELoss):
            L._fne_rows = rows_or_none
        loss, _ = L._loss_cibhash_visual_per_codebook(z1, z2, **kwl)
        loss.backward()
        if isinstance(L, C.FNELoss):
            L._fne_rows = None
        return loss.detach(), z1.grad, z2.grad

    lb, gb1, gb2 = run(base, None)
    # ---- P1 ---------------------------------------------------------------------------------------------------------------------------
    l0, g01, g02 = run(fne, None)
    check("P1 rows=None", torch.equal(lb, l0) and torch.equal(gb1, g01) and torch.equal(gb2, g02), f"{lb.item()} vs {l0.item()}")
    orig_bm = C.batch_masks
    C.batch_masks = lambda r: [np.zeros((len(r), len(r)), dtype=bool) for _ in range(4)]
    C.STATE["stats"] = {}; C.STATE["epoch"] = "p1"
    lz, gz1, gz2 = run(fne, rows)
    check("P1 S=0 bitwise", torch.equal(lb, lz) and torch.equal(gb1, gz1) and torch.equal(gb2, gz2), f"{lb.item()} vs {lz.item()}")
    C.batch_masks = orig_bm
    # ---- P2 ---------------------------------------------------------------------------------------------------------------------------
    t0 = time.time(); masks = C.batch_masks(rows); rep["batch_masks_ms"] = 1000 * (time.time() - t0)
    o = C.STATE["pos2opt"][rows]; img = rel["img"][o]
    for m, (indptr, indices, valid) in enumerate(rel["axes"]):
        ws = [set(indices[indptr[x]:indptr[x + 1]].tolist()) for x in o]
        ref = np.array([[i != j and img[i] != img[j] and bool(valid[o[i]]) and bool(valid[o[j]]) and bool(ws[i] & ws[j]) for j in range(64)] for i in range(64)])
        check(f"P2 predicate axis {m + 1}", np.array_equal(ref, masks[m]), f"{int((ref != masks[m]).sum())} entries differ")
    nz = [int(S.sum()) for S in masks]; rep["mask_pairs_per_axis"] = nz
    check("P2 nonempty", sum(nz) > 0 and all(n > 0 for n in nz), f"pairs per axis {nz}")
    C.STATE["capture"] = []; C.STATE["stats"] = {}; C.STATE["epoch"] = "p2"
    lf, gf1, gf2 = run(fne, rows); cap = C.STATE["capture"]; C.STATE["capture"] = None
    check("P2 capture", len(cap) == 5 and [c["m"] for c in cap] == [0, 1, 2, 3, 4], str([c["m"] for c in cap]))
    N = 128; B = 64; pos = torch.cat([torch.arange(B, N), torch.arange(0, B)]); per = []
    for c in cap:
        pre, post = c["pre"], c["post"]
        if c["m"] == 0:
            check("P2 global untouched", torch.equal(pre, post)); per.append(F.cross_entropy(post, pos)); continue
        S2 = c["S2"]; S = torch.from_numpy(masks[c["m"] - 1])
        check(f"P2 two-view expansion m{c['m']}", torch.equal(S2, S.repeat(2, 2)))
        check(f"P2 symmetric m{c['m']}", torch.equal(S2, S2.T))
        check(f"P2 self/positive protected m{c['m']}", not bool(S2.diagonal().any()) and not bool(S2[torch.arange(N), pos].any()))
        check(f"P2 excluded == -1e9 m{c['m']}", bool((post[S2] == C.NEG).all()), "")
        check(f"P2 retained unchanged m{c['m']}", torch.equal(post[~S2], pre[~S2]))
        keep = ~S2 & ~torch.eye(N, dtype=torch.bool)
        refl = torch.stack([-pre[r, pos[r]] + torch.logsumexp(pre[r][keep[r]].double(), 0).float() for r in range(N)]).mean()
        ce = F.cross_entropy(post, pos); per.append(ce)
        check(f"P2 reference loss m{c['m']}", abs(ce.item() - refl.item()) < 1e-5, f"{ce.item()} vs ref {refl.item()}")
        if S.any():
            check(f"P2 loss effect m{c['m']}", ce.item() < F.cross_entropy(pre, pos).item(), f"masked {ce.item()} unmasked {F.cross_entropy(pre, pos).item()}")
        x = pre.clone().requires_grad_(); F.cross_entropy(x.masked_fill(S2, C.NEG), pos).backward()
        check(f"P2 zero derivative at excluded m{c['m']}", bool((x.grad[S2] == 0).all()))
    tot = torch.stack(per).mean() if getattr(fne, "cibhash_ntxent_slot_norm", "computed") != "all" else torch.stack(per).sum() / 5.0
    check("P2 total == slot mean", abs(tot.item() - lf.item()) < 1e-6, f"{tot.item()} vs {lf.item()}")
    check("P2 total differs from CURRENT", abs(lf.item() - lb.item()) > 1e-6, f"{lf.item()} vs {lb.item()}")
    check("P2 gradients finite / nonzero", bool(torch.isfinite(gf1).all() and gf1.abs().sum() > 0))
    pre1 = cap[1]["pre"]; Sall = ~torch.eye(B, dtype=torch.bool); S2a = Sall.repeat(2, 2)
    check("P2 fixture all-negatives-removed", torch.equal(F.cross_entropy(pre1.masked_fill(S2a, C.NEG), pos, reduction="none"), torch.zeros(N)))
    C.batch_masks = lambda r: [~np.eye(len(r), dtype=bool) for _ in range(4)]
    C.STATE["stats"] = {}; C.STATE["epoch"] = "allmasked"
    la, _, _ = run(fne, rows); C.batch_masks = orig_bm
    st_ = C.STATE["stats"]["allmasked"]
    check("P2 real path all-masked", all(st_[str(m)]["all_masked_anchors"] == N and st_[str(m)]["loss_masked_sum"] == 0.0 for m in range(1, 5)),
          json.dumps({m: (v["all_masked_anchors"], v["loss_masked_sum"]) for m, v in st_.items()}))
    check("P2 real path all-masked total == slot0 / 5", abs(la.item() - per[0].item() / 5.0) < 1e-6, f"{la.item()} vs {per[0].item() / 5}")
    rep["loss"] = {"current": lb.item(), "fne": lf.item(), "per_slot_fne": [p.item() for p in per]}
    # ---- P3 ---------------------------------------------------------------------------------------------------------------------------
    from torch.utils.data import Subset, DataLoader

    def batches(ds):
        torch.manual_seed(42); L = DataLoader(Subset(ds, np.asarray(opt).tolist()), batch_size=64, shuffle=True, num_workers=0, drop_last=True)
        out = []
        for k, b in enumerate(L):
            out.append(b)
            if k == 2:
                break
        return out, torch.get_rng_state()

    bw, sw = batches(C.Rows(trainset)); bo, so = batches(trainset)
    same = all(set(x.keys()) - {"_row"} == set(y.keys()) and all((torch.equal(x[k], y[k]) if torch.is_tensor(x[k]) else x[k] == y[k]) for k in y) for x, y in zip(bw, bo))
    check("P3 identical batches", same and len(bw) == 3)
    check("P3 RNG state", torch.equal(sw, so))
    r0 = bw[0]["_row"].numpy(); probe = trainset[int(r0[5])]
    check("P3 _row maps to the sample", torch.equal(probe["cached_visual_global"], bw[0]["cached_visual_global"][5]))
    rep["p3_first_batch_masked_share"] = [float(S.sum() / (64 * 63)) for S in C.batch_masks(r0)]
    rep["fails"] = FAILS
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "fails"}), flush=True)
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL(S)", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
