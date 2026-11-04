"""Build stageFNE/overlay/train_siglip2.py = the pinned worktree train_siglip2.py + 5 exact-match hunks gated by fne_core.STATE["on"]
(2026-11-03; decision_fne_leo_screen_20261103). With the gate off every hunk is the original code path.
  H0 import fne_core; H1 the train DataLoader dataset -> Subset(Rows(trainset), opt) when on (same sampler / shuffle / RNG);
  H2 bind the frozen relation right after the runtime-row assertion (opt rows / image ids / caption file pinned);
  H3 before the criterion call: hand the batch's trainset positions to fne_core in TRAINING calls when on (KeyError if missing);
  H4 the criterion is fne_core.FNELoss(args) (a DNACodonHashLoss subclass) when on. Each anchor must occur exactly once."""
import hashlib, os

WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(WT, "train_siglip2.py"); OUT = os.path.join(HERE, "overlay", "train_siglip2.py")
BASE_SHA = "1f6bb1a02d432bb78a9615d4fd1c6ecdec26b47982bf168f8f7de8c33610bb7c"
H = [
    ("from loss_siglip2  import DNACodonHashLoss\n",
     "from loss_siglip2  import DNACodonHashLoss\nimport fne_core as _FNE   # (2026-11-03, FNE overlay) gate: _FNE.STATE['on']\n"),
    ("        train_loader = torch.utils.data.DataLoader(\n            dataset=Subset(trainset, _opt_idx.tolist()), batch_size=args.batch_size,\n"
     "            shuffle=True, num_workers=args.num_workers, drop_last=True,\n        )\n",
     "        train_loader = torch.utils.data.DataLoader(   # (FNE) Rows attaches the trainset position only; same sampler\n"
     "            dataset=Subset(_FNE.Rows(trainset) if _FNE.STATE['on'] else trainset, _opt_idx.tolist()), batch_size=args.batch_size,\n"
     "            shuffle=True, num_workers=args.num_workers, drop_last=True,\n        )\n"),
    ("        _assert_phase3_runtime_rows(args, trainset, _opt_idx, _val_idx)\n",
     "        _assert_phase3_runtime_rows(args, trainset, _opt_idx, _val_idx)\n"
     "        if _FNE.STATE['on']:   # (FNE) pin the frozen relation to these rows\n"
     "            _FNE.bind(trainset, _opt_idx, args)\n"),
    ("            loss_dict = criterion(\n                outputs=out,\n",
     "            _FNE.STATE['rows'] = (batch['_row'] if train else None) if _FNE.STATE['on'] else None   # (FNE)\n"
     "            loss_dict = criterion(\n                outputs=out,\n"),
    ("    criterion = DNACodonHashLoss(args).to(args.device)\n",
     "    criterion = (_FNE.FNELoss(args) if _FNE.STATE['on'] else DNACodonHashLoss(args)).to(args.device)   # (FNE)\n"),
]


def main():
    src = open(BASE).read()
    assert hashlib.sha256(src.encode()).hexdigest() == BASE_SHA, "pinned train_siglip2.py changed"
    for old, new in H:
        assert src.count(old) == 1, ("hunk anchor not unique / missing", old[:80])
        src = src.replace(old, new)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write(src)
    print("[build_overlay] wrote", OUT, hashlib.sha256(src.encode()).hexdigest())


if __name__ == "__main__":
    main()
