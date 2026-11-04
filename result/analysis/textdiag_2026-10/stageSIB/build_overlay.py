"""Build stageSIB/overlay/train_siglip2.py = the pinned worktree train_siglip2.py + 5 exact-match hunks gated by sib_core.STATE["on"]
(2026-11-03; directive_sib_pev_20261103.txt section 1). With the gate off every hunk is the original code path.
  H0 import sib_core; H1 the train DataLoader -> Rows(trainset) + BalancedSampler(opt rows, batch size, graph) when on;
  H2 training view 1 stays the CLEAN cached view when on (no aug0 swap); H3 view 2 is replaced, when on, by two caption-free auxiliary
  forwards (aug0, aug1) each preceded by quantizer._ema_skip_once = True; H4 the criterion call receives sib_aux / sib_rows when on;
  H5 the criterion is sib_core.make_criterion(args) when on. Each pattern must occur exactly once in the base file."""
import hashlib, os

WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(WT, "train_siglip2.py"); OUT = os.path.join(HERE, "overlay", "train_siglip2.py")
BASE_SHA = "1f6bb1a02d432bb78a9615d4fd1c6ecdec26b47982bf168f8f7de8c33610bb7c"
H = [
    ("from loss_siglip2  import DNACodonHashLoss\n",
     "from loss_siglip2  import DNACodonHashLoss\nimport sib_core as _SIB   # (2026-11-03, SIB overlay) gate: _SIB.STATE['on']\n"),
    ("        train_loader = torch.utils.data.DataLoader(\n            dataset=Subset(trainset, _opt_idx.tolist()), batch_size=args.batch_size,\n"
     "            shuffle=True, num_workers=args.num_workers, drop_last=True,\n        )\n",
     "        if _SIB.STATE['on']:   # (SIB) deterministic balanced batches of trainset positions from the opt rows\n"
     "            _SIB.STATE['sampler'] = _SIB.BalancedSampler(_opt_idx, args.batch_size, _SIB.STATE['graph'])\n"
     "            train_loader = torch.utils.data.DataLoader(dataset=_SIB.Rows(trainset), batch_sampler=_SIB.STATE['sampler'],\n"
     "                                                       num_workers=args.num_workers)\n"
     "        else:\n"
     "            train_loader = torch.utils.data.DataLoader(\n                dataset=Subset(trainset, _opt_idx.tolist()), batch_size=args.batch_size,\n"
     "                shuffle=True, num_workers=args.num_workers, drop_last=True,\n            )\n"),
    ("            if v29_aug_cached:\n                # cached-aug path: swap visual cache for aug-0 tensors.\n",
     "            if v29_aug_cached and not (_SIB.STATE['on'] and train):   # (SIB) the main forward reads the clean cached view\n"
     "                # cached-aug path: swap visual cache for aug-0 tensors.\n"),
    ("            out_view2 = None\n            if v29_aug_cached:\n                with _dw_writer(",
     "            out_view2 = None\n            _sib_aux = None\n"
     "            if v29_aug_cached and _SIB.STATE['on']:   # (SIB) caption-free auxiliary aug0 / aug1 forwards, no EMA / revival\n"
     "                _sib_aux = []\n"
     "                for _v in (0, 1):\n"
     "                    model.quantizer._ema_skip_once = True\n"
     "                    _sib_aux.append(model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,\n"
     "                                          cached_visual_tokens_raw=batch[f'cached_visual_tokens_aug{_v}'].to(args.device),\n"
     "                                          cached_visual_global=batch[f'cached_visual_global_aug{_v}'].to(args.device),\n"
     "                                          cached_text_part_raw=None, cached_has_text=None))\n"
     "            elif v29_aug_cached:\n                with _dw_writer("),
    ("                outputs_notext_view2=out_notext_view2,   # (2026-10-13, T2); None when off\n            )\n",
     "                outputs_notext_view2=out_notext_view2,   # (2026-10-13, T2); None when off\n"
     "                **({'sib_aux': _sib_aux, 'sib_rows': batch['_row']} if _sib_aux is not None else {}),   # (SIB)\n            )\n"),
    ("    criterion = DNACodonHashLoss(args).to(args.device)\n",
     "    criterion = (_SIB.make_criterion(args) if _SIB.STATE['on'] else DNACodonHashLoss(args)).to(args.device)   # (SIB)\n"),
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
