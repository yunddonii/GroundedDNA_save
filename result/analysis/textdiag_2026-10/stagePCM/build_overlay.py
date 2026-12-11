"""Build stagePCM/overlay/{train_siglip2.py, loss_siglip2.py} from the pinned worktree files (2026-11-05). Exact-match hunks; each anchor must occur exactly once; digests asserted. The files on disk in the worktree are not edited.
Trainer: the 5 FNE hunks with the PCM module (rows to the criterion, bind, PCMLoss), the 2 V1 cache keys (first forward = clean), and one hunk adding the p1 head group before Adam is built (the cosine scheduler is created after it).
Loss: one hunk after the old text-DNA CE: in training calls with rows the pair loss replaces it, so old CE and new BCE are never summed; the old lambda stays > 0, so every activation gate stays as it is."""
import hashlib, os
WT = "/home/yschoi/gdna_textdiag"; HERE = os.path.dirname(os.path.abspath(__file__)); OVL = os.path.join(HERE, "overlay")
TR_SHA = "1f6bb1a02d432bb78a9615d4fd1c6ecdec26b47982bf168f8f7de8c33610bb7c"; LO = hashlib.sha256(open(os.path.join(WT, "loss_siglip2.py"), "rb").read()).hexdigest()
TH = [("from loss_siglip2  import DNACodonHashLoss\n", "from loss_siglip2  import DNACodonHashLoss\nimport pcm_core as _PCM   # (2026-11-05, PCM overlay)\n"),
      ("        train_loader = torch.utils.data.DataLoader(\n            dataset=Subset(trainset, _opt_idx.tolist()), batch_size=args.batch_size,\n            shuffle=True, num_workers=args.num_workers, drop_last=True,\n        )\n",
       "        train_loader = torch.utils.data.DataLoader(   # (PCM) Rows attaches the trainset position only; same sampler\n            dataset=Subset(_PCM.Rows(trainset), _opt_idx.tolist()), batch_size=args.batch_size,\n            shuffle=True, num_workers=args.num_workers, drop_last=True,\n        )\n"),
      ("        _assert_phase3_runtime_rows(args, trainset, _opt_idx, _val_idx)\n", "        _assert_phase3_runtime_rows(args, trainset, _opt_idx, _val_idx)\n        _PCM.bind(trainset, _opt_idx, args)   # (PCM) pin the relation to these rows\n"),
      ("            loss_dict = criterion(\n                outputs=out,\n", "            _PCM.STATE['rows'] = batch['_row'] if train else None   # (PCM)\n            loss_dict = criterion(\n                outputs=out,\n"),
      ("    criterion = DNACodonHashLoss(args).to(args.device)\n", "    criterion = _PCM.PCMLoss(args).to(args.device)   # (PCM)\n"),
      ("cached_vt = batch['cached_visual_tokens_aug0']", "cached_vt = batch['cached_visual_tokens_raw']"),
      ("cached_vg = batch['cached_visual_global_aug0']", "cached_vg = batch['cached_visual_global']"),
      ("    optimizer = torch.optim.Adam(param_groups)\n", "    param_groups = param_groups + _PCM.param_groups(model, args)   # (PCM) empty in p0\n    optimizer = torch.optim.Adam(param_groups)\n")]
LH = [("                loss_text_hash_ntxent_add = 0.5 * (loss_i2t + loss_t2i)\n",
       "                loss_text_hash_ntxent_add = 0.5 * (loss_i2t + loss_t2i)\n                if getattr(self, '_pcm_text', None) is not None:   # (PCM) replaces, never adds\n                    loss_text_hash_ntxent_add = self._pcm_text(i_n, t_n)\n")]
def build(name, hunks, want):
    src = open(os.path.join(WT, name)).read(); assert hashlib.sha256(src.encode()).hexdigest() == want, name
    for a, b in hunks:
        assert src.count(a) == 1, ("anchor not unique / missing", a[:70]); src = src.replace(a, b)
    os.makedirs(OVL, exist_ok=True); open(os.path.join(OVL, name), "w").write(src); print(name, hashlib.sha256(src.encode()).hexdigest()); compile(src, name, "exec")
build("train_siglip2.py", TH, TR_SHA); build("loss_siglip2.py", LH, LO)
