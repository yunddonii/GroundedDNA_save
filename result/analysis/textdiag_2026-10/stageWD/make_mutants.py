"""stageWD/make_mutants.py -- write mutant COPIES of wdiag.py under mutants/<name>/ (the real wdiag.py is never edited).
Each mutant disables one whole condition by an exact, counted source replacement."""
import hashlib, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "wdiag.py")).read()
MUT = {
    # M1: weighted W detached -> g_W is never computed through W; check_reach must fail
    "M1_W_detached": ('    lamW = lam * W\n', '    lamW = lam * W.detach()\n'),
    # M2: one validation row placed into the diagnosis batch; assert_rows_opt must fail
    "M2_val_row": ('        rows = bat["trainset_index_batches"][b]\n',
                   '        rows = bat["trainset_index_batches"][b][:-1] + [int(build_trainset(args)[2][0])]\n'),
    # M3: plain (canonical) tokens as view 1 instead of aug0; the direct comparison must fail
    "M3_plain_view1": ('              cached_visual_tokens_raw=batch["cached_visual_tokens_aug0"].to(device),\n'
                       '              cached_visual_global=batch["cached_visual_global_aug0"].to(device),\n',
                       '              cached_visual_tokens_raw=batch["cached_visual_tokens_raw"].to(device),\n'
                       '              cached_visual_global=batch["cached_visual_global"].to(device),\n'),
}
for name, (a, b) in MUT.items():
    n = SRC.count(a)
    assert n == 1, (name, n)
    d = os.path.join(HERE, "mutants", name); os.makedirs(d, exist_ok=True)
    s = SRC.replace(a, b)
    open(os.path.join(d, "wdiag.py"), "w").write(s)
    print(name, hashlib.sha256(s.encode()).hexdigest()[:16])
