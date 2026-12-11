import os, sys, hashlib
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
M = {
 "M1_role": ('    assert ex_ep.get("checkpoint_role") == "epoch_checkpoint_slim", (ep, "endpoint sidecar role", ex_ep)\n', '    pass\n'),
 "M2_final_identity": ('    assert ex_fin.get("tag") == tag and int(ex_fin.get("random_seed", -1)) == s and ex_fin.get("dataset") == DATASET, (d, "final sidecar identity", ex_fin)\n', '    pass\n'),
 "M3_hook_noop": ('                raise PermissionError(f"preflight replay refuses an official / forbidden path: {q}")\n', '                pass\n'),
 "M4_static_recheck": ('            if sidecar_identity(ep, d, t["tag"], s) != t["sidecar_extra"]:\n', '            if False:\n'),
}
for k, (a, b) in M.items():
    assert s.count(a) == 1, k
    d = os.path.join(out, k); os.makedirs(d)
    open(os.path.join(d, "curt_verify.py"), "w").write(s.replace(a, b))
    print(k, hashlib.sha256(open(os.path.join(d, "curt_verify.py"), "rb").read()).hexdigest()[:12])
