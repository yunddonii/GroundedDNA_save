"""Prune the best-mid-eval copies of FINISHED td1 runs before stage TF (standing rule: memory feedback_disk_headroom_before_batches,
user approval 2026-10-09: "delete the best-mid-eval copies of finished text-path runs after scoring"; prune them first).
Scope: /home/yschoi/GroundedDNA/result/*td1_*/{model,criterion}_state_dict_best.pth of runs that (a) keep model_state_dict.pth AND
epoch_ckpt/, (b) are NOT matched by the 11-24 keep list (cleanup_20261124/keep_list.json), (c) are named in no PINS / manifest / json
/ tsv under the text-path analysis trees (checked before: 0 references). The .runtime.json sidecars, final weights, epoch checkpoints,
logs and args stay. Ledger: path, bytes, full sha256 of each file BEFORE removal (tsv, opened with mode x).
Usage: prune_best_tf.py --dry | --apply"""
import hashlib, json, os, re, sys, glob
R = "/home/yschoi/GroundedDNA/result"
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
KEEP = sorted(json.load(open(os.path.join(TD, "cleanup_20261124/keep_list.json"))), key=len, reverse=True)
LEDGER = os.path.join(TD, "stageTF/disk/pruned_best_20261211.tsv")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def plan():
    out = []
    for p in sorted(glob.glob(os.path.join(R, "*td1_*", "model_state_dict_best.pth"))):
        d = os.path.dirname(p); name = os.path.basename(d)
        m = re.search(r"_td1_[a-z0-9]+_(.+?)_s\d+\+bs", name) or re.search(r"_td1_[a-z0-9]+_(.+?)\+bs", name)
        tag = m.group(1) if m else name
        if any(tag.endswith(c) or ("_" + c) in ("_" + tag) for c in KEEP):
            continue
        if not (os.path.isfile(os.path.join(d, "model_state_dict.pth")) and os.path.isdir(os.path.join(d, "epoch_ckpt"))):
            continue
        for f in ("model_state_dict_best.pth", "criterion_state_dict_best.pth"):
            q = os.path.join(d, f)
            if os.path.isfile(q) and not os.path.islink(q):
                out.append(q)
    return out


if __name__ == "__main__":
    P = plan()
    tot = sum(os.path.getsize(p) for p in P)
    print(f"{len(P)} files, {tot / 1e9:.2f} GB, runs {len({os.path.dirname(p) for p in P})}")
    if sys.argv[1:] == ["--apply"]:
        with open(LEDGER, "x") as L:
            L.write("path\tbytes\tsha256\n")
            for p in P:
                L.write(f"{p}\t{os.path.getsize(p)}\t{sha(p)}\n"); L.flush()
                os.remove(p)
        print("applied; ledger", LEDGER)
    elif sys.argv[1:] != ["--dry"]:
        print(__doc__); sys.exit(2)
