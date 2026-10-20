"""Delete the unused "best mid-eval" checkpoint copies of the text-path line's finished runs.

User order 2026-10-09: delete the checkpoints that will not be used again; keep the result logs (csv etc.).
Scope: /home/yschoi/GroundedDNA/result/2610*+*_td1_* and *_td3_* -- each run directory is admitted only if its
args.txt tag is a text-path tag (td1_* / td3_*), it has log.csv, and its FINAL checkpoint model_state_dict.pth exists
and is non-empty (so a run never loses its only checkpoint).
Deleted per run: model_state_dict_best.pth and criterion_state_dict_best.pth. Every analysis of this line (a3_v2,
a3_v2_scene, d4d6, D7c, slot_structure, eval_ckpt_anchor) loads only the final model_state_dict.pth.
Kept: model_state_dict.pth, criterion_state_dict.pth, log.csv, args.txt, run_identity.json, config.pt, the *.runtime.json
sidecars (they record each deleted checkpoint's sha256 and epoch), train/ and val/ event files.
A manifest TSV (path, bytes, mtime, sidecar sha256, sidecar epoch) is written BEFORE anything is deleted.
Usage: prune_best_checkpoints.py --manifest OUT.tsv [--only_runs EVAL_RUNS.txt] [--delete]   (without --delete: dry run)
"""
import argparse, glob, json, os, re, shutil, sys, time

ROOT = "/home/yschoi/GroundedDNA/result"
TAG = re.compile(r"^tag-+\['?(td[13]_[A-Za-z0-9_]+)'?\]\s*$")
TARGETS = ("model_state_dict_best.pth", "criterion_state_dict_best.pth")


def admitted(d):
    a = os.path.join(d, "args.txt")
    if not (os.path.isfile(a) and os.path.isfile(os.path.join(d, "log.csv"))):
        return None, "missing args.txt or log.csv"
    tag = None
    for line in open(a, errors="replace"):
        m = TAG.match(line.strip())
        if m:
            tag = m.group(1); break
    if tag is None:
        return None, "args.txt tag is not a text-path tag"
    if tag not in os.path.basename(d):
        return None, f"tag {tag} not in the directory name"
    f = os.path.join(d, "model_state_dict.pth")
    if not (os.path.isfile(f) and os.path.getsize(f) > 0):
        return None, "final checkpoint missing"
    return tag, None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--delete", action="store_true")
    ap.add_argument("--only_runs", default=None, help="eval_runs.txt of FINISHED cells (column 4 = run dir); only these are pruned")
    a = ap.parse_args()
    dirs = sorted(set(glob.glob(os.path.join(ROOT, "2610*+*_td1_*")) + glob.glob(os.path.join(ROOT, "2610*+*_td3_*"))))
    if a.only_runs:
        keep = set(os.path.realpath(l.split()[3]) for l in open(a.only_runs) if len(l.split()) == 4)
        dirs = [d for d in dirs if os.path.realpath(d) in keep]
    rows, refused, total = [], [], 0
    for d in dirs:
        tag, why = admitted(d)
        if tag is None:
            refused.append((d, why)); continue
        side = os.path.join(d, "model_state_dict_best.pth.runtime.json")
        sha = ep = ""
        if os.path.isfile(side):
            try:
                j = json.load(open(side)); sha = j.get("checkpoint_sha256", ""); ep = str(j.get("checkpoint_epoch_zero_based", ""))
            except Exception:
                pass
        for t in TARGETS:
            p = os.path.join(d, t)
            if os.path.isfile(p):
                st = os.stat(p); total += st.st_size
                rows.append((p, st.st_size, time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime)),
                             sha if t.startswith("model") else "", ep if t.startswith("model") else ""))
    os.makedirs(os.path.dirname(os.path.abspath(a.manifest)), exist_ok=True)
    with open(a.manifest, "w") as f:
        f.write("path\tbytes\tmtime\tsidecar_sha256\tsidecar_epoch\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    print(f"run dirs matched {len(dirs)}, admitted {len(dirs) - len(refused)}, refused {len(refused)}")
    for d, why in refused:
        print("  REFUSED", d, why)
    print(f"files to delete {len(rows)}, bytes {total / 1e9:.1f} GB; manifest {a.manifest}")
    if not a.delete:
        print("dry run: nothing deleted"); return
    free0 = shutil.disk_usage(ROOT).free; done = 0
    for p, *_ in rows:
        os.remove(p); done += 1
    free1 = shutil.disk_usage(ROOT).free
    print(f"deleted {done} files; free space {free0 / 1e9:.1f} GB -> {free1 / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
