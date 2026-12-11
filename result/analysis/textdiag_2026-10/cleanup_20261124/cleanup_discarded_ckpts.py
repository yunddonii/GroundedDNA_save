"""(2026-11-24, user order "디스크는 '이미 폐기된 실험들'의 checkpoint을 삭제하는 것을 우선으로 해줘")
Text-path run folders (td1_*) under /home/yschoi/GroundedDNA/result whose recipe code is NOT in the keep set below.
Per discarded run: (1) delete intermediate epoch checkpoints, model_state_dict_best.pth, and the run-root full checkpoint when a final-epoch slim
checkpoint exists (the root differs from it only by frozen-backbone keys; checked on 3 runs); (2) if only the root full checkpoint exists, rewrite it
in place without the frozen-backbone keys (keys containing 'backbone.'), after an exact reload check. log.csv, args.txt, runtime json and every
other file stay. Keep-set runs and anything outside this folder / on another device / behind a symlink are never touched.
Usage: cleanup_discarded_ckpts.py plan|run   (plan = no change, writes plan.json)"""
import json, os, re, sys, time
import torch
ROOT = "/home/yschoi/GroundedDNA/result"; HERE = os.path.dirname(os.path.abspath(__file__)); DEV = os.stat(ROOT).st_dev
CUR = {"V6c1fK64apG0PSLT10W15_N44", "V6fK64apG0PS_N9"}
BASE = {"V6c1fK64apG0PS_N44", "V6c1fK64apG0PS_N39", "V6fK64apG0PS_N14", "V6fK64apG0PS_N4", "B0", "B0_N19"}


def keep(code):
    if code in CUR: return "CURRENT"
    if code in BASE: return "base / anchor reference"
    if "CPD" in code: return "CPD (new default)"
    if "OFF" in code: return "text-OFF control"
    if re.search(r"RF(_|$)", code): return "refit / official lineage"
    if re.search(r"(G0P|PSP|W15P)_N\d+$", code): return "axis-permutation control"
    if re.search(r"PDTS?(_|$)", code): return "Plan Detach lineage"
    if "G1V13" in code: return "parser reference (R7-R9)"
    return None


def plain(p):
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return False
    return (not os.path.islink(p)) and os.path.isfile(p) and st.st_dev == DEV


def plan():
    acts = []
    for name in sorted(os.listdir(ROOT)):
        p = os.path.join(ROOT, name)
        if os.path.islink(p) or not os.path.isdir(p) or os.stat(p).st_dev != DEV:
            continue
        m = re.match(r"^(\d+)\+\w+?_setting1_td1_(coco|nus|flickr)_(.+?)_(s\d+)\+bs", name)
        if not m or keep(m.group(3)):
            continue
        ed = os.path.join(p, "epoch_ckpt")
        eps = [e for e in (sorted(os.listdir(ed)) if os.path.isdir(ed) else []) if plain(os.path.join(ed, e, "model_state_dict.pth"))]
        fin = os.path.join(ed, eps[-1], "model_state_dict.pth") if eps else None
        fin_ino = os.stat(fin).st_ino if fin else None
        for e in eps[:-1]:
            f = os.path.join(ed, e, "model_state_dict.pth")
            if os.stat(f).st_ino != fin_ino:
                acts.append({"run": name, "code": m.group(3), "op": "delete", "why": "intermediate epoch checkpoint", "path": f, "bytes": os.stat(f).st_size})
        b = os.path.join(p, "model_state_dict_best.pth")
        if plain(b) and os.stat(b).st_ino != fin_ino:
            acts.append({"run": name, "code": m.group(3), "op": "delete", "why": "best-epoch copy", "path": b, "bytes": os.stat(b).st_size})
        r = os.path.join(p, "model_state_dict.pth")
        if plain(r):
            if fin and os.stat(r).st_ino != fin_ino:
                acts.append({"run": name, "code": m.group(3), "op": "delete", "why": f"root full checkpoint; final slim {eps[-1]} kept", "path": r, "bytes": os.stat(r).st_size})
            elif not fin:
                acts.append({"run": name, "code": m.group(3), "op": "slim", "why": "root full checkpoint is the only weights: drop frozen-backbone keys", "path": r, "bytes": os.stat(r).st_size})
    return acts


def slim(path):
    full = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(full, dict):
        return "skipped: not a dict"
    s = {k: v for k, v in full.items() if "backbone." not in k}
    if len(s) == len(full):
        return "skipped: no backbone keys"
    tmp = path + ".slim_tmp"
    torch.save(s, tmp)
    chk = torch.load(tmp, map_location="cpu", weights_only=False)
    ok = set(chk) == set(s) and all((torch.equal(chk[k], s[k]) if torch.is_tensor(s[k]) else chk[k] == s[k]) for k in s)
    if not ok:
        os.remove(tmp); return "FAILED reload check; original kept"
    os.replace(tmp, path)
    return f"ok: {len(full)} -> {len(s)} keys"


def main():
    mode = sys.argv[1]
    acts = plan()
    tot = {}
    for a in acts:
        tot[a["op"]] = tot.get(a["op"], 0) + a["bytes"]
    json.dump(acts, open(os.path.join(HERE, "plan.json" if mode == "plan" else "plan_at_run.json"), "w"), indent=0)
    print(f"{len(acts)} actions; " + ", ".join(f"{k} {v / 2**30:.1f} GiB" for k, v in tot.items()), flush=True)
    if mode != "run":
        return 0
    log = open(os.path.join(HERE, "actions.jsonl"), "a")
    t0 = time.time()
    for i, a in enumerate(acts):
        a = dict(a); a["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if not plain(a["path"]) or keep(a["code"]):
            a["result"] = "refused: not a plain file on /home or code is in the keep set"
        elif a["op"] == "delete":
            os.remove(a["path"]); a["result"] = "deleted"
        else:
            a["result"] = slim(a["path"]); a["bytes_after"] = os.stat(a["path"]).st_size if os.path.exists(a["path"]) else None
        log.write(json.dumps(a) + "\n"); log.flush()
        if i % 50 == 0:
            print(f"{i}/{len(acts)} {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
