"""(2026-11-24, v2 after the supervision's preservation review of v1; v1 stopped at 481 / 1075 actions, files kept with V1_FROZEN_HASHES.txt)
Same user order ("디스크는 '이미 폐기된 실험들'의 checkpoint을 삭제하는 것을 우선으로 해줘"), same targets, with these guards:
- keep set written out (keep_list.json); every code containing "PDT" (Plan Detach and its combinations) is protected;
- containment: the run dir is a real directory under ROOT, and no path component between the run dir and the file is a symlink; re-checked
  immediately before every action; the file must be a plain file on the /home device;
- root full checkpoint deleted only when the kept final slim checkpoint has per-run evidence: its epoch dir name, its runtime json epoch and the
  root runtime json epoch agree, its non-backbone tensors equal the root's, and the root's backbone tensors equal the pretrained
  openai/clip-vit-base-patch16 weights; otherwise the root is slimmed in place instead (weights kept);
- slim in place only when args.txt records freeze_backbone True and backbone openai/clip-vit-base-patch16 and every removed key maps to an equal
  pretrained tensor; temp file + reload check + atomic replace as in v1;
- intermediate epoch checkpoints deleted only when that run's kept final passes the same epoch check.
Usage: cleanup_discarded_ckpts_v2.py plan|run"""
import json, os, re, sys, time
import torch
ROOT = "/home/yschoi/GroundedDNA/result"; HERE = os.path.dirname(os.path.abspath(__file__)); DEV = os.stat(ROOT).st_dev; RROOT = os.path.realpath(ROOT)
CUR = {"V6c1fK64apG0PSLT10W15_N44": "CURRENT", "V6fK64apG0PS_N9": "CURRENT"}
BASE = {c: "base / anchor reference" for c in ("V6c1fK64apG0PS_N44", "V6c1fK64apG0PS_N39", "V6fK64apG0PS_N14", "V6fK64apG0PS_N4", "B0", "B0_N19")}
HFNAME = "openai/clip-vit-base-patch16"


def keep(code):
    if code in CUR: return CUR[code]
    if code in BASE: return BASE[code]
    if "CPD" in code: return "CPD (new default)"
    if "PDT" in code: return "Plan Detach family (incl. combinations)"
    if "OFF" in code: return "text-OFF control"
    if re.search(r"RF(_|$)", code): return "refit / official lineage"
    if re.search(r"(G0P|PSP|W15P)_N\d+$", code): return "axis-permutation control"
    if "G1V13" in code: return "parser reference (R7-R9)"
    return None


def contained(rd, path):
    """rd is a real dir under ROOT; no symlink from rd down to path's parent; path is a plain file on DEV."""
    if os.path.islink(rd) or not os.path.isdir(rd) or not os.path.realpath(rd).startswith(RROOT + os.sep):
        return False
    rel = os.path.relpath(path, rd)
    if rel.startswith(".."):
        return False
    cur = rd
    for part in rel.split(os.sep)[:-1]:
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            return False
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    return os.path.isfile(path) and not os.path.islink(path) and st.st_dev == DEV and os.path.realpath(path).startswith(os.path.realpath(rd) + os.sep)


def rt_epoch(p):
    try: return json.load(open(p)).get("checkpoint_epoch_zero_based")
    except Exception: return None


def args_of(rd):
    d = {}
    for l in open(os.path.join(rd, "args.txt")):
        m = re.match(r"^(\S+?)-{2,}(.*)$", l.rstrip("\n"))
        if m: d[m.group(1)] = m.group(2)
    return d


def runs():
    out = []
    for name in sorted(os.listdir(ROOT)):
        rd = os.path.join(ROOT, name)
        if os.path.islink(rd) or not os.path.isdir(rd) or os.stat(rd).st_dev != DEV:
            continue
        m = re.match(r"^(\d+)\+\w+?_setting1_td1_(coco|nus|flickr)_(.+?)_(s\d+)\+bs", name)
        if m:
            out.append((name, rd, m.group(3)))
    return out


def plan():
    acts = []
    for name, rd, code in runs():
        if keep(code):
            continue
        ed = os.path.join(rd, "epoch_ckpt")
        alld = [e for e in (sorted(os.listdir(ed)) if os.path.isdir(ed) and not os.path.islink(ed) else []) if contained(rd, os.path.join(ed, e, "model_state_dict.pth"))]
        eps = [e for e in alld if re.fullmatch(r"e\d{3}", e)]                 # standard epoch dirs only; e.g. e009_cb are scoring aliases
        ino = {e: os.stat(os.path.join(ed, e, "model_state_dict.pth")).st_ino for e in alld}
        root = os.path.join(rd, "model_state_dict.pth"); root_ok = contained(rd, root)
        a_ = args_of(rd); mN = re.search(r"_N(\d+)$", code); stop = a_.get("stop_after_epoch")
        end = int(stop) if stop not in (None, "None", "") else (int(mN.group(1)) if mN else None)
        fin = max(eps, key=lambda e: int(e[1:])) if eps else None
        fin_ok = bool(fin) and end is not None and int(fin[1:]) == end and rt_epoch(os.path.join(ed, fin, "model_state_dict.pth.runtime.json")) == end \
            and (not root_ok or rt_epoch(root + ".runtime.json") == end)
        base = {"run": name, "code": code}
        if fin_ok:
            fino = ino[fin]; std_inodes = {ino[e] for e in eps}
            for e in alld:
                if e == fin or ino[e] == fino:
                    continue
                if e not in eps and ino[e] not in std_inodes:
                    continue                                                    # an alias dir with its own weights: left alone
                f = os.path.join(ed, e, "model_state_dict.pth")
                acts.append(dict(base, op="delete", why="intermediate epoch checkpoint" if e in eps else "alias of an intermediate epoch checkpoint (hard link)",
                                 path=f, bytes=os.stat(f).st_size, final=fin))
        b = os.path.join(rd, "model_state_dict_best.pth")
        if contained(rd, b) and (fin_ok or root_ok):
            acts.append(dict(base, op="delete", why="best-epoch copy", path=b, bytes=os.stat(b).st_size, final=fin))
        if root_ok:
            if fin_ok and os.stat(root).st_ino != os.stat(os.path.join(ed, fin, "model_state_dict.pth")).st_ino:
                acts.append(dict(base, op="delete_root_checked", why=f"root full checkpoint; final slim {fin} kept after tensor checks", path=root, bytes=os.stat(root).st_size, final=fin))
            elif not fin_ok:
                acts.append(dict(base, op="slim", why="root full checkpoint kept as the weights: drop pretrained frozen-backbone keys", path=root, bytes=os.stat(root).st_size))
    return acts


_HF = None


def hf():
    global _HF
    if _HF is None:
        from transformers import CLIPModel
        _HF = CLIPModel.from_pretrained(HFNAME).state_dict()
    return _HF


def backbone_is_pretrained(sd):
    H = hf()
    for k, v in sd.items():
        if "backbone." not in k:
            continue
        h = k.split("backbone.", 1)[1]
        if h.startswith("model.") and h[6:] in H:
            h = h[6:]
        if h not in H or not torch.is_tensor(v) or v.shape != H[h].shape or not torch.equal(v.to(H[h].dtype), H[h]):
            return False, k
    return True, None


def frozen_args(rd):
    a = args_of(rd)
    return a.get("freeze_backbone") == "True" and a.get("backbone_type") == "clip" and HFNAME in (a.get("clip_model_name", "") + a.get("clip_backbone", "") + a.get("siglip2_backbone", "") + json.dumps(a))


def do_slim(rd, path):
    if not frozen_args(rd):
        return "skipped: args do not record a frozen openai/clip-vit-base-patch16 backbone"
    full = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(full, dict):
        return "skipped: not a dict"
    ok, bad = backbone_is_pretrained(full)
    if not ok:
        return f"skipped: backbone key differs from pretrained ({bad})"
    s = {k: v for k, v in full.items() if "backbone." not in k}
    if len(s) == len(full):
        return "skipped: no backbone keys"
    tmp = path + ".slim_tmp"
    torch.save(s, tmp)
    chk = torch.load(tmp, map_location="cpu", weights_only=False)
    if not (set(chk) == set(s) and all((torch.equal(chk[k], s[k]) if torch.is_tensor(s[k]) else chk[k] == s[k]) for k in s)):
        os.remove(tmp); return "FAILED reload check; original kept"
    os.replace(tmp, path)
    return f"ok: {len(full)} -> {len(s)} keys"


def do_delete_root(rd, path, fin):
    finp = os.path.join(rd, "epoch_ckpt", fin, "model_state_dict.pth")
    if not contained(rd, finp):
        return "skipped: final slim not contained"
    full = torch.load(path, map_location="cpu", weights_only=False); sl = torch.load(finp, map_location="cpu", weights_only=False)
    nb = {k for k in full if "backbone." not in k}
    if nb != set(sl) or not all((torch.equal(full[k], sl[k]) if torch.is_tensor(full[k]) else full[k] == sl[k]) for k in nb):
        return "skipped: root non-backbone tensors differ from the final slim; root kept"
    ok, bad = backbone_is_pretrained(full)
    if not ok or not frozen_args(rd):
        return f"skipped: backbone not shown pretrained / frozen ({bad}); root kept"
    os.remove(path)
    return "deleted after checks"


def main():
    mode = sys.argv[1]
    json.dump({c: keep(c) for _, _, c in runs() if keep(c)}, open(os.path.join(HERE, "keep_list.json"), "w"), indent=1, sort_keys=True)
    acts = plan()
    tot = {}
    for a in acts:
        tot[a["op"]] = tot.get(a["op"], 0) + a["bytes"]
    json.dump(acts, open(os.path.join(HERE, "plan_v2.json" if mode == "plan" else "plan_v2_at_run.json"), "w"), indent=0)
    print(f"{len(acts)} actions; " + ", ".join(f"{k} {v / 2**30:.1f} GiB" for k, v in sorted(tot.items())), flush=True)
    if mode != "run":
        return 0
    log = open(os.path.join(HERE, "actions_v2.jsonl"), "a"); t0 = time.time()
    for i, a in enumerate(acts):
        a = dict(a); a["t"] = time.strftime("%Y-%m-%d %H:%M:%S"); rd = os.path.join(ROOT, a["run"])
        if keep(a["code"]) or not contained(rd, a["path"]):
            a["result"] = "refused: keep set or containment failed at run time"
        elif a["op"] == "delete":
            fin = a.get("final")
            if fin and not contained(rd, os.path.join(rd, "epoch_ckpt", fin, "model_state_dict.pth")) and a["why"] != "best-epoch copy":
                a["result"] = "refused: kept final missing"
            else:
                os.remove(a["path"]); a["result"] = "deleted"
        elif a["op"] == "delete_root_checked":
            a["result"] = do_delete_root(rd, a["path"], a["final"])
        else:
            a["result"] = do_slim(rd, a["path"]); a["bytes_after"] = os.stat(a["path"]).st_size if os.path.exists(a["path"]) else None
        log.write(json.dumps(a) + "\n"); log.flush()
        if i % 50 == 0:
            print(f"{i}/{len(acts)} {time.time() - t0:.0f}s", flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
