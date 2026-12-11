"""(2026-11-24, v4 = v3 + the two fixes of audit_cleanup_v3_20261124.txt: any non-Abort error or interrupt ends with a non-zero rc and an
"incomplete" summary, the in-flight action is marked uncertain; the survivor identity check runs before every action incl. slim; the pretrained
reference is pinned to the local revision with local_files_only. v1, v2 and v3 files are kept unchanged.)
v3 header (kept): v3 after the supervision's static review of v2: audit_cleanup_v2_20261124.txt
User order (verbatim): "감독 답을 기다리는 동안, 디스크를 정리하자. 디스크는 '이미 폐기된 실험들'의 checkpoint을 삭제하는 것을 우선으로 해줘."
Targets: text-path run folders (td1_*) under ROOT whose recipe code is not in the keep set (keep() below; every code containing "PDT" is kept).

Per discarded run, in this order:
1. The run's SURVIVOR is fixed first: the final-epoch slim checkpoint (largest standard eXXX dir) when its number, its runtime json epoch and
   the args end epoch (stop_after_epoch, else the N of the code) agree and the root runtime epoch (if a root exists) agrees too; otherwise the
   root checkpoint when its runtime epoch equals the end epoch. No survivor -> the run is left alone.
2. Before any change in that run: the survivor is contained (real run dir under ROOT, no symlinked component, plain file on ROOT's device),
   exists, loads as a dict with at least one non-backbone tensor. Its identity (device, inode, size, mtime) is recorded.
3. Each action re-checks containment and the survivor identity right before it acts:
   - delete an intermediate epoch checkpoint / a hard-link alias of one / a best-epoch copy (inode differs from the survivor's);
   - delete the root full checkpoint only when the survivor is the final slim, the root's non-backbone tensors equal the slim's exactly
     (same keys, dtype, values), the root's backbone tensors equal the pretrained openai/clip-vit-base-patch16 weights exactly (dtype included;
     revision recorded) and args.txt records a frozen CLIP backbone; otherwise the root is left as it is (no fallback);
   - slim the root in place when it is the survivor: same frozen / pretrained checks, unique temp file in the same directory, reload and exact
     comparison, identity re-check of the original, atomic replace. A root without backbone keys is an expected no-op (skip).
4. Any failed check, refusal or reload mismatch (Abort, raised before any change of that file): the file is kept, the record is flushed,
   exit code 2. Any other exception: exit code 3; KeyboardInterrupt: exit code 130; in both cases the in-flight action is logged as
   "uncertain - check manually" (no success or no-change is assumed). The summary json is written as status "running" at the start and as
   "complete" (rc 0) only after the last action; any other ending writes status "failed" / "interrupted". A stale summary is not evidence.
5. run mode takes the reviewed plan file and its sha256; the fresh plan must be a subset of it (by op + path), else stop before any change.
Usage: cleanup_discarded_ckpts_v3.py plan | run REVIEWED_PLAN SHA256
Environment (tests only): GDNA_CLEANUP_ROOT, GDNA_CLEANUP_HERE."""
import hashlib, json, os, re, sys, tempfile, time
import torch

ROOT = os.environ.get("GDNA_CLEANUP_ROOT", "/home/yschoi/GroundedDNA/result")
HERE = os.environ.get("GDNA_CLEANUP_HERE", os.path.dirname(os.path.abspath(__file__)))
DEV = os.stat(ROOT).st_dev; RROOT = os.path.realpath(ROOT)
HFNAME = "openai/clip-vit-base-patch16"; HFREV = "57c216476eefef5ab752ec549e440a49ae4ae5f3"
CUR = {"V6c1fK64apG0PSLT10W15_N44": "CURRENT", "V6fK64apG0PS_N9": "CURRENT"}
BASE = {c: "base / anchor reference" for c in ("V6c1fK64apG0PS_N44", "V6c1fK64apG0PS_N39", "V6fK64apG0PS_N14", "V6fK64apG0PS_N4", "B0", "B0_N19")}


class Abort(Exception):
    pass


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


def ident(p):
    """file identity incl. content: (device, inode, size, mtime, ctime, sha256). Inode reuse within one timestamp tick cannot fake the hash."""
    st = os.stat(p); hsh = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            hsh.update(chunk)
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, hsh.hexdigest()]


def rt_epoch(p):
    try:
        return json.load(open(p)).get("checkpoint_epoch_zero_based")
    except Exception:
        return None


def args_of(rd):
    d = {}
    for l in open(os.path.join(rd, "args.txt")):
        m = re.match(r"^(\S+?)-{2,}(.*)$", l.rstrip("\n"))
        if m:
            d[m.group(1)] = m.group(2)
    return d


def end_epoch(rd, code):
    a = args_of(rd); stop = a.get("stop_after_epoch"); m = re.search(r"_N(\d+)$", code)
    return int(stop) if stop not in (None, "None", "") else (int(m.group(1)) if m else None)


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


def survivor(rd, code):
    """metadata-only choice of the file that must survive; None if no candidate matches the run's end epoch."""
    end = end_epoch(rd, code)
    ed = os.path.join(rd, "epoch_ckpt"); root = os.path.join(rd, "model_state_dict.pth")
    alld = [e for e in (sorted(os.listdir(ed)) if os.path.isdir(ed) and not os.path.islink(ed) else []) if contained(rd, os.path.join(ed, e, "model_state_dict.pth"))]
    eps = [e for e in alld if re.fullmatch(r"e\d{3}", e)]
    root_ok = contained(rd, root); root_rt = rt_epoch(root + ".runtime.json") if root_ok else None
    fin = max(eps, key=lambda e: int(e[1:])) if eps else None
    info = {"end_epoch": end, "final_dir": fin, "final_runtime_epoch": rt_epoch(os.path.join(ed, fin, "model_state_dict.pth.runtime.json")) if fin else None,
            "root_exists": root_ok, "root_runtime_epoch": root_rt}
    if fin and end is not None and int(fin[1:]) == end and info["final_runtime_epoch"] == end and (not root_ok or root_rt == end):
        return dict(info, kind="final", path=os.path.join(ed, fin, "model_state_dict.pth"), alld=alld, eps=eps)
    if root_ok and end is not None and root_rt == end:
        return dict(info, kind="root", path=root, alld=alld, eps=eps)
    return dict(info, kind=None, path=None, alld=alld, eps=eps)


def plan():
    acts, left = [], []
    for name, rd, code in runs():
        if keep(code):
            continue
        s = survivor(rd, code)
        if s["kind"] is None:
            left.append({"run": name, "code": code, "reason": "no survivor matching the end epoch", **{k: v for k, v in s.items() if k not in ("alld", "eps", "path")}})
            continue
        base = {"run": name, "code": code, "survivor": s["path"], "survivor_kind": s["kind"]}
        ed = os.path.join(rd, "epoch_ckpt"); sino = os.stat(s["path"]).st_ino
        ino = {e: os.stat(os.path.join(ed, e, "model_state_dict.pth")).st_ino for e in s["alld"]}
        std_inodes = {ino[e] for e in s["eps"]}
        for e in s["alld"]:
            if ino[e] == sino:
                continue
            if e not in s["eps"] and ino[e] not in std_inodes:
                continue                                                     # an alias dir with its own weights: kept
            f = os.path.join(ed, e, "model_state_dict.pth")
            acts.append(dict(base, op="delete", why="intermediate epoch checkpoint" if e in s["eps"] else "hard-link alias of an epoch checkpoint", path=f, bytes=os.stat(f).st_size))
        b = os.path.join(rd, "model_state_dict_best.pth")
        if contained(rd, b) and os.stat(b).st_ino != sino:
            acts.append(dict(base, op="delete", why="best-epoch copy", path=b, bytes=os.stat(b).st_size))
        root = os.path.join(rd, "model_state_dict.pth")
        if s["kind"] == "final" and contained(rd, root) and os.stat(root).st_ino != sino:
            acts.append(dict(base, op="delete_root_checked", why="root full checkpoint; final slim survives", path=root, bytes=os.stat(root).st_size))
        elif s["kind"] == "root":
            acts.append(dict(base, op="slim", why="root checkpoint survives: drop pretrained frozen-backbone keys (no-op if already slim)", path=root, bytes=os.stat(root).st_size))
    return acts, left


_HF = {}


def hf():
    if not _HF:
        from transformers import CLIPModel
        m = CLIPModel.from_pretrained(HFNAME, revision=HFREV, local_files_only=True)
        _HF["sd"] = m.state_dict(); _HF["revision"] = getattr(m.config, "_commit_hash", None)
    return _HF["sd"]


def hf_revision():
    hf(); return _HF.get("revision")


def backbone_check(sd):
    H = hf(); n = 0
    for k, v in sd.items():
        if "backbone." not in k:
            continue
        h = k.split("backbone.", 1)[1]
        if h.startswith("model.") and h[6:] in H:
            h = h[6:]
        if h not in H or not torch.is_tensor(v) or v.dtype != H[h].dtype or v.shape != H[h].shape or not torch.equal(v, H[h]):
            return False, k, n
        n += 1
    return True, None, n


def frozen_args(rd):
    a = args_of(rd)
    return a.get("freeze_backbone") == "True" and a.get("backbone_type") == "clip" and HFNAME in json.dumps(a)


def same_dict(x, y, keys):
    return all((torch.is_tensor(x[k]) and torch.is_tensor(y[k]) and x[k].dtype == y[k].dtype and torch.equal(x[k], y[k])) or (not torch.is_tensor(x[k]) and x[k] == y[k]) for k in keys)


def verify_survivor(rd, path):
    if not contained(rd, path):
        raise Abort(f"survivor not contained / missing: {path}")
    sd = torch.load(path, map_location="cpu", weights_only=False)
    nb = [k for k in sd if "backbone." not in k and torch.is_tensor(sd[k])] if isinstance(sd, dict) else []
    if not nb:
        raise Abort(f"survivor has no non-backbone tensors: {path}")
    return {"identity": ident(path), "non_backbone_tensors": len(nb), "keys": len(sd)}


def check_survivor_unchanged(rd, a, rec):
    if not contained(rd, a["survivor"]) or ident(a["survivor"]) != rec["identity"]:
        raise Abort(f"survivor changed or vanished before acting on {a['path']}")


def do_delete_root(rd, a, rec):
    root, fin = a["path"], a["survivor"]
    i0 = ident(root)
    full = torch.load(root, map_location="cpu", weights_only=False); sl = torch.load(fin, map_location="cpu", weights_only=False)
    nb = {k for k in full if "backbone." not in k}
    if nb != set(sl) or not same_dict(full, sl, nb):
        raise Abort(f"root non-backbone content differs from the surviving final: {root}")
    ok, bad, n = backbone_check(full)
    if not ok or not frozen_args(rd):
        raise Abort(f"root backbone not shown pretrained / frozen ({bad}): {root}")
    check_survivor_unchanged(rd, a, rec)
    if ident(root) != i0:
        raise Abort(f"root changed during the checks: {root}")
    os.remove(root)
    return "deleted", f"{len(nb)} non-backbone keys equal the final; {n} backbone keys equal pretrained"


def do_slim(rd, a):
    path = a["path"]
    i0 = ident(path)
    full = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(full, dict):
        raise Abort(f"not a dict: {path}")
    if not any("backbone." in k for k in full):
        return "skipped", "already slim (no backbone keys)"
    if not frozen_args(rd):
        raise Abort(f"args do not record a frozen {HFNAME} backbone: {path}")
    ok, bad, n = backbone_check(full)
    if not ok:
        raise Abort(f"backbone key differs from pretrained ({bad}): {path}")
    s = {k: v for k, v in full.items() if "backbone." not in k}
    fd, tmp = tempfile.mkstemp(prefix=".slim_", suffix=".tmp", dir=os.path.dirname(path)); os.close(fd)
    try:
        torch.save(s, tmp)
        chk = torch.load(tmp, map_location="cpu", weights_only=False)
        if set(chk) != set(s) or not same_dict(chk, s, s):
            raise Abort(f"reload check failed: {path}")
        if ident(path) != i0:
            raise Abort(f"original changed during the checks: {path}")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return "slimmed", f"{len(full)} -> {len(s)} keys; {n} backbone keys equal pretrained"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(argv):
    mode = argv[1]
    acts, left = plan()
    tot = {}
    for a in acts:
        tot[a["op"]] = tot.get(a["op"], 0) + a["bytes"]
    if mode == "plan":
        json.dump({"actions": acts, "left_alone": left, "keep_set": {c: keep(c) for _, _, c in runs() if keep(c)}},
                  open(os.path.join(HERE, "plan_v3.json"), "w"), indent=0)
        print(f"{len(acts)} actions ({len({a['run'] for a in acts})} runs); left alone {len(left)}; " + ", ".join(f"{k} {v / 2**30:.2f} GiB" for k, v in sorted(tot.items())), flush=True)
        return 0
    reviewed, want = argv[2], argv[3]
    if sha(reviewed) != want:
        print("refused: reviewed plan hash mismatch", flush=True); return 2
    R = json.load(open(reviewed)); allowed = {(a["op"], a["path"]) for a in R["actions"]}
    extra = [a for a in acts if (a["op"], a["path"]) not in allowed]
    if extra:
        print(f"refused: {len(extra)} action(s) not in the reviewed plan, e.g. {extra[0]['op']} {extra[0]['path']}", flush=True); return 2
    fresh = {(a["op"], a["path"]) for a in acts}
    dropped = [a for a in R["actions"] if (a["op"], a["path"]) not in fresh]       # reviewed but no longer applicable (e.g. survivor gone): not executed
    if dropped:
        print(f"note: {len(dropped)} reviewed action(s) no longer planned and NOT executed, e.g. {dropped[0]['op']} {dropped[0]['path']}", flush=True)
    log = open(os.path.join(HERE, "actions_v3.jsonl"), "a"); cnt = {"deleted": 0, "slimmed": 0, "skipped": 0, "failed": 0}
    summ = os.path.join(HERE, "summary_v3.json"); rc = None; status = "running"; t0 = time.time(); done_runs = {}; inflight = None
    json.dump({"status": "running", "rc": None, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, open(summ, "w"), indent=1)
    try:
        for i, a in enumerate(acts):
            rd = os.path.join(ROOT, a["run"]); rec = dict(a, t=time.strftime("%Y-%m-%d %H:%M:%S")); inflight = a   # conservative: uncertain from here
            try:
                if keep(a["code"]) or not contained(rd, a["path"]):
                    raise Abort(f"keep set or containment failed at run time: {a['path']}")
                if a["run"] not in done_runs:
                    done_runs[a["run"]] = verify_survivor(rd, a["survivor"])
                    log.write(json.dumps({"run": a["run"], "survivor": a["survivor"], "survivor_kind": a["survivor_kind"], "survivor_check": done_runs[a["run"]],
                                          "t": rec["t"]}) + "\n"); log.flush()
                sv = done_runs[a["run"]]
                check_survivor_unchanged(rd, a, sv)                              # every action, slim included
                inflight = a
                if a["op"] == "slim":
                    res, det = do_slim(rd, a)
                    if res == "slimmed":
                        done_runs[a["run"]] = sv = {"identity": ident(a["path"]), "non_backbone_tensors": sv["non_backbone_tensors"], "keys": None}
                else:
                    if a["op"] == "delete":
                        os.remove(a["path"]); res, det = "deleted", ""
                    else:
                        res, det = do_delete_root(rd, a, sv)
                rec.update(result=res, detail=det); cnt[res] += 1
                inflight = None
            except Abort as e:
                rec.update(result="failed", detail=str(e) + " (raised before any change of this file; original kept)"); cnt["failed"] += 1
                log.write(json.dumps(rec) + "\n"); log.flush()
                rc = 2; status = "failed"; inflight = None
                break
            log.write(json.dumps(rec) + "\n"); log.flush()
            if i % 50 == 0:
                print(f"{i}/{len(acts)} {time.time() - t0:.0f}s {cnt}", flush=True)
        if rc is None:
            rc = 0; status = "complete"
    except KeyboardInterrupt:
        rc = 130; status = "interrupted"
    except Exception as e:                                                       # noqa: BLE001 - any other error ends the run as failed
        rc = 3; status = "failed"; cnt["failed"] += 1
        log.write(json.dumps({"run": inflight["run"] if inflight else None, "path": inflight["path"] if inflight else None, "result": "failed",
                              "detail": f"{type(e).__name__}: {e}", "t": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n"); log.flush()
    finally:
        if inflight is not None and status in ("failed", "interrupted"):
            log.write(json.dumps({"run": inflight["run"], "op": inflight["op"], "path": inflight["path"], "result": "uncertain - check manually",
                                  "detail": f"run ended ({status}) while this action was in flight", "t": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n"); log.flush()
        json.dump({"status": status, "counts": cnt, "planned": len(acts), "reviewed": len(R["actions"]), "dropped_not_executed": len(dropped), "executed": sum(cnt.values()), "rc": rc, "hf_revision": _HF.get("revision"),
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(summ, "w"), indent=1)
    print(("done" if rc == 0 else f"STOPPED ({status}, rc {rc})") + f" {cnt}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
