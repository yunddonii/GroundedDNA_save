"""(2026-12-03) CPD + RO refit checks (training records only; reads no official data and no dataset file). Copied from
stageCPDT/check_cpdrf.py (diff: check_rotrf.vs_check_cpdrf.diff), adapted to seed 42 x COCO / NUS / Flickr, stop 59.
Usage: check_rotrf.py smoke OUT_DIR | cells OUT_DIR | gate SMOKE_OUT_DIR
Per cell: exactly one run dir under /home/yschoi/GroundedDNA/result and none under the worktree result/; rc 0 in OUT/cells.txt (one line);
the cell log has 'CMD=<this command file, byte-exact>', 'ENV GDNA_NUM_SEMANTIC_PARTS=5 PYTHONPATH=<unset> CUDA_VISIBLE_DEVICES=<n>', the
trainer's '[p0-stage2] OFFICIAL TEST ISOLATED' line and no '[final-eval] running extraction' line; args.txt (dash-padded) = WANT + stop +
Sinkhorn horizon (COCO 45, NUS / Flickr 10) + tag; log.csv epochs 0..stop, every train_* value finite; model_state_dict.pth with its sidecar
(sha, epoch = stop, this path) and the RO readout tensors (free_router.w_c [4,192,768], w_o [4,768,192], no w_v).
cells only: epoch_ckpt holds exactly e004, e009, ..., e059, each with weights, sidecar and args.txt. Endpoints P (COCO e044, NUS / Flickr e009)
and L (e059): stageCPDT/cpdt_verify.expect (sidecar sha = checkpoint sha, epoch, Sinkhorn horizon / init / final = the checkpoint's args.txt,
effective eps = final), sidecar checkpoint_path = this file, stop 59 / lr horizon 60 / budget 60, checkpoint args.txt byte-identical to the
run's args.txt, RO tensors; their shas go into cells_ok.json.
Identity: every PINS_ROTRF.txt entry is rehashed and must match; the 3 RO source files must be pinned at the fixed shas; all 4 command files
must be pinned. smoke_ok.json records the PIN sha and every pinned file sha. gate refuses unless smoke_ok.json is a passing record for THIS
smoke tag and command sha, the smoke run re-checks clean now, the smoke args.txt / log still have the recorded shas, and the identity now
equals the recorded one. cells_ok.json is written only when the identity now also equals the smoke record's.
Writes OUT/<mode>_ok.json (exclusive) only when every check passes; gate writes nothing."""
import csv, glob, hashlib, json, math, os, re, sys
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; T = os.path.join(TD, "stageROT/refit"); CPDT = os.path.join(TD, "stageCPDT")
R = "/home/yschoi/GroundedDNA/result"; WR = "/home/yschoi/gdna_textdiag/result"; SUF = "+bs+64+e+60+proj_lr+0.001"
CMDS = os.path.join(T, "cmds"); PINS = os.path.join(T, "PINS_ROTRF.txt"); WT = "/home/yschoi/gdna_textdiag"
C = "td1_coco_V6c1fK64apG0PSLT10W15CPDRORF"; N = "td1_nus_V6fK64apG0PSCPDRORF"; F = "td1_flickr_V6fK64apG0PSCPDRORF"
SMOKE = f"{F}_smoke1_s42"; CELLS = [f"{x}_N59_s42" for x in (C, N, F)]
SRC_RO = {f"{WT}/config.py": "9d1600ba7b54aa6cb97883eb65f9187cbdf0c2b6215b966d9e4fb1f0ef76b3c4",
          f"{WT}/model_siglip2.py": "ff5c96138c479e69dac25ea14761f562ab6d4405c1ab0c386c4da5e03fe4198f",
          f"{WT}/train_siglip2.py": "b712251934f3f971569d1820e925613f36b906867cc3443826779358b23f968c"}
WANT = {"routing_plan_detach_pool": "True", "use_gumbel_softmax": "False", "hash_target_mode": "siglip_cos", "num_semantic_parts": "5",
        "val_split_ratio": "0.0", "selection_mode": "refit", "final_epoch_eval": "True", "evaluation": "False", "random_seed": "42",
        "epoch": "60", "lr_schedule_horizon": "60", "epoch_checkpoint_every": "5", "free_router": "anchors",
        "free_router_readout": "per_slot_lowrank", "free_router_readout_rank": "192", "routing_sparse_ot_teacher_only": "False"}
HOR = {C: "45", N: "10", F: "10"}; P = {C: 44, N: 9, F: 9}; L = 59; CKPTS = [f"e{e:03d}" for e in range(4, L + 1, 5)]
ENV_RX = re.compile(r"^ENV GDNA_NUM_SEMANTIC_PARTS=5 PYTHONPATH=<unset> CUDA_VISIBLE_DEVICES=\d+$", re.M)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def args_txt(p):
    d = {}
    for ln in open(p):
        m = re.match(r"^(\S+?)-{2,}(\S.*)$", ln.rstrip("\n"))
        if m:
            d[m.group(1)] = m.group(2)
    return d


def stem(tag):
    return next(x for x in (C, N, F) if tag.startswith(x + "_"))


def ro_tensors(ck):
    import torch
    sd = torch.load(ck, map_location="cpu", weights_only=True)
    wc, wo = sd.get("free_router.w_c"), sd.get("free_router.w_o")
    return wc is not None and wo is not None and tuple(wc.shape) == (4, 192, 768) and tuple(wo.shape) == (4, 768, 192) \
        and "free_router.w_v" not in sd


def sidecar_ok(ck, epoch, stop):
    sc = json.load(open(ck + ".runtime.json"))
    return sc.get("checkpoint_sha256") == sha(ck) and int(sc.get("checkpoint_epoch_zero_based", -1)) == epoch \
        and os.path.realpath(str(sc.get("checkpoint_path"))) == os.path.realpath(ck) and int(sc.get("stop_after_epoch", -1)) == stop \
        and int(sc.get("lr_schedule_horizon", -1)) == 60 and int(sc.get("training_epoch_budget", -1)) == 60


def endpoint(d, e, stop, run_args_sha):
    """P / L identity: the reused CPDT endpoint check plus run binding, args identity and the RO tensors."""
    if CPDT not in sys.path:
        sys.path.insert(0, CPDT)
    import cpdt_verify
    ep = os.path.join(d, "epoch_ckpt", f"e{e:03d}"); ck = os.path.join(ep, "model_state_dict.pth"); r = {"epoch": e}
    try:
        r["expect"] = cpdt_verify.expect(ep, e) is not None
    except Exception as ex:  # noqa: BLE001 -- any failure of the reused check is a FAIL with its reason
        r["expect"] = False; r["expect_err"] = f"{type(ex).__name__}: {ex}"[:300]
    try:
        r["sidecar"] = sidecar_ok(ck, e, stop); r["args_same"] = sha(os.path.join(ep, "args.txt")) == run_args_sha; r["ro"] = ro_tensors(ck)
        r.update(ckpt_sha256=sha(ck), sidecar_sha256=sha(ck + ".runtime.json"), args_sha256=sha(os.path.join(ep, "args.txt")))
    except Exception as ex:  # noqa: BLE001
        r["sidecar"] = r["args_same"] = r["ro"] = False; r["err"] = f"{type(ex).__name__}: {ex}"[:300]
    r["ok"] = all(r[k] is True for k in ("expect", "sidecar", "args_same", "ro"))
    return r


def one(tag, stop, out, endpoints):
    r = {"tag": tag}; dirs = glob.glob(os.path.join(R, f"*_{tag}{SUF}"))
    r["one_dir"] = len(dirs) == 1 and not glob.glob(os.path.join(WR, f"*_{tag}+bs+*"))
    if not r["one_dir"]:
        r["ok"] = False; return r
    d = dirs[0]; r["dir"] = d
    try:
        rc = [ln.strip().split("|", 1)[0] for ln in open(os.path.join(out, "cells.txt")) if ln.strip().endswith("|" + tag)]
        r["rc0"] = rc == ["0"]
        log = open(os.path.join(out, tag + ".log"), errors="replace").read(); cmd = os.path.join(CMDS, tag + ".cmd")
        r["cmd_bound"] = ("CMD=" + open(cmd).read().rstrip("\n")) in log.split("\n")
        r["env"] = len(ENV_RX.findall(log)) == 1
        r["isolated"] = "[p0-stage2] OFFICIAL TEST ISOLATED" in log
        r["no_official_eval"] = "[final-eval] running extraction" not in log
        a = args_txt(os.path.join(d, "args.txt"))
        want = dict(WANT, stop_after_epoch=str(stop), sinkhorn_schedule_horizon=HOR[stem(tag)], tag=str([tag]))
        r["args_bad"] = {k: a.get(k) for k, v in want.items() if a.get(k) != v}
        rows = list(csv.DictReader(open(os.path.join(d, "log.csv"))))
        r["epochs"] = [int(float(x["epoch"])) for x in rows]
        r["epochs_ok"] = r["epochs"] == list(range(stop + 1))
        vals = [x[k] for x in rows for k in x if k.startswith("train_") and x[k] not in ("", None)]
        r["finite"] = bool(vals) and all(math.isfinite(float(v)) for v in vals)
        fw = os.path.join(d, "model_state_dict.pth")
        r["final_weights"] = os.path.isfile(fw) and sidecar_ok(fw, stop, stop) and ro_tensors(fw)
        r["shas"] = {"cmd": sha(cmd), "args": sha(os.path.join(d, "args.txt")), "log": sha(os.path.join(out, tag + ".log")), "final": sha(fw)}
        if endpoints:
            ed = os.path.join(d, "epoch_ckpt"); have = sorted(os.listdir(ed)) if os.path.isdir(ed) else []
            r["ckpt_list"] = have == CKPTS and all(os.path.isfile(os.path.join(ed, c, f)) for c in CKPTS
                                                   for f in ("model_state_dict.pth", "model_state_dict.pth.runtime.json", "args.txt"))
            r["P"] = endpoint(d, P[stem(tag)], stop, r["shas"]["args"]); r["L"] = endpoint(d, L, stop, r["shas"]["args"])
    except Exception as ex:  # noqa: BLE001 -- a missing / unreadable record is a FAIL, not a crash
        r["err"] = f"{type(ex).__name__}: {ex}"[:300]; r["ok"] = False; return r
    keys = ["rc0", "cmd_bound", "env", "isolated", "no_official_eval", "epochs_ok", "finite", "final_weights"]
    r["ok"] = all(r[k] for k in keys) and not r["args_bad"] and (not endpoints or (r["ckpt_list"] and r["P"]["ok"] and r["L"]["ok"]))
    return r


def identity():
    ents = [ln.rstrip("\n").split("  ", 1) for ln in open(PINS) if ln.strip()]
    files = {}
    for h, p in ents:
        try:
            files[p] = sha(p)
        except OSError:
            files[p] = None
    bad = sorted(p for h, p in ents if files[p] != h)
    src_bad = sorted(p for p, h in SRC_RO.items() if files.get(p) != h)
    cmd_missing = sorted(t for t in [SMOKE] + CELLS if os.path.join(CMDS, t + ".cmd") not in files)
    ok = not bad and not src_bad and not cmd_missing and len(ents) == len(files)
    return ok, {"pins_sha256": sha(PINS), "files": files}, {"bad": bad, "src_bad": src_bad, "cmd_missing": cmd_missing}


def gate(out):
    """Cells gate: the smoke record must be a passing record of THIS command and source identity (not just a file with the right name)."""
    why = []
    try:
        s = json.load(open(os.path.join(out, "smoke_ok.json")))
    except Exception as ex:  # noqa: BLE001
        print(f"gate: FAIL no readable smoke_ok.json ({type(ex).__name__})"); return 1
    ok_now, ident, det = identity()
    if not ok_now:
        why.append(f"identity now not clean {det}")
    cells = s.get("cells") if isinstance(s, dict) else None
    if not (isinstance(s, dict) and s.get("mode") == "smoke" and isinstance(cells, list) and len(cells) == 1
            and cells[0].get("tag") == SMOKE and cells[0].get("ok") is True):
        why.append("record is not a passing smoke record for " + SMOKE)
    else:
        if cells[0].get("shas", {}).get("cmd") != ident["files"].get(os.path.join(CMDS, SMOKE + ".cmd")):
            why.append("smoke command sha differs from the pinned command")
        if s.get("identity") != ident:
            ch = sorted(p for p in set(ident["files"]) | set((s.get("identity") or {}).get("files", {}))
                        if ident["files"].get(p) != (s.get("identity") or {}).get("files", {}).get(p))
            why.append(f"identity differs (pins_sha {(s.get('identity') or {}).get('pins_sha256')} -> {ident['pins_sha256']}; files {ch})")
        now = one(SMOKE, 1, out, False)
        if not now["ok"]:
            why.append("smoke run does not re-check clean now")
        elif now["shas"] != cells[0].get("shas"):
            why.append("smoke run / log / weights shas differ from the record")
    print("gate:", "PASS" if not why else "FAIL " + "; ".join(why)); return 0 if not why else 1


def main():
    mode, out = sys.argv[1], sys.argv[2]
    if mode == "gate":
        return gate(out)
    if mode == "smoke":
        res = [one(SMOKE, 1, out, False)]
    elif mode == "cells":
        res = [one(t, L, out, True) for t in CELLS]
    else:
        print(__doc__); return 2
    for r in res:
        print(("PASS " if r["ok"] else "FAIL ") + json.dumps({k: v for k, v in r.items() if k not in ("epochs",)}))
    ok_id, ident, det = identity(); ok = all(r["ok"] for r in res) and ok_id
    print(f"identity {'OK' if ok_id else 'FAIL ' + json.dumps(det)} pins_sha256 {ident['pins_sha256']}")
    if mode == "cells":
        try:
            s = json.load(open(os.path.join(os.path.dirname(os.path.abspath(out)), "smoke", "smoke_ok.json")))
            same = s.get("identity") == ident
        except Exception:  # noqa: BLE001
            same = False
        print("identity == smoke record:", same); ok &= same
    if ok:
        with open(os.path.join(out, f"{mode}_ok.json"), "x") as f:
            json.dump({"mode": mode, "cells": res, "identity": ident}, f, indent=1)
    print(f"{mode}: {sum(r['ok'] for r in res)}/{len(res)} pass, identity {'OK' if ok_id else 'FAIL'} -> {'written' if ok else 'not written'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
