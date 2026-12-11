"""Synthetic tests for cleanup_discarded_ckpts_v4.py (v3 tests + T9-T11) on a scratch ROOT (never the real result folder). Usage: synth_tests.py SCRIPT"""
import hashlib, importlib.util, json, os, shutil, sys, tempfile
import torch
SCRIPT = os.path.abspath(sys.argv[1]); BASE = tempfile.mkdtemp(prefix="cl3_", dir=os.path.dirname(os.path.abspath(__file__)))
HFSD = {"vision_model.w": torch.arange(6, dtype=torch.float32).reshape(2, 3), "text_model.u": torch.ones(4, dtype=torch.float16)}
ARGS = "freeze_backbone------True\nbackbone_type------clip\nclip_model_name------openai/clip-vit-base-patch16\nstop_after_epoch------{e}\n"


def mkrun(root, code, end=9, epochs=(4, 9), root_full=True, best=True, root_differs=False):
    rd = os.path.join(root, f"261101+flickr25k_setting1_td1_flickr_{code}_s42+bs+64+e+60+proj_lr+0.001"); os.makedirs(rd)
    open(os.path.join(rd, "args.txt"), "w").write(ARGS.format(e=end))
    slim = {"head.a": torch.randn(3), "codebook.b": torch.randn(2, 2)}
    for e in epochs:
        d = os.path.join(rd, "epoch_ckpt", f"e{e:03d}"); os.makedirs(d)
        torch.save({k: v + e for k, v in slim.items()} if e != end else slim, os.path.join(d, "model_state_dict.pth"))
        json.dump({"checkpoint_epoch_zero_based": e}, open(os.path.join(d, "model_state_dict.pth.runtime.json"), "w"))
    if root_full:
        full = dict(slim); full.update({"backbone.model." + k: v.clone() for k, v in HFSD.items()}); full.update({"visual_encoder.backbone." + k: v.clone() for k, v in HFSD.items()})
        if root_differs:
            full["head.a"] = full["head.a"] + 1
        torch.save(full, os.path.join(rd, "model_state_dict.pth")); json.dump({"checkpoint_epoch_zero_based": end}, open(os.path.join(rd, "model_state_dict.pth.runtime.json"), "w"))
    if best:
        torch.save(slim, os.path.join(rd, "model_state_dict_best.pth"))
    return rd


def load(tag):
    root = os.path.join(BASE, tag, "root"); here = os.path.join(BASE, tag, "here"); os.makedirs(root); os.makedirs(here)
    os.environ["GDNA_CLEANUP_ROOT"] = root; os.environ["GDNA_CLEANUP_HERE"] = here
    spec = importlib.util.spec_from_file_location("cl3_" + tag, SCRIPT); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m._HF.update({"sd": HFSD, "revision": "synthetic"})
    return m, root, here


def planned(m, here):
    m.main(["x", "plan"]); p = os.path.join(here, "plan_v3.json"); return json.load(open(p)), p, hashlib.sha256(open(p, "rb").read()).hexdigest()


def h(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None


R = {}
# T1 normal path: final survives; e004, best and root are removed; rc 0
m, root, here = load("t1"); rd = mkrun(root, "XA_N9"); P, pp, ps = planned(m, here)
rc = m.main(["x", "run", pp, ps]); S = json.load(open(os.path.join(here, "summary_v3.json")))
R["T1 normal: rc 0, status complete, 3 deleted, final kept"] = rc == 0 and S.get("status") == "complete" and S["counts"]["deleted"] == 3 and S["counts"]["failed"] == 0 and os.path.exists(os.path.join(rd, "epoch_ckpt/e009/model_state_dict.pth")) \
    and not os.path.exists(os.path.join(rd, "model_state_dict.pth")) and not os.path.exists(os.path.join(rd, "epoch_ckpt/e004/model_state_dict.pth"))
# T2 root-only survivor: slimmed in place, backbone keys gone, other keys equal
m, root, here = load("t2"); rd = mkrun(root, "XB_N9", epochs=(), best=False); before = torch.load(os.path.join(rd, "model_state_dict.pth")); P, pp, ps = planned(m, here)
rc = m.main(["x", "run", pp, ps]); after = torch.load(os.path.join(rd, "model_state_dict.pth"))
R["T2 root survivor slimmed"] = rc == 0 and set(after) == {"head.a", "codebook.b"} and all(torch.equal(after[k], before[k]) for k in after)
# T3 protected code and no-survivor run: no action at all
m, root, here = load("t3"); a = mkrun(root, "V6c1fK64apG0PSPDTSTC_N44", end=44, epochs=(39, 44)); b = mkrun(root, "XD_N9", epochs=(), root_full=False, best=True)
P, pp, ps = planned(m, here)
R["T3 protected PDTSTC and best-without-survivor untouched (no action planned)"] = P["actions"] == [] and len(P["left_alone"]) == 1 and P["left_alone"][0]["code"] == "XD_N9"
# T4a survivor gone before the run: the run drops out of the fresh plan, nothing is deleted, the drop is counted
m, root, here = load("t4"); rd = mkrun(root, "XE_N9", root_full=False); P, pp, ps = planned(m, here)
os.remove(os.path.join(rd, "epoch_ckpt/e009/model_state_dict.pth")); b0 = h(os.path.join(rd, "model_state_dict_best.pth")); e0 = h(os.path.join(rd, "epoch_ckpt/e004/model_state_dict.pth"))
rc = m.main(["x", "run", pp, ps]); S = json.load(open(os.path.join(here, "summary_v3.json")))
R["T4a survivor gone before the run: nothing deleted, 2 reviewed actions dropped"] = rc == 0 and S["dropped_not_executed"] == 2 and S["executed"] == 0 \
    and h(os.path.join(rd, "model_state_dict_best.pth")) == b0 and h(os.path.join(rd, "epoch_ckpt/e004/model_state_dict.pth")) == e0
# T4b survivor vanishes after the run-time plan (stale plan forced): stop with rc 2 before deleting
m, root, here = load("t4b"); rd = mkrun(root, "XE_N9", root_full=False); P, pp, ps = planned(m, here)
stale = m.plan(); m.plan = lambda: stale
os.remove(os.path.join(rd, "epoch_ckpt/e009/model_state_dict.pth")); b0 = h(os.path.join(rd, "model_state_dict_best.pth")); e0 = h(os.path.join(rd, "epoch_ckpt/e004/model_state_dict.pth"))
rc = m.main(["x", "run", pp, ps])
R["T4b survivor vanishes after the run-time plan: rc 2, nothing deleted"] = rc == 2 and h(os.path.join(rd, "model_state_dict_best.pth")) == b0 and h(os.path.join(rd, "epoch_ckpt/e004/model_state_dict.pth")) == e0
# T5 reload mismatch during slim: rc 2, original kept, temp removed, later actions not run
m, root, here = load("t5"); rd = mkrun(root, "XF_N9", epochs=(), best=False); rd2 = mkrun(root, "XG_N9"); r0 = h(os.path.join(rd, "model_state_dict.pth")); P, pp, ps = planned(m, here)
orig = torch.load
def bad_load(p, *a, **k):
    d = orig(p, *a, **k)
    if os.path.basename(p).startswith(".slim_"):
        d = dict(d); d["head.a"] = d["head.a"] + 1
    return d
m.torch.load = bad_load
rc = m.main(["x", "run", pp, ps]); m.torch.load = orig
R["T5 reload mismatch: rc 2, original kept, no temp left, later run untouched"] = rc == 2 and h(os.path.join(rd, "model_state_dict.pth")) == r0 \
    and not [f for f in os.listdir(rd) if f.startswith(".slim_")] and os.path.exists(os.path.join(rd2, "epoch_ckpt/e004/model_state_dict.pth"))
# T6 root content differs from the final: delete_root stops with rc 2, root kept
m, root, here = load("t6"); rd = mkrun(root, "XH_N9", best=False, root_differs=True); r0 = h(os.path.join(rd, "model_state_dict.pth")); P, pp, ps = planned(m, here)
rc = m.main(["x", "run", pp, ps])
R["T6 root differs from final: rc 2, root kept"] = rc == 2 and h(os.path.join(rd, "model_state_dict.pth")) == r0
# T7 an action not in the reviewed plan: refused before any change
m, root, here = load("t7"); rd = mkrun(root, "XI_N9", best=False); P, pp, ps = planned(m, here)
torch.save({"x": torch.ones(1)}, os.path.join(rd, "model_state_dict_best.pth")); e0 = h(os.path.join(rd, "epoch_ckpt/e004/model_state_dict.pth"))
rc = m.main(["x", "run", pp, ps])
R["T7 new path after review: rc 2, nothing changed"] = rc == 2 and h(os.path.join(rd, "epoch_ckpt/e004/model_state_dict.pth")) == e0 and os.path.exists(os.path.join(rd, "model_state_dict_best.pth"))
# T8 backbone not pretrained: slim refused, rc 2
m, root, here = load("t8"); rd = mkrun(root, "XJ_N9", epochs=(), best=False); p = os.path.join(rd, "model_state_dict.pth"); d = torch.load(p); d["backbone.model.vision_model.w"] = d["backbone.model.vision_model.w"] + 1; torch.save(d, p)
r0 = h(p); P, pp, ps = planned(m, here); rc = m.main(["x", "run", pp, ps])
R["T8 backbone differs from pretrained: rc 2, root kept"] = rc == 2 and h(p) == r0
# T9 corrupted survivor (unreadable): a non-Abort error ends with rc 3, status failed, nothing deleted, in-flight marked uncertain
m, root, here = load("t9"); rd = mkrun(root, "XK_N9", root_full=False); P, pp, ps = planned(m, here)
fp = os.path.join(rd, "epoch_ckpt/e009/model_state_dict.pth"); st = os.stat(fp)
m.verify_survivor_orig = m.verify_survivor
def vs(rd_, path):
    open(path, "wb").write(b"not a checkpoint")
    return m.verify_survivor_orig(rd_, path)
m.verify_survivor = vs
b0 = h(os.path.join(rd, "model_state_dict_best.pth")); e0 = h(os.path.join(rd, "epoch_ckpt/e004/model_state_dict.pth"))
rc = m.main(["x", "run", pp, ps]); S = json.load(open(os.path.join(here, "summary_v3.json"))); L = [json.loads(l) for l in open(os.path.join(here, "actions_v3.jsonl"))]
R["T9 unreadable survivor: rc 3, status failed, nothing deleted, uncertain logged"] = rc == 3 and S["status"] == "failed" and S["rc"] == 3 and S["counts"]["deleted"] == 0 \
    and h(os.path.join(rd, "model_state_dict_best.pth")) == b0 and h(os.path.join(rd, "epoch_ckpt/e004/model_state_dict.pth")) == e0 and any(x.get("result") == "uncertain - check manually" for x in L)
# T10 KeyboardInterrupt inside a delete: rc 130, status interrupted, in-flight uncertain, later actions not run
m, root, here = load("t10"); rd = mkrun(root, "XL_N9", epochs=(4, 9), root_full=True, best=True); P, pp, ps = planned(m, here)
real_remove = m.os.remove; calls = []
def kb(path):
    calls.append(path)
    raise KeyboardInterrupt
m.os.remove = kb
rc = m.main(["x", "run", pp, ps]); m.os.remove = real_remove; S = json.load(open(os.path.join(here, "summary_v3.json"))); L = [json.loads(l) for l in open(os.path.join(here, "actions_v3.jsonl"))]
R["T10 KeyboardInterrupt: rc 130, status interrupted, uncertain logged, no later action"] = rc == 130 and S["status"] == "interrupted" and S["rc"] == 130 and len(calls) == 1 \
    and any(x.get("result") == "uncertain - check manually" and x.get("path") == calls[0] for x in L) and os.path.exists(os.path.join(rd, "model_state_dict.pth"))
# T11 survivor (root) replaced after verification, before slim: rc 2, root not slimmed
m, root, here = load("t11"); rd = mkrun(root, "XM_N9", epochs=(), best=False); P, pp, ps = planned(m, here)
m.verify_survivor_orig = m.verify_survivor
def vs2(rd_, path):
    r = m.verify_survivor_orig(rd_, path); d = torch.load(path); d["head.a"] = d["head.a"] + 1; os.remove(path); torch.save(d, path)    # replaced with different content
    return r
m.verify_survivor = vs2
rc = m.main(["x", "run", pp, ps]); after = torch.load(os.path.join(rd, "model_state_dict.pth"))
R["T11 survivor replaced before slim: rc 2, not slimmed"] = rc == 2 and any("backbone." in k for k in after)
for k, v in R.items():
    print(("PASS " if v else "FAIL ") + k)
shutil.rmtree(BASE)
print("ALL PASS" if all(R.values()) else "SOME FAIL"); sys.exit(0 if all(R.values()) else 1)
