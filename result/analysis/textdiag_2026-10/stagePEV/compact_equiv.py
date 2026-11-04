"""Compact-save reload equivalence (2026-11-03): a FULL saved state dict and its stageCK.compact_save.slim() copy, each loaded into a fresh
model exactly as the scorers load (GD.build: strict=False + runtime sidecar), give identical deployment outputs on 32 fixed half-A rows.
  pev_entry.py --pev off -- stagePEV/compact_equiv.py --full_run RUN_DIR_WITH_FULL_CKPT --ids_json RCP.json --out OUT.json"""
import argparse, json, os, shutil, sys, tempfile
TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(TD, "stageGD")); sys.path.insert(0, os.path.join(TD, "stageCK"))
import torch, global_dna as GD, compact_save
ap = argparse.ArgumentParser(); ap.add_argument("--full_run", required=True); ap.add_argument("--ids_json", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
torch.set_grad_enabled(False)
sd = torch.load(os.path.join(a.full_run, "model_state_dict.pth"), map_location="cpu", weights_only=False)
slim = compact_save.slim(sd); tmp = tempfile.mkdtemp(dir=os.path.join(TD, "stagePEV", "smoke"))
for f in os.listdir(a.full_run):
    if f.endswith((".txt", ".json")) or f == "model_state_dict.pth.runtime.json":
        shutil.copy2(os.path.join(a.full_run, f), tmp)
compact_save.ORIG_SAVE(slim, os.path.join(tmp, "model_state_dict.pth"))
import hashlib                                       # the trainer writes the sidecar AFTER saving; mirror that for the slim copy
_sc = os.path.join(tmp, "model_state_dict.pth.runtime.json"); _m = json.load(open(_sc))
_m["checkpoint_sha256"] = hashlib.sha256(open(os.path.join(tmp, "model_state_dict.pth"), "rb").read()).hexdigest()
_m["checkpoint_path"] = os.path.join(tmp, "model_state_dict.pth"); json.dump(_m, open(_sc, "w"), indent=2)
args, mf, *_ = GD.build(a.full_run, "cpu"); _, ms, *_ = GD.build(tmp, "cpu")
trainset, *_r = GD.dataset_and_split(args, a.ids_json); rowsA = _r[4]
smp = [trainset[int(i)] for i in rowsA[:32]]; vt = torch.stack([x["cached_visual_tokens_raw"] for x in smp]); vg = torch.stack([x["cached_visual_global"] for x in smp])
of, os_ = GD.fwd(mf, vt, vg), GD.fwd(ms, vt, vg)
rep = {"full_keys": len(sd), "slim_keys": len(slim), "dropped_keys": len(sd) - len(slim),
       "full_bytes": os.path.getsize(os.path.join(a.full_run, "model_state_dict.pth")), "slim_bytes": os.path.getsize(os.path.join(tmp, "model_state_dict.pth")),
       "outputs_equal": {k: bool(torch.equal(of[k], os_[k])) for k in ("base_indices", "codebook_indices", "quantizer_input", "continuous_code")}}
shutil.rmtree(tmp)
json.dump(rep, open(a.out, "w"), indent=1); print("[compact_equiv]", json.dumps(rep), flush=True)
