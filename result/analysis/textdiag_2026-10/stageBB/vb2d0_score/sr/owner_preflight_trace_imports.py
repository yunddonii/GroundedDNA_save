"""Owner preflight (read-only; no forward, no encode, no output in any stage folder): the imports of stageSR/sr_codes.py's setup for ONE
suffix-model entry (same imports, model build, checkpoint load, apply_inference_epoch, load_dataset as sr_codes.main lines 99-131), then
sr_codes.imported_sources() compared with the PIN's source allowlist. Run under the same BIOG wrapper as the real extraction."""
import argparse, importlib.util, json, os, sys
ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--pins_json", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
WT = "/home/yschoi/gdna_textdiag"
spec = importlib.util.spec_from_file_location("sr_codes_for_trace", os.path.join(WT, "result/analysis/textdiag_2026-10/stageSR/sr_codes.py"))
SC = importlib.util.module_from_spec(spec); spec.loader.exec_module(SC)
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts"))
import numpy as np  # noqa
import torch
import model_siglip2 as MS
import dataloaders as DL
import train_siglip2 as TR
import extraction_siglip2 as EX  # noqa
from dna_utils.runtime_state import apply_inference_epoch
from slot_role_probe import parse_args_txt
from evaluation_siglip2 import resolve_map_at_r, evaluate_retrieval  # noqa
from torch.utils.data import Subset  # noqa
from val_split import carve_val_indices, get_train_labels
wrapper = SC.verify_biog_wrapper(MS.SigLIP2SemanticOTModel.forward, MS.__file__)
args = parse_args_txt(os.path.join(a.result_dir, "args.txt"))
args.device = "cpu"; args.lambda_mec = 0.0
model = MS.SigLIP2SemanticOTModel(args)
ckpt = os.path.join(a.result_dir, "model_state_dict.pth")
res = model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False)
bad = [k for k in res.missing_keys if "backbone." not in k]
assert not bad and not res.unexpected_keys, (bad[:5], res.unexpected_keys[:5])
apply_inference_epoch(model, ckpt, args)
trainset, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=TR.get_transform("train"),
                                 test_transform=TR.get_transform("test"), load_train=True, load_database=False, load_test=False,
                                 return_index=True, return_paired_aug_img=True, qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None),
                                 siglip2_feature_cache_dir=args.siglip2_feature_cache_dir, force_pixel_decode=False)
opt_idx, val_idx, _ = carve_val_indices(get_train_labels(trainset), ratio=float(args.val_split_ratio), seed=int(getattr(args, "val_split_seed", 42)))
item = trainset[int(val_idx[0])]                                   # one item through the dataset (prefix cache read path), no model call
imp = SC.imported_sources()
pinned = json.load(open(a.pins_json))["sources"]
missing = sorted(p for p in imp if p not in pinned)
differ = sorted(p for p in imp if p in pinned and pinned[p] != imp[p])
out = {"result_dir": a.result_dir, "wrapper_mode": wrapper.get("mode"), "n_imported": len(imp), "n_pinned_sources": len(pinned),
       "not_pinned": missing, "hash_differs": differ, "n_query": int(len(val_idx)), "n_gallery": int(len(opt_idx)),
       "suffix_module": type(getattr(model, "clip_vision_suffix", None)).__name__, "forward_called": False}
json.dump(out, open(a.out, "x"), indent=1)
print(json.dumps({k: out[k] for k in ("wrapper_mode", "n_imported", "not_pinned", "hash_differs", "n_query", "n_gallery", "suffix_module")}))
