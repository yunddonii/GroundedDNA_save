"""Per-row DB codes for the PEV pair split / merge readings (2026-11-03). Run through pev_entry.py with the run's own mode (--pev off for
the CURRENT parent):  pev_entry.py --pev off|mean|lse -- stagePEV/pev_codes.py --result_dir EPOCH_DIR --ids_json RCP.json --out OUT.npz
Caption-free deployment encoding (the scorers' extraction path) of every opt_train DB row in stored order (ids hash-checked):
codebook_indices [N,5], RAW [N,15], BIOG [N,15]."""
import argparse, os, sys

TD = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(TD, "stageGD"))
import numpy as np, torch                                   # noqa: E402
import global_dna as GD                                     # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--result_dir", required=True); ap.add_argument("--ids_json", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    torch.set_grad_enabled(False)
    args, model, *_ = GD.build(a.result_dir, "cpu")
    trainset, opt, A_, B_, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    ld = torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, [int(i) for i in opt]), batch_size=args.batch_size, shuffle=False, num_workers=0)
    db = GD.EX.encode_split(model, ld, "cpu", split_name="pev-codes")
    raw = db["base_indices"].astype(np.int64)
    np.savez(a.out, cbi=db["codebook_indices"].astype(np.int64), raw=raw, biog=GD.batch_global_first(raw.astype(np.int8)).astype(np.int64),
             rows=np.asarray(opt, dtype=np.int64), ids=np.array(str(ids)))
    print("[pev_codes]", a.out, raw.shape, flush=True)


if __name__ == "__main__":
    main()
