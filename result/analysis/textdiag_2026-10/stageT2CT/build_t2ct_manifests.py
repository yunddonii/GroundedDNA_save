"""T2CT reference manifests for the later gates (2026-11-29; PREREGISTRATION_T2CT §3 G-nest / G-reuse + AMEND1 F2). Files only:
existence + sha256 of every reference file the later gates compare against. No model forward, no scoring. Writes once (refuses to
overwrite). The gate-1 runner does not read these; they fix the references BEFORE any T2CT cell exists.

  manifests/GNEST_REF_MANIFEST_v2.json (v2, AMEND2; this builder now writes only this file): for each (ds, s) in 3 x {42, 43, 44}:
      the CURB tag, the expected random_seed / val_split_seed, the past CURRENT reference run (the SR attempt-2 CURRENT entries), its
      args.txt / log.csv / config.pt and epoch checkpoints e004..eP (+ runtime sidecars) with sha256, P = 44 / 9 / 9, the comparison
      scope (TCX nest gate N1-N5 up to P; args: only path / date / tag / stop_after_epoch differ, random_seed = s and val_split_seed = 42
      equal) and the EXACT expected new keys with values per entry (gnest() below). The v1 file GNEST_REF_MANIFEST.json (built by the
      v1 builder, kept as pre_ea_review/build_t2ct_manifests.py.v1_*.txt; its 6 + 1 new-key declaration is superseded by AMEND2) and
      GREUSE_MANIFEST.json (built by the v1 builder; unchanged) are kept and not rebuilt.
  manifests/GREUSE_MANIFEST.json     : for each (ds, s): the CPD-B run (TCX BASE N59) with its command file, args.txt, log.csv, config.pt,
      epoch checkpoints at the P / L / early endpoints (+ sidecars) and the TCX scoring SR code npz at those endpoints (the fixed outputs
      the new top1 extractor must reproduce bitwise, q_dna / g_dna), with sha256.
A missing file is recorded as missing and makes the manifest's 'complete' false (the later gate then stops; no substitute baseline)."""
import hashlib
import json
import os
import re
import sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = "/home/yschoi/GroundedDNA/result"
SUF = "+bs+64+e+60+proj_lr+0.001"
DS = {"coco": ("mscoco", "V6c1fK64apG0PSLT10W15", 44, "261031", [4, 19, 44, 59]),
      "nus": ("nuswide", "V6fK64apG0PS", 9, "261022", [4, 9, 59]),
      "flickr": ("flickr25k", "V6fK64apG0PS", 9, "261022", [4, 9, 59])}
SEEDS = (42, 43, 44)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rec(p):
    return {"path": p, "sha256": sha(p) if os.path.isfile(p) else None, "exists": os.path.isfile(p)}


def run_files(d, epochs):
    files = {k: rec(os.path.join(d, k)) for k in ("args.txt", "log.csv", "config.pt")}
    for e in epochs:
        E = f"e{e:03d}"
        for k in ("model_state_dict.pth", "model_state_dict.pth.runtime.json"):
            files[f"epoch_ckpt/{E}/{k}"] = rec(os.path.join(d, "epoch_ckpt", E, k))
    return files


def arg_values(p):
    d = {}
    for line in open(p):
        m = re.match(r"^([A-Za-z0-9_]+)-", line.rstrip("\n"))
        if m:
            d[m.group(1)] = line.rstrip("\n")[len(m.group(1)):].lstrip("-")
    return d


def gnest():
    """(v2, AMEND2) the expected NEW keys of CUR-B(ds, s) against the historical CURRENT(ds, s) args.txt are fixed per entry with exact
    value strings: every key the same-tree TCX BASE run XB(ds, s) wrote that the historical reference lacks, with XB's value, except
    routing_plan_detach_pool = False (CUR-B has no CPD flag), plus codon_input_mix = top1. Any other new key, missing key, other value
    or seed difference fails G-nest."""
    ent = []
    for ds, (dn, recipe, P, date, _) in DS.items():
        for s in SEEDS:
            ref = os.path.join(RES, f"{date}+{dn}_setting1_td1_{ds}_{recipe}_N{P}_s{s}{SUF}")
            xb = os.path.join(RES, f"261128+{dn}_setting1_td1_{ds}_{recipe}CPDXB_N59_s{s}{SUF}", "args.txt")
            rv, xv = arg_values(os.path.join(ref, "args.txt")), arg_values(xb)
            new = {k: xv[k] for k in sorted(set(xv) - set(rv))}
            if "routing_plan_detach_pool" in new:
                new["routing_plan_detach_pool"] = "False"
            new["codon_input_mix"] = "top1"
            ent.append({"dataset": ds, "seed": s, "curb_tag": f"td1_{ds}_{recipe}CURB_N59_s{s}", "upto": P,
                        "expect": {"random_seed": str(s), "val_split_seed": "42"},
                        "reference_run": ref, "reference_exists": os.path.isdir(ref),
                        "expected_new_keys": new, "expected_new_keys_source": rec(xb),
                        "files": run_files(ref, range(4, P + 1, 5))})
    return {"gate": "G-nest (CUR-B vs past CURRENT)", "version": 2,
            "scope": "TCX nest gate N1-N5 up to P; args per AMEND1 F2 + AMEND2 (exact new keys and values per entry)",
            "args_allowed_differences": ["save_result_path", "save_log_path", "save_model_state_path", "date", "tag", "stop_after_epoch"],
            "entries": ent}


def greuse():
    ent = []
    for ds, (dn, recipe, P, _, eps) in DS.items():
        for s in SEEDS:
            run = os.path.join(RES, f"261128+{dn}_setting1_td1_{ds}_{recipe}CPDXB_N59_s{s}{SUF}")
            codes = {f"e{e:03d}": rec(os.path.join(TD, "stageTCX", "score", "out", "codes", ds, f"e{e:03d}", f"BASE_{ds}_s{s}.npz"))
                     for e in eps}
            ent.append({"dataset": ds, "seed": s, "cpdb_tag": f"td1_{ds}_{recipe}CPDXB_N59_s{s}", "endpoints": eps,
                        "run": run, "run_exists": os.path.isdir(run),
                        "command": rec(os.path.join(TD, "stageTCX", "cmds", f"td1_{ds}_{recipe}CPDXB_N59_s{s}.cmd")),
                        "files": run_files(run, eps), "tcx_sr_codes": codes})
    return {"gate": "G-reuse (CPD-B = TCX BASE N59, reused)",
            "training_source": "PINS_TCX core five (config, dataloaders, loss, model, train) = the T2CT snapshot base byte for byte",
            "bridge": "re-score with the new top1 extractor on the same population; q_dna / g_dna must equal tcx_sr_codes bitwise; "
                      "otherwise stop that comparison and report (no substitute baseline, no extra training)",
            "entries": ent}


def main():
    os.makedirs(os.path.join(HERE, "manifests"), exist_ok=True)
    # (v2, AMEND2) only the G-nest manifest is rebuilt, under a new name; GNEST_REF_MANIFEST.json (v1) and GREUSE_MANIFEST.json stay.
    for name, fn in (("GNEST_REF_MANIFEST_v2.json", gnest),):
        p = os.path.join(HERE, "manifests", name)
        if os.path.exists(p):
            print(f"{p} exists; refusing")
            return 1
        m = fn()
        missing = [(e["dataset"], e["seed"], k) for e in m["entries"] for k, v in
                   list(e["files"].items()) + list(e.get("tcx_sr_codes", {}).items()) if not v["exists"]]
        missing += [(e["dataset"], e["seed"], "command") for e in m["entries"] if "command" in e and not e["command"]["exists"]]
        missing += [(e["dataset"], e["seed"], "xb args") for e in m["entries"] if "expected_new_keys_source" in e
                    and not e["expected_new_keys_source"]["exists"]]
        m["missing"] = missing
        m["complete"] = not missing and all(e.get("reference_exists", e.get("run_exists")) for e in m["entries"])
        with open(p, "x") as f:
            json.dump(m, f, indent=1)
        print(f"{name}: entries {len(m['entries'])}, complete {m['complete']}, missing {len(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
