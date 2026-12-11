"""(2026-11-25, stage BB D-b) READ-ONLY completion check of the three full text-prefix caches (audit 12:04 completion condition):
rc is checked by the caller; here: meta.json parses, text_positive_controls_pass is true, every gate true, rows / P1_n = N / 4N,
no .partial / FAILED_REPORT, the four arrays with the declared shape and dtype, every source file except meta.json hard-linked (same
inode, same size), and over ALL rows: eos < 16, mask == arange(16) <= eos, BOS first, <|endoftext|> at eos, prefix finite.
Writes one JSON report (argument); touches nothing else."""
import json, math, os, sys

import numpy as np

C = "/home/yschoi/gdna_cache_dense"
SRC = {"flickr25k": "flickr25k_clip_tokens_s1_v6f_pfx10", "nuswide": "nuswide_clip_tokens_s1_v6f_pfx10", "mscoco": "mscoco_clip_tokens_s1_v6c1f_pfx10"}
ARR = {"text_prefix_l10.f16.npy": ("float16", (4, 16, 512)), "text_prefix_mask.bool.npy": ("bool", (4, 16)),
       "text_prefix_eos.i16.npy": ("int16", (4,)), "text_prefix_ids.i32.npy": ("int32", (4, 16))}


def p1_problem(value, cos_min=0.999):
    """(V1, audit 12:36) The P1 minimum must be present, parse as a number, be finite and reach cos_min. Returns a problem string or
    None. v1 of this file used float(value or 'nan') < cos_min, which let a missing / NaN / +inf value through."""
    if value is None:
        return "P1 min missing"
    if isinstance(value, bool):
        return f"P1 min not numeric: {value!r}"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return f"P1 min not numeric: {value!r}"
    if not math.isfinite(x):
        return f"P1 min not finite: {value!r}"
    if x < cos_min:
        return f"P1 min {x!r} < {cos_min}"
    return None


def check(ds):
    src = os.path.join(C, SRC[ds]); out = src + "t"; P = []; r = {"out": out}
    meta = json.load(open(os.path.join(out, "meta.json")))
    smeta = json.load(open(os.path.join(src, "meta.json")))
    n = int(smeta["N"]); r["N"] = n
    pc = meta.get("text_positive_controls") or {}
    v = pc.get("verdict") or {}
    if meta.get("text_positive_controls_pass") is not True: P.append("text_positive_controls_pass not true")
    if not (v and all(v.get(k) is True for k in ("T0_pass", "P0_pass", "P1_pass", "P2_pass", "P3_pass", "PC_pass", "pass"))): P.append(f"verdict {v}")
    if pc.get("rows") != n or pc.get("rows_done") != n or pc.get("P1_n") != 4 * n: P.append(f"rows {pc.get('rows')} / done {pc.get('rows_done')} / P1_n {pc.get('P1_n')} vs N {n}")
    if pc.get("P2_nonfinite"): P.append("P2 nonfinite listed")
    _p1 = p1_problem(pc.get("P1_min_cos_unrounded_repr"))
    if _p1: P.append(_p1)
    if meta.get("text_input") != "clip_text_prefix_l10": P.append("text_input")
    for k in ("visual_input", "positive_controls_pass", "N", "captions_sha256", "text_part_slot_map"):
        if meta.get(k) != smeta.get(k): P.append(f"visual / source meta key {k} not carried")
    left = [f for f in os.listdir(out) if f.endswith(".partial") or f == "FAILED_REPORT.json"]
    if left: P.append(f"leftover {left}")
    for f, (dt, shp) in ARR.items():
        a = np.load(os.path.join(out, f), mmap_mode="r")
        if a.dtype.name != dt or a.shape != (n,) + shp: P.append(f"{f} {a.dtype} {a.shape}")
    linked = meta.get("text_prefix_hard_links_from_source") or []
    expect = sorted(f for f in os.listdir(src) if f != "meta.json")
    if sorted(linked) != expect: P.append("hard-link list != source files")
    bad_ino = [f for f in expect if os.stat(os.path.join(out, f)).st_ino != os.stat(os.path.join(src, f)).st_ino
               or os.path.getsize(os.path.join(out, f)) != os.path.getsize(os.path.join(src, f))]
    if bad_ino: P.append(f"not the same inode / size: {bad_ino}")
    extra = sorted(set(os.listdir(out)) - set(expect) - set(ARR) - {"meta.json"})
    if extra: P.append(f"unexpected entries {extra}")
    eos = np.load(os.path.join(out, "text_prefix_eos.i16.npy")).astype(np.int64)
    mask = np.load(os.path.join(out, "text_prefix_mask.bool.npy")); ids = np.load(os.path.join(out, "text_prefix_ids.i32.npy"))
    if not (eos.min() >= 1 and eos.max() < 16): P.append(f"eos range {eos.min()}..{eos.max()}")
    if not np.array_equal(mask, np.arange(16)[None, None, :] <= eos[..., None]): P.append("mask != arange(16) <= eos")
    if not np.all(ids[..., 0] == 49406): P.append("BOS")
    if not np.all(np.take_along_axis(ids, eos[..., None], -1)[..., 0] == 49407): P.append("token at eos")
    h = np.load(os.path.join(out, "text_prefix_l10.f16.npy"), mmap_mode="r"); fin = True; amax = 0.0
    for s in range(0, n, 1000):
        x = np.asarray(h[s:s + 1000], np.float32); fin &= bool(np.isfinite(x).all()); amax = max(amax, float(np.abs(x).max()))
    if not fin: P.append("prefix non-finite")
    r.update({"problems": P, "complete": not P, "verdict": v, "P1_min_cos_unrounded_repr": pc.get("P1_min_cos_unrounded_repr"),
              "P1_n": pc.get("P1_n"), "P1_maxabs": pc.get("P1_maxabs"), "P0a": pc.get("P0a_maxabs"), "P0b": pc.get("P0b_maxabs"),
              "P0c": pc.get("P0c_get_text_features_maxabs"), "PC": pc.get("PC_sentinel"), "T0_sequences": (pc.get("T0_tokens") or {}).get("sequences"),
              "eos_max": int(eos.max()), "prefix_absmax": amax, "seconds": pc.get("seconds"), "device": pc.get("device"),
              "identity": {"revision": (pc.get("model_identity") or {}).get("revision"), "weight_sha256": (pc.get("model_identity") or {}).get("weight_sha256"),
                           "tokenizer_class": (pc.get("tokenizer_identity") or {}).get("class"), "text_suffix_reference": pc.get("text_suffix_reference")},
              "hard_links": len(linked), "builder_sha256": meta.get("text_built_by_sha256")})
    return r


def main(out_json):
    rep = {ds: check(ds) for ds in SRC}
    rep["all_complete"] = all(rep[ds]["complete"] for ds in SRC)
    json.dump(rep, open(out_json, "x"), indent=1, default=str)
    for ds in SRC:
        x = rep[ds]; print(ds, "complete" if x["complete"] else "INCOMPLETE", x["problems"], "N", x["N"], "P1_n", x["P1_n"], "P1min", x["P1_min_cos_unrounded_repr"],
                           "P0", x["P0a"], x["P0b"], x["P0c"], "links", x["hard_links"], "eos_max", x["eos_max"], "sec", x["seconds"])
    print("ALL_COMPLETE" if rep["all_complete"] else "NOT_COMPLETE"); return 0 if rep["all_complete"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
