"""RGS8 completion check (2026-11-03; rgs8_source_review_20261103.txt): final-epoch parent vs RGS8 checkpoint, per dataset — are all
non-free_router parameters / buffers and every quantizer (codebook / EMA) tensor bit-identical? (Same method as the 1-epoch smoke comparison.)
A mismatch is reported with the differing keys and their max |diff|; nothing is inferred from it.
  compare_final_state.py --seed 42 --out OUT.json"""
import argparse, glob, json, os
import torch

R = "/home/yschoi/GroundedDNA/result"
PAIRS = {"coco_T10W15": ("td1_coco_V6c1fK64apG0PSLT10W15_N44", "td1_coco_V6c1fK64apG0PSLT10W15RGS8_N44", "e044"),
         "nus_base": ("td1_nus_V6fK64apG0PS_N9", "td1_nus_V6fK64apG0PSRGS8_N9", "e009"),
         "flickr25k_base": ("td1_flickr_V6fK64apG0PS_N9", "td1_flickr_V6fK64apG0PSRGS8_N9", "e009")}


def one(tag, s, ep):
    m = glob.glob(f"{R}/*_{tag}_s{s}+bs+64+e+60+proj_lr+0.001")
    assert len(m) == 1, (tag, m)
    return os.path.join(m[0], "epoch_ckpt", ep, "model_state_dict.pth")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--out", required=True); a = ap.parse_args()
    res = {}
    for g, (pt, rt, ep) in PAIRS.items():
        pp, rp = one(pt, a.seed, ep), one(rt, a.seed, ep)
        P = torch.load(pp, map_location="cpu", weights_only=False); Q = torch.load(rp, map_location="cpu", weights_only=False)
        keys = sorted(set(P) | set(Q)); only = [k for k in keys if (k in P) != (k in Q)]
        diff = {k: float((P[k].float() - Q[k].float()).abs().max()) if P[k].shape == Q[k].shape else "shape" for k in keys if k in P and k in Q and not torch.equal(P[k], Q[k])}
        nonfr = {k: v for k, v in diff.items() if not k.startswith("free_router")}
        quant = [k for k in keys if "quantizer" in k]
        res[g] = {"parent": pp, "rgs8": rp, "keys": len(keys), "keys_in_one_only": only, "differing": len(diff),
                  "differing_free_router": sum(k.startswith("free_router") for k in diff), "non_free_router_differing": len(nonfr),
                  "non_free_router_differing_examples": dict(list(sorted(nonfr.items()))[:12]),
                  "quantizer_keys": len(quant), "quantizer_all_equal": all(k in P and k in Q and torch.equal(P[k], Q[k]) for k in quant)}
        r = res[g]
        print(f"{g}: keys {r['keys']}, differing {r['differing']} (free_router {r['differing_free_router']}, other {r['non_free_router_differing']}), "
              f"quantizer/EMA {r['quantizer_keys']} all equal {r['quantizer_all_equal']}, keys in one only {len(only)}", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
