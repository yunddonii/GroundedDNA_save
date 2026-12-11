"""Item 4 (user order 2026-12-06 #4, review with supervision): how unequal are codeword norms in CURRENT-BU0? If every codeword in a
codebook had the same norm, cosine-argmax and Euclidean-argmin of a token would coincide (argmin ||z-c||^2 = argmax z.c - ||c||^2/2).
Reads quantizer.codebooks + cluster_size from saved BU0 checkpoints (s42-44, P and L); no forward. Active = cluster_size > 1e-3."""
import torch, glob, numpy as np
TAGS = {"coco": "mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15BU0_N59", "nus": "nuswide_setting1_td1_nus_V6fK64apG0PSBU0_N59",
        "flickr": "flickr25k_setting1_td1_flickr_V6fK64apG0PSBU0_N59"}
P = {"coco": 44, "nus": 9, "flickr": 9}
for ds, tag in TAGS.items():
    for s in (42, 43, 44):
        for ep in (P[ds], 59):
            p = glob.glob(f"/home/yschoi/GroundedDNA/result/*{tag}_s{s}+*/epoch_ckpt/e{ep:03d}/model_state_dict.pth")[0]
            sd = torch.load(p, map_location="cpu", weights_only=False); sd = sd.get("model_state_dict", sd)
            C = sd["quantizer.codebooks"].double(); n = sd["quantizer.cluster_size"].double()
            row = []
            for m in range(5):
                a = n[m] > 1e-3; nm = C[m][a].norm(dim=-1)
                row.append(f"slot{m} n={int(a.sum())} norm {nm.mean():.3f} cv {float(nm.std() / nm.mean()):.3f} max/min {float(nm.max() / nm.min()):.2f}")
            print(f"{ds} s{s} e{ep:03d}: " + " | ".join(row))
