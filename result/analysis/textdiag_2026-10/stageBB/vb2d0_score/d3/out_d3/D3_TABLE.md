# D3 relative parameter shift (CLIP suffix blocks 10-11 vs pretrained 57c216476eef)

D3 observation: relative parameter shift of CLIP suffix blocks 10-11 vs the verified pretrained snapshot; not a function change, not depth evidence, not Auto-RGN.

rel = ||theta-theta0||/||theta0|| pooled over the part; radial < 0 = shrink along theta0; orth = change of direction.

## Endpoints

| arm | dataset | epoch | part | rel | radial | orth_rel | rel block10 | rel block11 | rel matrices | max abs | changed / numel |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FZ | flickr25k | 9 | vision | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 14175744 |
| FZ | nuswide | 9 | vision | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 14175744 |
| FZ | mscoco | 44 | vision | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 14175744 |
| VB2 | flickr25k | 9 | vision | 0.102404 | -0.0328774 | 0.0969832 | 0.0859518 | 0.139211 | 0.314498 | 0.00735449 | 14175744 / 14175744 |
| VB2 | nuswide | 9 | vision | 0.1762 | -0.0596883 | 0.165782 | 0.148728 | 0.238037 | 0.54085 | 0.0150371 | 14175744 / 14175744 |
| VB2 | mscoco | 44 | vision | 0.320902 | -0.127296 | 0.294574 | 0.272281 | 0.430977 | 0.978094 | 0.0634408 | 14175744 / 14175744 |
| VB2D0 | flickr25k | 9 | vision | 0.00897788 | -9.34077e-05 | 0.00897739 | 0.00758824 | 0.0121105 | 0.0275792 | 0.0038519 | 14175725 / 14175744 |
| VB2D0 | nuswide | 9 | vision | 0.0125114 | -8.74499e-05 | 0.0125111 | 0.0111351 | 0.0158092 | 0.0384474 | 0.0054559 | 14175728 / 14175744 |
| VB2D0 | mscoco | 44 | vision | 0.0271494 | -0.000113677 | 0.0271491 | 0.0243703 | 0.0338816 | 0.0834336 | 0.0157535 | 14175740 / 14175744 |

## Trajectory (every saved epoch checkpoint, endpoints included; secondary)

| arm | dataset | epoch | part | rel | radial | orth_rel | max abs |
|---|---|---|---|---|---|---|---|
| FZ | flickr25k | 9 | vision | 0 | 0 | 0 | 0 |
| FZ | nuswide | 9 | vision | 0 | 0 | 0 | 0 |
| FZ | mscoco | 44 | vision | 0 | 0 | 0 | 0 |
| VB2 | flickr25k | 9 | vision | 0.102404 | -0.0328774 | 0.0969832 | 0.00735449 |
| VB2 | nuswide | 9 | vision | 0.1762 | -0.0596883 | 0.165782 | 0.0150371 |
| VB2 | mscoco | 44 | vision | 0.320902 | -0.127296 | 0.294574 | 0.0634408 |
| VB2D0 | flickr25k | 9 | vision | 0.00897788 | -9.34077e-05 | 0.00897739 | 0.0038519 |
| VB2D0 | nuswide | 9 | vision | 0.0125114 | -8.74499e-05 | 0.0125111 | 0.0054559 |
| VB2D0 | mscoco | 44 | vision | 0.0271494 | -0.000113677 | 0.0271491 | 0.0157535 |

## Per-family (endpoints, block all)

| arm | dataset | part | family | rel | radial | orth_rel |
|---|---|---|---|---|---|---|
| FZ | flickr25k | vision | attn_qkv | 0 | 0 | 0 |
| FZ | flickr25k | vision | attn_out | 0 | 0 | 0 |
| FZ | flickr25k | vision | mlp_fc1 | 0 | 0 | 0 |
| FZ | flickr25k | vision | mlp_fc2 | 0 | 0 | 0 |
| FZ | flickr25k | vision | ln1 | 0 | 0 | 0 |
| FZ | flickr25k | vision | ln2 | 0 | 0 | 0 |
| FZ | nuswide | vision | attn_qkv | 0 | 0 | 0 |
| FZ | nuswide | vision | attn_out | 0 | 0 | 0 |
| FZ | nuswide | vision | mlp_fc1 | 0 | 0 | 0 |
| FZ | nuswide | vision | mlp_fc2 | 0 | 0 | 0 |
| FZ | nuswide | vision | ln1 | 0 | 0 | 0 |
| FZ | nuswide | vision | ln2 | 0 | 0 | 0 |
| FZ | mscoco | vision | attn_qkv | 0 | 0 | 0 |
| FZ | mscoco | vision | attn_out | 0 | 0 | 0 |
| FZ | mscoco | vision | mlp_fc1 | 0 | 0 | 0 |
| FZ | mscoco | vision | mlp_fc2 | 0 | 0 | 0 |
| FZ | mscoco | vision | ln1 | 0 | 0 | 0 |
| FZ | mscoco | vision | ln2 | 0 | 0 | 0 |
| VB2 | flickr25k | vision | attn_qkv | 0.257937 | -0.194233 | 0.16972 |
| VB2 | flickr25k | vision | attn_out | 0.235928 | -0.19734 | 0.129301 |
| VB2 | flickr25k | vision | mlp_fc1 | 0.233126 | -0.150514 | 0.178027 |
| VB2 | flickr25k | vision | mlp_fc2 | 0.2964 | -0.267965 | 0.12668 |
| VB2 | flickr25k | vision | ln1 | 0.0046375 | -0.0036546 | 0.00285488 |
| VB2 | flickr25k | vision | ln2 | 0.00270009 | -0.00195661 | 0.00186068 |
| VB2 | nuswide | vision | attn_qkv | 0.442686 | -0.348257 | 0.273291 |
| VB2 | nuswide | vision | attn_out | 0.41672 | -0.357615 | 0.213932 |
| VB2 | nuswide | vision | mlp_fc1 | 0.395722 | -0.26945 | 0.289814 |
| VB2 | nuswide | vision | mlp_fc2 | 0.515536 | -0.48349 | 0.178928 |
| VB2 | nuswide | vision | ln1 | 0.00966422 | -0.00766937 | 0.00588031 |
| VB2 | nuswide | vision | ln2 | 0.00564343 | -0.00410728 | 0.00387022 |
| VB2 | mscoco | vision | attn_qkv | 0.808871 | -0.684703 | 0.430644 |
| VB2 | mscoco | vision | attn_out | 0.860929 | -0.782255 | 0.359549 |
| VB2 | mscoco | vision | mlp_fc1 | 0.677196 | -0.52118 | 0.432396 |
| VB2 | mscoco | vision | mlp_fc2 | 0.958476 | -0.949465 | 0.131122 |
| VB2 | mscoco | vision | ln1 | 0.0402637 | -0.0327245 | 0.0234579 |
| VB2 | mscoco | vision | ln2 | 0.0237269 | -0.0175494 | 0.0159683 |
| VB2D0 | flickr25k | vision | attn_qkv | 0.0271352 | -0.000289449 | 0.0271337 |
| VB2D0 | flickr25k | vision | attn_out | 0.0207211 | 0.000862889 | 0.0207032 |
| VB2D0 | flickr25k | vision | mlp_fc1 | 0.0208855 | -0.000380778 | 0.020882 |
| VB2D0 | flickr25k | vision | mlp_fc2 | 0.0198704 | -0.000544587 | 0.019863 |
| VB2D0 | flickr25k | vision | ln1 | 0.000434473 | 0.000133231 | 0.000413541 |
| VB2D0 | flickr25k | vision | ln2 | 0.000241799 | -0.000112831 | 0.00021386 |
| VB2D0 | nuswide | vision | attn_qkv | 0.0364627 | -0.000385028 | 0.0364607 |
| VB2D0 | nuswide | vision | attn_out | 0.027362 | 0.000640585 | 0.0273545 |
| VB2D0 | nuswide | vision | mlp_fc1 | 0.030202 | -0.000414268 | 0.0301991 |
| VB2D0 | nuswide | vision | mlp_fc2 | 0.028076 | -0.000666223 | 0.0280681 |
| VB2D0 | nuswide | vision | ln1 | 0.000419639 | 0.000115696 | 0.000403375 |
| VB2D0 | nuswide | vision | ln2 | 0.000251825 | -7.67854e-05 | 0.000239833 |
| VB2D0 | mscoco | vision | attn_qkv | 0.0759064 | -0.000682211 | 0.0759033 |
| VB2D0 | mscoco | vision | attn_out | 0.0561196 | 0.000450236 | 0.0561178 |
| VB2D0 | mscoco | vision | mlp_fc1 | 0.0684159 | -0.00104249 | 0.068408 |
| VB2D0 | mscoco | vision | mlp_fc2 | 0.0606439 | -0.00146002 | 0.0606263 |
| VB2D0 | mscoco | vision | ln1 | 0.000783025 | 0.000437198 | 0.000649605 |
| VB2D0 | mscoco | vision | ln2 | 0.00067728 | -8.14991e-05 | 0.000672358 |
