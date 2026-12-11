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
| VTB2 | flickr25k | 9 | vision | 0.102267 | -0.0328399 | 0.0968509 | 0.0858833 | 0.138941 | 0.314075 | 0.00755708 | 14175744 / 14175744 |
| VTB2 | flickr25k | 9 | text | 0.0918916 | -0.031871 | 0.0861877 | 0.0857265 | 0.0991466 | 0.274868 | 0.00700974 | 6304768 / 6304768 |
| VTB2 | nuswide | 9 | vision | 0.176114 | -0.0596617 | 0.165701 | 0.14866 | 0.237914 | 0.540587 | 0.0150454 | 14175744 / 14175744 |
| VTB2 | nuswide | 9 | text | 0.180371 | -0.0646022 | 0.168405 | 0.169269 | 0.193511 | 0.539336 | 0.01472 | 6304768 / 6304768 |
| VTB2 | mscoco | 44 | vision | 0.320998 | -0.127331 | 0.294663 | 0.272343 | 0.431142 | 0.978385 | 0.0634379 | 14175744 / 14175744 |
| VTB2 | mscoco | 44 | text | 0.330831 | -0.141015 | 0.299272 | 0.309275 | 0.356249 | 0.979574 | 0.0630858 | 6304768 / 6304768 |

## Trajectory (every saved epoch checkpoint, endpoints included; secondary)

| arm | dataset | epoch | part | rel | radial | orth_rel | max abs |
|---|---|---|---|---|---|---|---|
| FZ | flickr25k | 4 | vision | 0 | 0 | 0 | 0 |
| FZ | flickr25k | 9 | vision | 0 | 0 | 0 | 0 |
| FZ | nuswide | 4 | vision | 0 | 0 | 0 | 0 |
| FZ | nuswide | 9 | vision | 0 | 0 | 0 | 0 |
| FZ | mscoco | 4 | vision | 0 | 0 | 0 | 0 |
| FZ | mscoco | 9 | vision | 0 | 0 | 0 | 0 |
| FZ | mscoco | 14 | vision | 0 | 0 | 0 | 0 |
| FZ | mscoco | 19 | vision | 0 | 0 | 0 | 0 |
| FZ | mscoco | 24 | vision | 0 | 0 | 0 | 0 |
| FZ | mscoco | 29 | vision | 0 | 0 | 0 | 0 |
| FZ | mscoco | 34 | vision | 0 | 0 | 0 | 0 |
| FZ | mscoco | 39 | vision | 0 | 0 | 0 | 0 |
| FZ | mscoco | 44 | vision | 0 | 0 | 0 | 0 |
| VB2 | flickr25k | 4 | vision | 0.055905 | -0.0173939 | 0.0531302 | 0.00382192 |
| VB2 | flickr25k | 9 | vision | 0.102404 | -0.0328774 | 0.0969832 | 0.00735449 |
| VB2 | nuswide | 4 | vision | 0.103626 | -0.0335089 | 0.0980587 | 0.00766206 |
| VB2 | nuswide | 9 | vision | 0.1762 | -0.0596883 | 0.165782 | 0.0150371 |
| VB2 | mscoco | 4 | vision | 0.0986279 | -0.0318583 | 0.0933408 | 0.00734663 |
| VB2 | mscoco | 9 | vision | 0.169544 | -0.0572511 | 0.159585 | 0.0143747 |
| VB2 | mscoco | 14 | vision | 0.219701 | -0.0767493 | 0.205859 | 0.0213838 |
| VB2 | mscoco | 19 | vision | 0.254972 | -0.0915406 | 0.237973 | 0.0283933 |
| VB2 | mscoco | 24 | vision | 0.279534 | -0.102724 | 0.259975 | 0.0354028 |
| VB2 | mscoco | 29 | vision | 0.296459 | -0.111234 | 0.2748 | 0.0424123 |
| VB2 | mscoco | 34 | vision | 0.307985 | -0.117813 | 0.284561 | 0.0494218 |
| VB2 | mscoco | 39 | vision | 0.315741 | -0.123027 | 0.290786 | 0.0564313 |
| VB2 | mscoco | 44 | vision | 0.320902 | -0.127296 | 0.294574 | 0.0634408 |
| VTB2 | flickr25k | 4 | vision | 0.0558511 | -0.0173797 | 0.0530782 | 0.00388196 |
| VTB2 | flickr25k | 4 | text | 0.0487934 | -0.016564 | 0.0458959 | 0.00350672 |
| VTB2 | flickr25k | 9 | vision | 0.102267 | -0.0328399 | 0.0968509 | 0.00755708 |
| VTB2 | flickr25k | 9 | text | 0.0918916 | -0.031871 | 0.0861877 | 0.00700974 |
| VTB2 | nuswide | 4 | vision | 0.103602 | -0.033502 | 0.0980354 | 0.0076704 |
| VTB2 | nuswide | 4 | text | 0.103088 | -0.0354393 | 0.0968048 | 0.00735998 |
| VTB2 | nuswide | 9 | vision | 0.176114 | -0.0596617 | 0.165701 | 0.0150454 |
| VTB2 | nuswide | 9 | text | 0.180371 | -0.0646022 | 0.168405 | 0.01472 |
| VTB2 | mscoco | 4 | vision | 0.0986839 | -0.0318746 | 0.0933945 | 0.00734353 |
| VTB2 | mscoco | 4 | text | 0.0859479 | -0.0300705 | 0.0805158 | 0.00700974 |
| VTB2 | mscoco | 9 | vision | 0.169672 | -0.0572921 | 0.159707 | 0.0143714 |
| VTB2 | mscoco | 9 | text | 0.156391 | -0.0564794 | 0.145837 | 0.0140193 |
| VTB2 | mscoco | 14 | vision | 0.219859 | -0.0768018 | 0.206008 | 0.0213809 |
| VTB2 | mscoco | 14 | text | 0.210292 | -0.07821 | 0.195208 | 0.0210288 |
| VTB2 | mscoco | 19 | vision | 0.255132 | -0.0915956 | 0.238123 | 0.0283904 |
| VTB2 | mscoco | 19 | text | 0.250455 | -0.0956542 | 0.231469 | 0.0280383 |
| VTB2 | mscoco | 24 | vision | 0.279672 | -0.102772 | 0.260104 | 0.0353999 |
| VTB2 | mscoco | 24 | text | 0.279608 | -0.109411 | 0.257313 | 0.0350478 |
| VTB2 | mscoco | 29 | vision | 0.296577 | -0.111277 | 0.27491 | 0.0424094 |
| VTB2 | mscoco | 29 | text | 0.300272 | -0.120181 | 0.275172 | 0.0420573 |
| VTB2 | mscoco | 34 | vision | 0.308099 | -0.117854 | 0.284667 | 0.0494189 |
| VTB2 | mscoco | 34 | text | 0.314615 | -0.128662 | 0.287104 | 0.0490668 |
| VTB2 | mscoco | 39 | vision | 0.315842 | -0.123064 | 0.290881 | 0.0564284 |
| VTB2 | mscoco | 39 | text | 0.324391 | -0.135458 | 0.294756 | 0.0560763 |
| VTB2 | mscoco | 44 | vision | 0.320998 | -0.127331 | 0.294663 | 0.0634379 |
| VTB2 | mscoco | 44 | text | 0.330831 | -0.141015 | 0.299272 | 0.0630858 |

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
| VTB2 | flickr25k | vision | attn_qkv | 0.25774 | -0.194075 | 0.169602 |
| VTB2 | flickr25k | vision | attn_out | 0.235174 | -0.196689 | 0.128919 |
| VTB2 | flickr25k | vision | mlp_fc1 | 0.233011 | -0.150456 | 0.177924 |
| VTB2 | flickr25k | vision | mlp_fc2 | 0.29569 | -0.26746 | 0.126087 |
| VTB2 | flickr25k | vision | ln1 | 0.00463604 | -0.00365454 | 0.00285257 |
| VTB2 | flickr25k | vision | ln2 | 0.00270008 | -0.00195662 | 0.00186067 |
| VTB2 | flickr25k | text | attn_qkv | 0.227162 | -0.17666 | 0.142808 |
| VTB2 | flickr25k | text | attn_out | 0.185273 | -0.161275 | 0.0911954 |
| VTB2 | flickr25k | text | mlp_fc1 | 0.197107 | -0.127185 | 0.150582 |
| VTB2 | flickr25k | text | mlp_fc2 | 0.262762 | -0.245676 | 0.0932041 |
| VTB2 | flickr25k | text | ln1 | 0.00409381 | -0.00317498 | 0.00258432 |
| VTB2 | flickr25k | text | ln2 | 0.00408771 | -0.00310483 | 0.00265883 |
| VTB2 | nuswide | vision | attn_qkv | 0.442445 | -0.348065 | 0.273145 |
| VTB2 | nuswide | vision | attn_out | 0.416141 | -0.357111 | 0.213646 |
| VTB2 | nuswide | vision | mlp_fc1 | 0.395631 | -0.269392 | 0.289744 |
| VTB2 | nuswide | vision | mlp_fc2 | 0.515267 | -0.483264 | 0.17876 |
| VTB2 | nuswide | vision | ln1 | 0.00966299 | -0.00766928 | 0.00587839 |
| VTB2 | nuswide | vision | ln2 | 0.00564333 | -0.00410727 | 0.00387008 |
| VTB2 | nuswide | text | attn_qkv | 0.437448 | -0.352729 | 0.258733 |
| VTB2 | nuswide | text | attn_out | 0.407419 | -0.365009 | 0.180995 |
| VTB2 | nuswide | text | mlp_fc1 | 0.371726 | -0.248157 | 0.276764 |
| VTB2 | nuswide | text | mlp_fc2 | 0.538071 | -0.507845 | 0.177802 |
| VTB2 | nuswide | text | ln1 | 0.00860098 | -0.00666647 | 0.00543462 |
| VTB2 | nuswide | text | ln2 | 0.00850319 | -0.00651629 | 0.0054628 |
| VTB2 | mscoco | vision | attn_qkv | 0.809002 | -0.684826 | 0.430694 |
| VTB2 | mscoco | vision | attn_out | 0.86147 | -0.782832 | 0.35959 |
| VTB2 | mscoco | vision | mlp_fc1 | 0.677211 | -0.521192 | 0.432404 |
| VTB2 | mscoco | vision | mlp_fc2 | 0.959028 | -0.950038 | 0.131005 |
| VTB2 | mscoco | vision | ln1 | 0.0402659 | -0.0327247 | 0.0234614 |
| VTB2 | mscoco | vision | ln2 | 0.023727 | -0.0175494 | 0.0159683 |
| VTB2 | mscoco | text | attn_qkv | 0.82377 | -0.714314 | 0.410308 |
| VTB2 | mscoco | text | attn_out | 0.878908 | -0.832137 | 0.282892 |
| VTB2 | mscoco | text | mlp_fc1 | 0.651976 | -0.498273 | 0.420473 |
| VTB2 | mscoco | text | mlp_fc2 | 0.959582 | -0.947775 | 0.150064 |
| VTB2 | mscoco | text | ln1 | 0.0348721 | -0.0284878 | 0.0201123 |
| VTB2 | mscoco | text | ln2 | 0.0350106 | -0.0278097 | 0.0212688 |
