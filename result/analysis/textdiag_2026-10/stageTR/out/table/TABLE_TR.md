# TR table: BU0TPR = BU0 with --routing_adaptive_topp_full_range (Delta = arm - BU0, paired by seed; validation split, trainer in-run eval + training-EMA usage; not a significance test)

## P: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | +0.0098/-0.0079/-0.0043 | -0.0008 | -0.0160 | -0.0021 | 0.6174 / 0.4624 / 0.0031 | T T T T | no harm |
| nus | e009 | -0.0054/+0.0091/+0.0070 | +0.0036 | -0.0071 | +0.0010 | 0.7001 / 0.5602 / 0.0052 | T T T T | no harm |
| flickr | e009 | +0.0005/-0.0065/-0.0041 | -0.0034 | -0.0176 | +0.0073 | 0.7471 / 0.5734 / 0.0375 | T T T T | no harm |

Mechanism (pre-registered direction; not part of the harm verdict):

| item | dataset | epoch | s42/43/44 | status |
|---|---|---|---|---|
| M3 train effective k delta > 0 in all three seeds | coco | e044 | +0.1910/+0.1699/+0.1840 | met |
| M3 val effective k delta > 0 in all three seeds | coco | e044 | +0.2691/+0.3939/+0.4571 | met |
| M2 NUS val fraction keeping all 4 slots > 0 (BU0 = 0 by construction) | nus | e009 | 0.0149/0.0122/0.0127 | met |
| M3 train effective k delta > 0 in all three seeds | nus | e009 | +0.2074/+0.1310/+0.1933 | met |
| M3 val effective k delta > 0 in all three seeds | nus | e009 | +0.3029/+0.2822/+0.3642 | met |
| M3 train effective k delta > 0 in all three seeds | flickr | e009 | +0.2904/+0.3176/+0.3985 | met |
| M3 val effective k delta > 0 in all three seeds | flickr | e009 | +0.3297/+0.3859/+0.4191 | met |

Report only (no expected direction; 'all 4 slots' is logged by the arm only, so BU0 and delta are NA):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e044 | train effective k | 1.9116 | 2.0932 | +0.1910/+0.1699/+0.1840 | +0.1816 |
| coco | e044 | val effective k | 2.9662 | 3.3396 | +0.2691/+0.3939/+0.4571 | +0.3734 |
| coco | e044 | train fraction top-1 | 0.3444 | 0.3079 | -0.0398/-0.0345/-0.0353 | -0.0365 |
| coco | e044 | val fraction top-1 | 0.0536 | 0.0402 | -0.0039/-0.0148/-0.0214 | -0.0134 |
| coco | e044 | train free_plan_agree | 0.4347 | 0.4295 | +0.0136/-0.0084/-0.0207 | -0.0052 |
| coco | e044 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e044 | base_H | 0.9795 | 0.9843 | +0.0086/+0.0096/-0.0037 | +0.0048 |
| coco | e044 | dup | 0.5376 | 0.5536 | +0.0069/+0.0140/+0.0271 | +0.0160 |
| coco | e044 | val codon_joint | 0.2925 | 0.2648 | -0.0251/-0.0453/-0.0125 | -0.0276 |
| coco | e044 | train entropy | 0.5151 | 0.5356 | +0.0221/+0.0377/+0.0017 | +0.0205 |
| coco | e044 | train quant | 0.0255 | 0.0271 | +0.0021/+0.0029/-0.0001 | +0.0016 |
| coco | e044 | train text_code_kl | 0.4656 | 0.4756 | +0.0115/+0.0022/+0.0164 | +0.0100 |
| coco | e044 | train plan distill | 0.7317 | 0.6760 | -0.0749/-0.0510/-0.0411 | -0.0557 |
| coco | e044 | train fraction all 4 slots | NA | 0.0703 | NA/NA/NA | NA |
| coco | e044 | val fraction all 4 slots | NA | 0.5258 | NA/NA/NA | NA |
| coco | e044 | EMA eff. codewords | 53.4396 | 53.5965 | +0.1410/+0.8784/-0.5489 | +0.1568 |
| coco | e044 | EMA worst max ratio | 6.7095 | 7.1599 | +1.6683/-0.8682/+0.5510 | +0.4504 |
| nus | e009 | train effective k | 1.5454 | 1.7226 | +0.2074/+0.1310/+0.1933 | +0.1772 |
| nus | e009 | val effective k | 1.9791 | 2.2955 | +0.3029/+0.2822/+0.3642 | +0.3164 |
| nus | e009 | train fraction top-1 | 0.5055 | 0.4260 | -0.0984/-0.0568/-0.0834 | -0.0795 |
| nus | e009 | val fraction top-1 | 0.2368 | 0.1597 | -0.0732/-0.0628/-0.0951 | -0.0770 |
| nus | e009 | train free_plan_agree | 0.5082 | 0.4976 | -0.0002/-0.0135/-0.0181 | -0.0106 |
| nus | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e009 | base_H | 0.9856 | 0.9785 | -0.0106/-0.0034/-0.0072 | -0.0071 |
| nus | e009 | dup | 0.4398 | 0.4469 | +0.0074/+0.0119/+0.0021 | +0.0071 |
| nus | e009 | val codon_joint | 0.1216 | 0.1232 | +0.0113/-0.0055/-0.0011 | +0.0016 |
| nus | e009 | train entropy | 0.8473 | 0.8486 | -0.0045/+0.0072/+0.0012 | +0.0013 |
| nus | e009 | train quant | 0.0612 | 0.0608 | -0.0009/-0.0017/+0.0013 | -0.0004 |
| nus | e009 | train text_code_kl | 1.0220 | 1.0186 | +0.0019/+0.0318/-0.0439 | -0.0034 |
| nus | e009 | train plan distill | 0.8114 | 0.7538 | -0.0815/-0.0363/-0.0550 | -0.0576 |
| nus | e009 | train fraction all 4 slots | NA | 0.0014 | NA/NA/NA | NA |
| nus | e009 | val fraction all 4 slots | NA | 0.0132 | NA/NA/NA | NA |
| nus | e009 | EMA eff. codewords | 58.7767 | 58.3249 | -0.5712/-0.6137/-0.1705 | -0.4518 |
| nus | e009 | EMA worst max ratio | 3.7640 | 3.5744 | -0.4617/+0.1719/-0.2790 | -0.1896 |
| flickr | e009 | train effective k | 2.3628 | 2.6983 | +0.2904/+0.3176/+0.3985 | +0.3355 |
| flickr | e009 | val effective k | 3.1142 | 3.4924 | +0.3297/+0.3859/+0.4191 | +0.3782 |
| flickr | e009 | train fraction top-1 | 0.1549 | 0.1218 | -0.0233/-0.0278/-0.0481 | -0.0331 |
| flickr | e009 | val fraction top-1 | 0.0325 | 0.0190 | -0.0100/-0.0170/-0.0136 | -0.0135 |
| flickr | e009 | train free_plan_agree | 0.4390 | 0.4301 | -0.0097/-0.0165/-0.0006 | -0.0089 |
| flickr | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e009 | base_H | 0.9634 | 0.9684 | +0.0181/-0.0142/+0.0112 | +0.0050 |
| flickr | e009 | dup | 0.4266 | 0.4442 | +0.0293/+0.0142/+0.0093 | +0.0176 |
| flickr | e009 | val codon_joint | 0.2197 | 0.2178 | -0.0060/+0.0200/-0.0194 | -0.0018 |
| flickr | e009 | train entropy | 0.7936 | 0.8201 | +0.0116/+0.0374/+0.0307 | +0.0266 |
| flickr | e009 | train quant | 0.0574 | 0.0584 | -0.0005/+0.0007/+0.0028 | +0.0010 |
| flickr | e009 | train text_code_kl | 1.0694 | 1.0862 | +0.0012/+0.0521/-0.0027 | +0.0168 |
| flickr | e009 | train plan distill | 0.5495 | 0.4588 | -0.0752/-0.0785/-0.1183 | -0.0907 |
| flickr | e009 | train fraction all 4 slots | NA | 0.2114 | NA/NA/NA | NA |
| flickr | e009 | val fraction all 4 slots | NA | 0.6300 | NA/NA/NA | NA |
| flickr | e009 | EMA eff. codewords | 58.8196 | 58.7694 | -0.0682/-0.1522/+0.0700 | -0.0501 |
| flickr | e009 | EMA worst max ratio | 3.0881 | 2.9967 | +0.0014/+0.1698/-0.4454 | -0.0914 |

## L: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | +0.0066/+0.0005/-0.0142 | -0.0023 | -0.0070 | -0.0021 | 0.6125 / 0.4669 / 0.0031 | T T T T | no harm |
| nus | e059 | -0.0026/+0.0022/-0.0006 | -0.0003 | +0.0054 | +0.0000 | 0.6883 / 0.6075 / 0.0000 | T T T T | no harm |
| flickr | e059 | -0.0043/+0.0046/+0.0066 | +0.0023 | -0.0012 | +0.0010 | 0.7114 / 0.6988 / 0.0010 | T T T T | no harm |

Mechanism (pre-registered direction; not part of the harm verdict):

| item | dataset | epoch | s42/43/44 | status |
|---|---|---|---|---|
| M3 train effective k delta > 0 in all three seeds | coco | e059 | +0.1851/+0.1649/+0.1633 | met |
| M3 val effective k delta > 0 in all three seeds | coco | e059 | +0.2886/+0.3556/+0.4548 | met |
| M2 NUS val fraction keeping all 4 slots > 0 (BU0 = 0 by construction) | nus | e059 | 0.0058/0.0055/0.0054 | met |
| M3 train effective k delta > 0 in all three seeds | nus | e059 | +0.1181/+0.1366/+0.1204 | met |
| M3 val effective k delta > 0 in all three seeds | nus | e059 | +0.2515/+0.2822/+0.2692 | met |
| M3 train effective k delta > 0 in all three seeds | flickr | e059 | +0.1483/+0.1846/+0.1177 | met |
| M3 val effective k delta > 0 in all three seeds | flickr | e059 | +0.3349/+0.3836/+0.3491 | met |

Report only (no expected direction; 'all 4 slots' is logged by the arm only, so BU0 and delta are NA):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e059 | train effective k | 1.8906 | 2.0617 | +0.1851/+0.1649/+0.1633 | +0.1711 |
| coco | e059 | val effective k | 2.9707 | 3.3371 | +0.2886/+0.3556/+0.4548 | +0.3663 |
| coco | e059 | train fraction top-1 | 0.3553 | 0.3192 | -0.0415/-0.0378/-0.0292 | -0.0362 |
| coco | e059 | val fraction top-1 | 0.0517 | 0.0394 | -0.0043/-0.0103/-0.0224 | -0.0123 |
| coco | e059 | train free_plan_agree | 0.4360 | 0.4326 | +0.0138/-0.0035/-0.0204 | -0.0034 |
| coco | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e059 | base_H | 0.9811 | 0.9811 | -0.0013/+0.0031/-0.0018 | -0.0000 |
| coco | e059 | dup | 0.5331 | 0.5400 | +0.0043/+0.0019/+0.0147 | +0.0070 |
| coco | e059 | val codon_joint | 0.3167 | 0.2913 | -0.0340/-0.0521/+0.0098 | -0.0254 |
| coco | e059 | train entropy | 0.4847 | 0.4997 | +0.0357/+0.0356/-0.0264 | +0.0150 |
| coco | e059 | train quant | 0.0224 | 0.0239 | +0.0012/+0.0039/-0.0007 | +0.0015 |
| coco | e059 | train text_code_kl | 0.4393 | 0.4533 | +0.0424/+0.0044/-0.0049 | +0.0140 |
| coco | e059 | train plan distill | 0.7377 | 0.6839 | -0.0714/-0.0543/-0.0358 | -0.0538 |
| coco | e059 | train fraction all 4 slots | NA | 0.0649 | NA/NA/NA | NA |
| coco | e059 | val fraction all 4 slots | NA | 0.5218 | NA/NA/NA | NA |
| coco | e059 | EMA eff. codewords | 53.1086 | 53.4784 | -0.2181/+0.9517/+0.3758 | +0.3698 |
| coco | e059 | EMA worst max ratio | 6.8181 | 6.4779 | +2.6871/-2.2884/-1.4190 | -0.3401 |
| nus | e059 | train effective k | 1.4056 | 1.5306 | +0.1181/+0.1366/+0.1204 | +0.1250 |
| nus | e059 | val effective k | 1.8175 | 2.0851 | +0.2515/+0.2822/+0.2692 | +0.2677 |
| nus | e059 | train fraction top-1 | 0.6190 | 0.5521 | -0.0606/-0.0780/-0.0621 | -0.0669 |
| nus | e059 | val fraction top-1 | 0.3257 | 0.2388 | -0.0780/-0.0989/-0.0838 | -0.0869 |
| nus | e059 | train free_plan_agree | 0.5511 | 0.5422 | -0.0054/-0.0126/-0.0087 | -0.0089 |
| nus | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e059 | base_H | 0.9854 | 0.9820 | -0.0048/-0.0070/+0.0015 | -0.0034 |
| nus | e059 | dup | 0.3925 | 0.3872 | +0.0129/-0.0123/-0.0167 | -0.0054 |
| nus | e059 | val codon_joint | 0.2010 | 0.1972 | -0.0001/+0.0027/-0.0141 | -0.0039 |
| nus | e059 | train entropy | 0.6232 | 0.6168 | -0.0001/+0.0010/-0.0202 | -0.0064 |
| nus | e059 | train quant | 0.0395 | 0.0386 | -0.0039/+0.0013/-0.0000 | -0.0009 |
| nus | e059 | train text_code_kl | 0.7001 | 0.7009 | -0.0194/+0.0177/+0.0042 | +0.0008 |
| nus | e059 | train plan distill | 0.8143 | 0.7752 | -0.0420/-0.0422/-0.0331 | -0.0391 |
| nus | e059 | train fraction all 4 slots | NA | 0.0008 | NA/NA/NA | NA |
| nus | e059 | val fraction all 4 slots | NA | 0.0056 | NA/NA/NA | NA |
| nus | e059 | EMA eff. codewords | 55.3012 | 55.5954 | -0.3972/+0.8251/+0.4549 | +0.2943 |
| nus | e059 | EMA worst max ratio | 4.5250 | 4.7358 | -0.0800/+0.2800/+0.4322 | +0.2108 |
| flickr | e059 | train effective k | 1.8057 | 1.9558 | +0.1483/+0.1846/+0.1177 | +0.1502 |
| flickr | e059 | val effective k | 2.6777 | 3.0336 | +0.3349/+0.3836/+0.3491 | +0.3559 |
| flickr | e059 | train fraction top-1 | 0.3884 | 0.3544 | -0.0331/-0.0462/-0.0227 | -0.0340 |
| flickr | e059 | val fraction top-1 | 0.0771 | 0.0594 | -0.0099/-0.0235/-0.0196 | -0.0177 |
| flickr | e059 | train free_plan_agree | 0.4986 | 0.4914 | +0.0041/-0.0131/-0.0126 | -0.0072 |
| flickr | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e059 | base_H | 0.9706 | 0.9737 | +0.0042/+0.0031/+0.0022 | +0.0032 |
| flickr | e059 | dup | 0.3012 | 0.3024 | +0.0158/-0.0069/-0.0053 | +0.0012 |
| flickr | e059 | val codon_joint | 0.4486 | 0.4675 | +0.0071/+0.0448/+0.0046 | +0.0189 |
| flickr | e059 | train entropy | 0.4200 | 0.4028 | -0.0306/-0.0148/-0.0063 | -0.0172 |
| flickr | e059 | train quant | 0.0198 | 0.0181 | -0.0038/-0.0016/+0.0003 | -0.0017 |
| flickr | e059 | train text_code_kl | 0.6210 | 0.6492 | +0.0537/-0.0004/+0.0311 | +0.0281 |
| flickr | e059 | train plan distill | 0.7108 | 0.6718 | -0.0559/-0.0352/-0.0258 | -0.0390 |
| flickr | e059 | train fraction all 4 slots | NA | 0.0457 | NA/NA/NA | NA |
| flickr | e059 | val fraction all 4 slots | NA | 0.3374 | NA/NA/NA | NA |
| flickr | e059 | EMA eff. codewords | 55.4684 | 55.0983 | -0.5132/+0.3441/-0.9414 | -0.3702 |
| flickr | e059 | EMA worst max ratio | 4.1348 | 4.8017 | +0.9032/+0.8461/+0.2514 | +0.6669 |

