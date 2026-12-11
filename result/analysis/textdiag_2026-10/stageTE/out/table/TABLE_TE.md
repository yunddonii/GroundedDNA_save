# TE table: BU0TEAD / BU0TEAU / BU0TEBD / BU0TEBU = BU0 with ONE end of the top-p window moved by one step (a down / a up / b down / b up; Delta = arm - BU0, paired by seed; validation split, trainer in-run eval + training-EMA usage; P and L are two epochs of the same runs; arms never pooled; not a significance test)

Windows: BU0 {'coco': ('0.6', '0.95'), 'nus': ('0.4', '0.8'), 'flickr': ('0.6', '0.95')}; BU0TEAD {'coco': ('0.55', '0.95'), 'nus': ('0.35', '0.8'), 'flickr': ('0.55', '0.95')}; BU0TEAU {'coco': ('0.65', '0.95'), 'nus': ('0.45', '0.8'), 'flickr': ('0.65', '0.95')}; BU0TEBD {'coco': ('0.6', '0.9'), 'nus': ('0.4', '0.75'), 'flickr': ('0.6', '0.9')}; BU0TEBU {'coco': ('0.6', '0.99'), 'nus': ('0.4', '0.85'), 'flickr': ('0.6', '0.99')}

## BU0TEAD P: **harm on flickr**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | +0.0132/-0.0080/-0.0071 | -0.0006 | +0.0110 | -0.0010 | 0.6174 / 0.4624 / 0.0031 | T T T T | no harm |
| nus | e009 | -0.0025/+0.0132/-0.0095 | +0.0004 | -0.0019 | -0.0010 | 0.7001 / 0.5602 / 0.0052 | T T T T | no harm |
| flickr | e009 | -0.0071/-0.0110/-0.0090 | -0.0090 | +0.0230 | +0.0000 | 0.7471 / 0.5734 / 0.0375 | F F T T | harm |

Layer 1 sparsity (BU0TEAD; pre-registered direction: k down, one-slot up; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e044 | -0.2011/-0.1655/-0.1076 | +0.0239/+0.0221/+0.0115 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | coco | e044 | -0.0769/-0.0805/-0.1007 | +0.0336/+0.0374/+0.0471 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e009 | -0.1335/-0.2045/-0.0431 | +0.0768/+0.1008/+0.0305 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e009 | -0.0319/-0.0907/-0.0573 | +0.0268/+0.0620/+0.0417 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e009 | -0.2177/-0.1886/-0.1253 | +0.0199/+0.0164/+0.0117 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | flickr | e009 | -0.1467/-0.1288/-0.0645 | +0.0482/+0.0362/+0.0165 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e044 | train effective k | 1.9116 | 1.8256 | -0.0769/-0.0805/-0.1007 | -0.0860 |
| coco | e044 | val effective k | 2.9662 | 2.8082 | -0.2011/-0.1655/-0.1076 | -0.1581 |
| coco | e044 | train one-slot share | 0.3444 | 0.3838 | +0.0336/+0.0374/+0.0471 | +0.0394 |
| coco | e044 | val one-slot share | 0.0536 | 0.0728 | +0.0239/+0.0221/+0.0115 | +0.0191 |
| coco | e044 | train free_plan_agree | 0.4347 | 0.4447 | +0.0141/+0.0099/+0.0061 | +0.0100 |
| coco | e044 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e044 | base_H | 0.9795 | 0.9804 | +0.0030/-0.0011/+0.0008 | +0.0009 |
| coco | e044 | dup | 0.5376 | 0.5266 | -0.0084/-0.0099/-0.0148 | -0.0110 |
| coco | e044 | val codon_joint | 0.2925 | 0.2778 | -0.0091/-0.0279/-0.0069 | -0.0146 |
| coco | e044 | train entropy | 0.5151 | 0.5284 | +0.0345/+0.0240/-0.0186 | +0.0133 |
| coco | e044 | train quant | 0.0255 | 0.0264 | +0.0039/+0.0003/-0.0015 | +0.0009 |
| coco | e044 | train text_code_kl | 0.4656 | 0.4513 | +0.0086/-0.0142/-0.0374 | -0.0143 |
| coco | e044 | train plan distill | 0.7317 | 0.7536 | +0.0149/+0.0163/+0.0346 | +0.0219 |
| coco | e044 | EMA eff. codewords | 53.4396 | 54.0709 | +0.5465/+1.6166/-0.2694 | +0.6312 |
| coco | e044 | EMA worst max ratio | 6.7095 | 5.0516 | -0.8953/-2.7701/-1.3083 | -1.6579 |
| nus | e009 | train effective k | 1.5454 | 1.4854 | -0.0319/-0.0907/-0.0573 | -0.0600 |
| nus | e009 | val effective k | 1.9791 | 1.8520 | -0.1335/-0.2045/-0.0431 | -0.1271 |
| nus | e009 | train one-slot share | 0.5055 | 0.5490 | +0.0268/+0.0620/+0.0417 | +0.0435 |
| nus | e009 | val one-slot share | 0.2368 | 0.3061 | +0.0768/+0.1008/+0.0305 | +0.0693 |
| nus | e009 | train free_plan_agree | 0.5082 | 0.5176 | +0.0124/+0.0148/+0.0011 | +0.0094 |
| nus | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e009 | base_H | 0.9856 | 0.9845 | +0.0042/-0.0037/-0.0037 | -0.0011 |
| nus | e009 | dup | 0.4398 | 0.4417 | +0.0087/-0.0049/+0.0019 | +0.0019 |
| nus | e009 | val codon_joint | 0.1216 | 0.1283 | +0.0135/+0.0092/-0.0025 | +0.0067 |
| nus | e009 | train entropy | 0.8473 | 0.8373 | -0.0191/-0.0088/-0.0021 | -0.0100 |
| nus | e009 | train quant | 0.0612 | 0.0610 | -0.0007/-0.0013/+0.0015 | -0.0002 |
| nus | e009 | train text_code_kl | 1.0220 | 1.0047 | -0.0018/-0.0013/-0.0488 | -0.0173 |
| nus | e009 | train plan distill | 0.8114 | 0.8296 | +0.0024/+0.0255/+0.0267 | +0.0182 |
| nus | e009 | EMA eff. codewords | 58.7767 | 58.5660 | -0.5607/+0.3477/-0.4189 | -0.2107 |
| nus | e009 | EMA worst max ratio | 3.7640 | 3.5189 | -0.1132/-0.4245/-0.1976 | -0.2451 |
| flickr | e009 | train effective k | 2.3628 | 2.2495 | -0.1467/-0.1288/-0.0645 | -0.1133 |
| flickr | e009 | val effective k | 3.1142 | 2.9370 | -0.2177/-0.1886/-0.1253 | -0.1772 |
| flickr | e009 | train one-slot share | 0.1549 | 0.1885 | +0.0482/+0.0362/+0.0165 | +0.0336 |
| flickr | e009 | val one-slot share | 0.0325 | 0.0485 | +0.0199/+0.0164/+0.0117 | +0.0160 |
| flickr | e009 | train free_plan_agree | 0.4390 | 0.4410 | +0.0011/-0.0066/+0.0114 | +0.0020 |
| flickr | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e009 | base_H | 0.9634 | 0.9702 | +0.0128/-0.0060/+0.0139 | +0.0069 |
| flickr | e009 | dup | 0.4266 | 0.4036 | -0.0049/-0.0189/-0.0453 | -0.0230 |
| flickr | e009 | val codon_joint | 0.2197 | 0.2275 | +0.0128/-0.0004/+0.0111 | +0.0078 |
| flickr | e009 | train entropy | 0.7936 | 0.7958 | -0.0159/+0.0133/+0.0094 | +0.0022 |
| flickr | e009 | train quant | 0.0574 | 0.0575 | -0.0026/+0.0009/+0.0021 | +0.0001 |
| flickr | e009 | train text_code_kl | 1.0694 | 1.0707 | +0.0232/+0.0136/-0.0329 | +0.0013 |
| flickr | e009 | train plan distill | 0.5495 | 0.5880 | +0.0527/+0.0519/+0.0112 | +0.0386 |
| flickr | e009 | EMA eff. codewords | 58.8196 | 58.7314 | -0.0374/+0.0654/-0.2924 | -0.0881 |
| flickr | e009 | EMA worst max ratio | 3.0881 | 3.5195 | +0.6002/-0.4241/+1.1181 | +0.4314 |

## BU0TEAD L: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | +0.0092/+0.0039/-0.0199 | -0.0023 | +0.0055 | -0.0021 | 0.6125 / 0.4669 / 0.0031 | T T T T | no harm |
| nus | e059 | -0.0096/+0.0004/-0.0132 | -0.0075 | +0.0086 | +0.0010 | 0.6883 / 0.6075 / 0.0000 | T T T T | no harm |
| flickr | e059 | -0.0216/+0.0038/+0.0067 | -0.0037 | +0.0059 | -0.0010 | 0.7114 / 0.6988 / 0.0010 | T T T T | no harm |

Layer 1 sparsity (BU0TEAD; pre-registered direction: k down, one-slot up; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e059 | -0.2094/-0.1934/-0.1081 | +0.0258/+0.0249/+0.0114 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | coco | e059 | -0.0817/-0.0632/-0.0947 | +0.0347/+0.0291/+0.0436 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e059 | -0.0723/-0.1094/-0.0550 | +0.0415/+0.0670/+0.0367 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e059 | -0.0355/-0.0458/-0.0285 | +0.0289/+0.0370/+0.0236 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e059 | -0.1157/-0.1082/-0.1092 | +0.0220/+0.0188/+0.0233 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | flickr | e059 | -0.0864/-0.0566/-0.0552 | +0.0419/+0.0337/+0.0273 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e059 | train effective k | 1.8906 | 1.8108 | -0.0817/-0.0632/-0.0947 | -0.0798 |
| coco | e059 | val effective k | 2.9707 | 2.8004 | -0.2094/-0.1934/-0.1081 | -0.1703 |
| coco | e059 | train one-slot share | 0.3553 | 0.3911 | +0.0347/+0.0291/+0.0436 | +0.0358 |
| coco | e059 | val one-slot share | 0.0517 | 0.0724 | +0.0258/+0.0249/+0.0114 | +0.0207 |
| coco | e059 | train free_plan_agree | 0.4360 | 0.4491 | +0.0186/+0.0179/+0.0031 | +0.0132 |
| coco | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e059 | base_H | 0.9811 | 0.9828 | +0.0025/-0.0016/+0.0041 | +0.0017 |
| coco | e059 | dup | 0.5331 | 0.5276 | -0.0074/-0.0129/+0.0039 | -0.0055 |
| coco | e059 | val codon_joint | 0.3167 | 0.3073 | -0.0243/-0.0197/+0.0157 | -0.0094 |
| coco | e059 | train entropy | 0.4847 | 0.4928 | +0.0332/+0.0135/-0.0224 | +0.0081 |
| coco | e059 | train quant | 0.0224 | 0.0227 | +0.0015/+0.0001/-0.0006 | +0.0003 |
| coco | e059 | train text_code_kl | 0.4393 | 0.4247 | +0.0182/-0.0207/-0.0415 | -0.0146 |
| coco | e059 | train plan distill | 0.7377 | 0.7550 | +0.0172/+0.0025/+0.0320 | +0.0172 |
| coco | e059 | EMA eff. codewords | 53.1086 | 53.2992 | +0.0198/+1.1860/-0.6340 | +0.1906 |
| coco | e059 | EMA worst max ratio | 6.8181 | 5.6681 | -0.0436/-1.7581/-1.6480 | -1.1499 |
| nus | e059 | train effective k | 1.4056 | 1.3690 | -0.0355/-0.0458/-0.0285 | -0.0366 |
| nus | e059 | val effective k | 1.8175 | 1.7386 | -0.0723/-0.1094/-0.0550 | -0.0789 |
| nus | e059 | train one-slot share | 0.6190 | 0.6488 | +0.0289/+0.0370/+0.0236 | +0.0299 |
| nus | e059 | val one-slot share | 0.3257 | 0.3740 | +0.0415/+0.0670/+0.0367 | +0.0484 |
| nus | e059 | train free_plan_agree | 0.5511 | 0.5629 | +0.0057/+0.0171/+0.0125 | +0.0118 |
| nus | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e059 | base_H | 0.9854 | 0.9862 | +0.0000/+0.0023/-0.0000 | +0.0008 |
| nus | e059 | dup | 0.3925 | 0.3839 | -0.0093/-0.0102/-0.0065 | -0.0086 |
| nus | e059 | val codon_joint | 0.2010 | 0.1941 | -0.0065/-0.0046/-0.0098 | -0.0069 |
| nus | e059 | train entropy | 0.6232 | 0.6371 | -0.0111/+0.0357/+0.0170 | +0.0138 |
| nus | e059 | train quant | 0.0395 | 0.0404 | -0.0023/+0.0019/+0.0031 | +0.0009 |
| nus | e059 | train text_code_kl | 0.7001 | 0.6677 | -0.0628/-0.0286/-0.0058 | -0.0324 |
| nus | e059 | train plan distill | 0.8143 | 0.8153 | +0.0085/-0.0042/-0.0014 | +0.0010 |
| nus | e059 | EMA eff. codewords | 55.3012 | 55.4569 | -0.1492/+0.3215/+0.2949 | +0.1557 |
| nus | e059 | EMA worst max ratio | 4.5250 | 4.0599 | -1.3921/+0.2119/-0.2153 | -0.4652 |
| flickr | e059 | train effective k | 1.8057 | 1.7396 | -0.0864/-0.0566/-0.0552 | -0.0661 |
| flickr | e059 | val effective k | 2.6777 | 2.5666 | -0.1157/-0.1082/-0.1092 | -0.1111 |
| flickr | e059 | train one-slot share | 0.3884 | 0.4227 | +0.0419/+0.0337/+0.0273 | +0.0343 |
| flickr | e059 | val one-slot share | 0.0771 | 0.0984 | +0.0220/+0.0188/+0.0233 | +0.0214 |
| flickr | e059 | train free_plan_agree | 0.4986 | 0.5035 | +0.0109/+0.0005/+0.0032 | +0.0049 |
| flickr | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e059 | base_H | 0.9706 | 0.9749 | -0.0041/+0.0035/+0.0134 | +0.0043 |
| flickr | e059 | dup | 0.3012 | 0.2953 | +0.0138/-0.0151/-0.0162 | -0.0059 |
| flickr | e059 | val codon_joint | 0.4486 | 0.4498 | -0.0191/+0.0442/-0.0216 | +0.0011 |
| flickr | e059 | train entropy | 0.4200 | 0.4191 | +0.0117/-0.0175/+0.0030 | -0.0009 |
| flickr | e059 | train quant | 0.0198 | 0.0204 | +0.0003/-0.0014/+0.0027 | +0.0005 |
| flickr | e059 | train text_code_kl | 0.6210 | 0.6097 | +0.0267/-0.0601/-0.0007 | -0.0113 |
| flickr | e059 | train plan distill | 0.7108 | 0.7302 | +0.0220/+0.0276/+0.0086 | +0.0194 |
| flickr | e059 | EMA eff. codewords | 55.4684 | 55.3018 | -0.1789/-0.4641/+0.1431 | -0.1666 |
| flickr | e059 | EMA worst max ratio | 4.1348 | 4.3030 | +0.0559/+0.4871/-0.0384 | +0.1682 |

## BU0TEAU P: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | +0.0005/+0.0081/+0.0045 | +0.0044 | -0.0026 | -0.0031 | 0.6174 / 0.4624 / 0.0031 | T T T T | no harm |
| nus | e009 | -0.0128/+0.0047/-0.0014 | -0.0032 | -0.0024 | +0.0031 | 0.7001 / 0.5602 / 0.0052 | T T T T | no harm |
| flickr | e009 | +0.0038/-0.0086/+0.0065 | +0.0006 | -0.0054 | +0.0031 | 0.7471 / 0.5734 / 0.0375 | T T T T | no harm |

Layer 1 sparsity (BU0TEAU; pre-registered direction: k up, one-slot down; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e044 | +0.0635/+0.0705/+0.0480 | -0.0084/-0.0063/-0.0053 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | coco | e044 | +0.0996/+0.0665/+0.0670 | -0.0419/-0.0242/-0.0278 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e009 | +0.0436/+0.0714/+0.1702 | -0.0179/-0.0260/-0.0716 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e009 | +0.0565/+0.0527/+0.0612 | -0.0340/-0.0391/-0.0374 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e009 | +0.0608/+0.0663/+0.0998 | -0.0014/-0.0090/-0.0017 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | flickr | e009 | +0.1251/+0.0950/+0.0919 | -0.0251/-0.0185/-0.0178 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e044 | train effective k | 1.9116 | 1.9893 | +0.0996/+0.0665/+0.0670 | +0.0777 |
| coco | e044 | val effective k | 2.9662 | 3.0269 | +0.0635/+0.0705/+0.0480 | +0.0607 |
| coco | e044 | train one-slot share | 0.3444 | 0.3131 | -0.0419/-0.0242/-0.0278 | -0.0313 |
| coco | e044 | val one-slot share | 0.0536 | 0.0470 | -0.0084/-0.0063/-0.0053 | -0.0067 |
| coco | e044 | train free_plan_agree | 0.4347 | 0.4462 | +0.0186/+0.0036/+0.0124 | +0.0115 |
| coco | e044 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e044 | base_H | 0.9795 | 0.9797 | +0.0027/+0.0028/-0.0051 | +0.0002 |
| coco | e044 | dup | 0.5376 | 0.5403 | -0.0060/+0.0124/+0.0014 | +0.0026 |
| coco | e044 | val codon_joint | 0.2925 | 0.2677 | -0.0241/-0.0327/-0.0174 | -0.0247 |
| coco | e044 | train entropy | 0.5151 | 0.5466 | +0.0521/+0.0222/+0.0204 | +0.0315 |
| coco | e044 | train quant | 0.0255 | 0.0277 | +0.0036/+0.0011/+0.0019 | +0.0022 |
| coco | e044 | train text_code_kl | 0.4656 | 0.4852 | +0.0177/+0.0027/+0.0381 | +0.0195 |
| coco | e044 | train plan distill | 0.7317 | 0.6922 | -0.0466/-0.0316/-0.0403 | -0.0395 |
| coco | e044 | EMA eff. codewords | 53.4396 | 54.4107 | +0.4448/+1.6342/+0.8342 | +0.9711 |
| coco | e044 | EMA worst max ratio | 6.7095 | 5.8523 | +0.0864/-3.4095/+0.7513 | -0.8573 |
| nus | e009 | train effective k | 1.5454 | 1.6022 | +0.0565/+0.0527/+0.0612 | +0.0568 |
| nus | e009 | val effective k | 1.9791 | 2.0741 | +0.0436/+0.0714/+0.1702 | +0.0951 |
| nus | e009 | train one-slot share | 0.5055 | 0.4687 | -0.0340/-0.0391/-0.0374 | -0.0368 |
| nus | e009 | val one-slot share | 0.2368 | 0.1982 | -0.0179/-0.0260/-0.0716 | -0.0385 |
| nus | e009 | train free_plan_agree | 0.5082 | 0.4969 | +0.0040/-0.0091/-0.0288 | -0.0113 |
| nus | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e009 | base_H | 0.9856 | 0.9832 | +0.0049/-0.0071/-0.0049 | -0.0024 |
| nus | e009 | dup | 0.4398 | 0.4422 | -0.0190/+0.0188/+0.0073 | +0.0024 |
| nus | e009 | val codon_joint | 0.1216 | 0.1256 | +0.0091/+0.0023/+0.0008 | +0.0041 |
| nus | e009 | train entropy | 0.8473 | 0.8446 | -0.0188/+0.0024/+0.0083 | -0.0027 |
| nus | e009 | train quant | 0.0612 | 0.0612 | -0.0007/-0.0010/+0.0016 | -0.0000 |
| nus | e009 | train text_code_kl | 1.0220 | 1.0370 | +0.0422/-0.0087/+0.0115 | +0.0150 |
| nus | e009 | train plan distill | 0.8114 | 0.7981 | -0.0326/-0.0147/+0.0075 | -0.0133 |
| nus | e009 | EMA eff. codewords | 58.7767 | 58.6756 | -0.0728/-0.1076/-0.1228 | -0.1011 |
| nus | e009 | EMA worst max ratio | 3.7640 | 3.1603 | -1.3170/-0.0753/-0.4189 | -0.6037 |
| flickr | e009 | train effective k | 2.3628 | 2.4668 | +0.1251/+0.0950/+0.0919 | +0.1040 |
| flickr | e009 | val effective k | 3.1142 | 3.1898 | +0.0608/+0.0663/+0.0998 | +0.0756 |
| flickr | e009 | train one-slot share | 0.1549 | 0.1344 | -0.0251/-0.0185/-0.0178 | -0.0205 |
| flickr | e009 | val one-slot share | 0.0325 | 0.0285 | -0.0014/-0.0090/-0.0017 | -0.0040 |
| flickr | e009 | train free_plan_agree | 0.4390 | 0.4380 | -0.0099/+0.0027/+0.0041 | -0.0011 |
| flickr | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e009 | base_H | 0.9634 | 0.9681 | +0.0070/-0.0100/+0.0171 | +0.0047 |
| flickr | e009 | dup | 0.4266 | 0.4320 | +0.0171/+0.0098/-0.0107 | +0.0054 |
| flickr | e009 | val codon_joint | 0.2197 | 0.2330 | -0.0045/+0.0359/+0.0086 | +0.0134 |
| flickr | e009 | train entropy | 0.7936 | 0.7979 | +0.0036/+0.0001/+0.0092 | +0.0043 |
| flickr | e009 | train quant | 0.0574 | 0.0564 | -0.0016/-0.0020/+0.0006 | -0.0010 |
| flickr | e009 | train text_code_kl | 1.0694 | 1.0961 | +0.0435/+0.0378/-0.0012 | +0.0267 |
| flickr | e009 | train plan distill | 0.5495 | 0.5157 | -0.0367/-0.0309/-0.0338 | -0.0338 |
| flickr | e009 | EMA eff. codewords | 58.8196 | 58.7909 | -0.0437/-0.0787/+0.0363 | -0.0287 |
| flickr | e009 | EMA worst max ratio | 3.0881 | 3.2600 | -0.3160/+0.0641/+0.7674 | +0.1718 |

## BU0TEAU L: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | +0.0045/-0.0108/+0.0042 | -0.0007 | -0.0026 | -0.0031 | 0.6125 / 0.4669 / 0.0031 | T T T T | no harm |
| nus | e059 | +0.0100/-0.0095/+0.0058 | +0.0021 | +0.0020 | +0.0000 | 0.6883 / 0.6075 / 0.0000 | T T T T | no harm |
| flickr | e059 | +0.0002/-0.0015/+0.0088 | +0.0025 | -0.0007 | +0.0000 | 0.7114 / 0.6988 / 0.0010 | T T T T | no harm |

Layer 1 sparsity (BU0TEAU; pre-registered direction: k up, one-slot down; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e059 | +0.0559/+0.0568/+0.0493 | -0.0059/-0.0045/-0.0080 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | coco | e059 | +0.0953/+0.0772/+0.0656 | -0.0400/-0.0322/-0.0278 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e059 | +0.0971/+0.0825/+0.1479 | -0.0535/-0.0471/-0.0771 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e059 | +0.0557/+0.0505/+0.0655 | -0.0409/-0.0406/-0.0499 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e059 | +0.1689/+0.1253/+0.1160 | -0.0177/-0.0141/-0.0138 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | flickr | e059 | +0.0945/+0.1018/+0.1004 | -0.0493/-0.0455/-0.0496 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e059 | train effective k | 1.8906 | 1.9700 | +0.0953/+0.0772/+0.0656 | +0.0794 |
| coco | e059 | val effective k | 2.9707 | 3.0248 | +0.0559/+0.0568/+0.0493 | +0.0540 |
| coco | e059 | train one-slot share | 0.3553 | 0.3220 | -0.0400/-0.0322/-0.0278 | -0.0333 |
| coco | e059 | val one-slot share | 0.0517 | 0.0456 | -0.0059/-0.0045/-0.0080 | -0.0062 |
| coco | e059 | train free_plan_agree | 0.4360 | 0.4477 | +0.0175/+0.0082/+0.0095 | +0.0118 |
| coco | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e059 | base_H | 0.9811 | 0.9797 | -0.0038/-0.0021/+0.0017 | -0.0014 |
| coco | e059 | dup | 0.5331 | 0.5357 | +0.0011/+0.0129/-0.0061 | +0.0026 |
| coco | e059 | val codon_joint | 0.3167 | 0.2875 | -0.0342/-0.0448/-0.0086 | -0.0292 |
| coco | e059 | train entropy | 0.4847 | 0.5151 | +0.0606/+0.0266/+0.0039 | +0.0304 |
| coco | e059 | train quant | 0.0224 | 0.0245 | +0.0023/+0.0031/+0.0009 | +0.0021 |
| coco | e059 | train text_code_kl | 0.4393 | 0.4508 | +0.0358/+0.0079/-0.0093 | +0.0114 |
| coco | e059 | train plan distill | 0.7377 | 0.6960 | -0.0472/-0.0412/-0.0369 | -0.0418 |
| coco | e059 | EMA eff. codewords | 53.1086 | 53.8415 | +0.2260/+1.3274/+0.6452 | +0.7329 |
| coco | e059 | EMA worst max ratio | 6.8181 | 6.7052 | +2.0118/-1.8144/-0.5359 | -0.1129 |
| nus | e059 | train effective k | 1.4056 | 1.4628 | +0.0557/+0.0505/+0.0655 | +0.0572 |
| nus | e059 | val effective k | 1.8175 | 1.9267 | +0.0971/+0.0825/+0.1479 | +0.1092 |
| nus | e059 | train one-slot share | 0.6190 | 0.5752 | -0.0409/-0.0406/-0.0499 | -0.0438 |
| nus | e059 | val one-slot share | 0.3257 | 0.2664 | -0.0535/-0.0471/-0.0771 | -0.0592 |
| nus | e059 | train free_plan_agree | 0.5511 | 0.5437 | -0.0092/+0.0040/-0.0172 | -0.0075 |
| nus | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e059 | base_H | 0.9854 | 0.9798 | -0.0020/-0.0028/-0.0121 | -0.0056 |
| nus | e059 | dup | 0.3925 | 0.3905 | -0.0083/-0.0107/+0.0128 | -0.0020 |
| nus | e059 | val codon_joint | 0.2010 | 0.2007 | +0.0092/+0.0035/-0.0135 | -0.0003 |
| nus | e059 | train entropy | 0.6232 | 0.6166 | -0.0340/-0.0088/+0.0228 | -0.0067 |
| nus | e059 | train quant | 0.0395 | 0.0391 | -0.0043/+0.0020/+0.0011 | -0.0004 |
| nus | e059 | train text_code_kl | 0.7001 | 0.6757 | -0.0609/+0.0213/-0.0338 | -0.0244 |
| nus | e059 | train plan distill | 0.8143 | 0.7963 | -0.0150/-0.0282/-0.0109 | -0.0180 |
| nus | e059 | EMA eff. codewords | 55.3012 | 55.7709 | -0.0956/+0.0450/+1.4599 | +0.4698 |
| nus | e059 | EMA worst max ratio | 4.5250 | 4.7597 | -0.8243/+0.5804/+0.9478 | +0.2346 |
| flickr | e059 | train effective k | 1.8057 | 1.9046 | +0.0945/+0.1018/+0.1004 | +0.0989 |
| flickr | e059 | val effective k | 2.6777 | 2.8144 | +0.1689/+0.1253/+0.1160 | +0.1367 |
| flickr | e059 | train one-slot share | 0.3884 | 0.3403 | -0.0493/-0.0455/-0.0496 | -0.0481 |
| flickr | e059 | val one-slot share | 0.0771 | 0.0619 | -0.0177/-0.0141/-0.0138 | -0.0152 |
| flickr | e059 | train free_plan_agree | 0.4986 | 0.4967 | -0.0029/-0.0001/-0.0029 | -0.0020 |
| flickr | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e059 | base_H | 0.9706 | 0.9683 | -0.0201/+0.0045/+0.0087 | -0.0023 |
| flickr | e059 | dup | 0.3012 | 0.3019 | +0.0253/-0.0209/-0.0024 | +0.0007 |
| flickr | e059 | val codon_joint | 0.4486 | 0.4558 | +0.0502/-0.0260/-0.0027 | +0.0072 |
| flickr | e059 | train entropy | 0.4200 | 0.4128 | -0.0150/-0.0029/-0.0038 | -0.0072 |
| flickr | e059 | train quant | 0.0198 | 0.0205 | -0.0019/+0.0023/+0.0016 | +0.0006 |
| flickr | e059 | train text_code_kl | 0.6210 | 0.6106 | +0.0207/-0.0570/+0.0051 | -0.0104 |
| flickr | e059 | train plan distill | 0.7108 | 0.6768 | -0.0377/-0.0332/-0.0309 | -0.0339 |
| flickr | e059 | EMA eff. codewords | 55.4684 | 55.8846 | -0.0422/+0.3477/+0.9429 | +0.4162 |
| flickr | e059 | EMA worst max ratio | 4.1348 | 4.4746 | +0.8439/+0.4415/-0.2658 | +0.3399 |

## BU0TEBD P: **harm on flickr**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | +0.0079/-0.0002/-0.0168 | -0.0030 | +0.0096 | +0.0000 | 0.6174 / 0.4624 / 0.0031 | T T T T | no harm |
| nus | e009 | -0.0108/+0.0217/-0.0006 | +0.0034 | -0.0088 | +0.0000 | 0.7001 / 0.5602 / 0.0052 | T T T T | no harm |
| flickr | e009 | +0.0065/-0.0201/-0.0113 | -0.0083 | +0.0241 | +0.0021 | 0.7471 / 0.5734 / 0.0375 | F T T T | harm |

Layer 1 sparsity (BU0TEBD; pre-registered direction: k down, one-slot up; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e044 | -0.2530/-0.1245/-0.1996 | +0.0149/+0.0042/+0.0194 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | coco | e044 | -0.0695/-0.0663/-0.0898 | +0.0150/+0.0112/+0.0301 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e009 | -0.1413/-0.1473/-0.0228 | +0.0498/+0.0575/-0.0079 | met/met/partial | met 2/3, partial 1/3, not met 0/3 |
| secondary T (train) | nus | e009 | -0.0492/-0.0643/-0.0608 | +0.0286/+0.0334/+0.0374 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e009 | -0.2784/-0.2632/-0.1777 | +0.0118/+0.0111/+0.0066 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | flickr | e009 | -0.1607/-0.1442/-0.1350 | +0.0344/+0.0253/+0.0251 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e044 | train effective k | 1.9116 | 1.8364 | -0.0695/-0.0663/-0.0898 | -0.0752 |
| coco | e044 | val effective k | 2.9662 | 2.7738 | -0.2530/-0.1245/-0.1996 | -0.1924 |
| coco | e044 | train one-slot share | 0.3444 | 0.3632 | +0.0150/+0.0112/+0.0301 | +0.0188 |
| coco | e044 | val one-slot share | 0.0536 | 0.0665 | +0.0149/+0.0042/+0.0194 | +0.0128 |
| coco | e044 | train free_plan_agree | 0.4347 | 0.4396 | +0.0174/-0.0021/-0.0006 | +0.0049 |
| coco | e044 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e044 | base_H | 0.9795 | 0.9816 | +0.0068/+0.0057/-0.0062 | +0.0021 |
| coco | e044 | dup | 0.5376 | 0.5280 | -0.0100/-0.0111/-0.0077 | -0.0096 |
| coco | e044 | val codon_joint | 0.2925 | 0.2940 | -0.0032/-0.0044/+0.0124 | +0.0016 |
| coco | e044 | train entropy | 0.5151 | 0.5086 | +0.0085/-0.0050/-0.0230 | -0.0065 |
| coco | e044 | train quant | 0.0255 | 0.0251 | +0.0007/-0.0005/-0.0016 | -0.0004 |
| coco | e044 | train text_code_kl | 0.4656 | 0.4492 | -0.0069/-0.0249/-0.0176 | -0.0165 |
| coco | e044 | train plan distill | 0.7317 | 0.7505 | +0.0098/+0.0185/+0.0280 | +0.0188 |
| coco | e044 | EMA eff. codewords | 53.4396 | 55.2554 | +3.3473/+1.6903/+0.4097 | +1.8158 |
| coco | e044 | EMA worst max ratio | 6.7095 | 4.5999 | -2.2808/-3.5861/-0.4621 | -2.1097 |
| nus | e009 | train effective k | 1.5454 | 1.4873 | -0.0492/-0.0643/-0.0608 | -0.0581 |
| nus | e009 | val effective k | 1.9791 | 1.8753 | -0.1413/-0.1473/-0.0228 | -0.1038 |
| nus | e009 | train one-slot share | 0.5055 | 0.5387 | +0.0286/+0.0334/+0.0374 | +0.0332 |
| nus | e009 | val one-slot share | 0.2368 | 0.2699 | +0.0498/+0.0575/-0.0079 | +0.0331 |
| nus | e009 | train free_plan_agree | 0.5082 | 0.5040 | +0.0072/+0.0093/-0.0292 | -0.0042 |
| nus | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e009 | base_H | 0.9856 | 0.9840 | +0.0056/-0.0032/-0.0069 | -0.0015 |
| nus | e009 | dup | 0.4398 | 0.4486 | +0.0002/+0.0284/-0.0022 | +0.0088 |
| nus | e009 | val codon_joint | 0.1216 | 0.1269 | +0.0094/+0.0064/+0.0004 | +0.0054 |
| nus | e009 | train entropy | 0.8473 | 0.8418 | -0.0232/-0.0014/+0.0081 | -0.0055 |
| nus | e009 | train quant | 0.0612 | 0.0610 | -0.0013/-0.0011/+0.0018 | -0.0002 |
| nus | e009 | train text_code_kl | 1.0220 | 1.0206 | +0.0158/-0.0070/-0.0131 | -0.0014 |
| nus | e009 | train plan distill | 0.8114 | 0.8425 | +0.0199/+0.0058/+0.0675 | +0.0311 |
| nus | e009 | EMA eff. codewords | 58.7767 | 58.3334 | -0.4964/-0.3619/-0.4714 | -0.4432 |
| nus | e009 | EMA worst max ratio | 3.7640 | 3.5561 | -0.8958/+0.1453/+0.1270 | -0.2079 |
| flickr | e009 | train effective k | 2.3628 | 2.2162 | -0.1607/-0.1442/-0.1350 | -0.1467 |
| flickr | e009 | val effective k | 3.1142 | 2.8744 | -0.2784/-0.2632/-0.1777 | -0.2398 |
| flickr | e009 | train one-slot share | 0.1549 | 0.1831 | +0.0344/+0.0253/+0.0251 | +0.0283 |
| flickr | e009 | val one-slot share | 0.0325 | 0.0423 | +0.0118/+0.0111/+0.0066 | +0.0098 |
| flickr | e009 | train free_plan_agree | 0.4390 | 0.4360 | -0.0012/-0.0085/+0.0005 | -0.0031 |
| flickr | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e009 | base_H | 0.9634 | 0.9731 | +0.0151/-0.0051/+0.0191 | +0.0097 |
| flickr | e009 | dup | 0.4266 | 0.4024 | -0.0182/-0.0051/-0.0491 | -0.0241 |
| flickr | e009 | val codon_joint | 0.2197 | 0.2309 | +0.0098/+0.0134/+0.0106 | +0.0113 |
| flickr | e009 | train entropy | 0.7936 | 0.7748 | -0.0237/-0.0168/-0.0159 | -0.0188 |
| flickr | e009 | train quant | 0.0574 | 0.0547 | -0.0031/-0.0036/-0.0015 | -0.0027 |
| flickr | e009 | train text_code_kl | 1.0694 | 1.0012 | -0.0397/-0.0785/-0.0861 | -0.0681 |
| flickr | e009 | train plan distill | 0.5495 | 0.5935 | +0.0477/+0.0431/+0.0414 | +0.0440 |
| flickr | e009 | EMA eff. codewords | 58.8196 | 58.7544 | -0.1450/-0.0341/-0.0166 | -0.0652 |
| flickr | e009 | EMA worst max ratio | 3.0881 | 2.9370 | +0.4828/-0.5799/-0.3561 | -0.1511 |

## BU0TEBD L: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | +0.0083/+0.0086/-0.0198 | -0.0010 | +0.0097 | -0.0010 | 0.6125 / 0.4669 / 0.0031 | T T T T | no harm |
| nus | e059 | -0.0026/+0.0067/+0.0025 | +0.0022 | +0.0047 | +0.0000 | 0.6883 / 0.6075 / 0.0000 | T T T T | no harm |
| flickr | e059 | +0.0019/+0.0027/+0.0060 | +0.0035 | +0.0147 | +0.0031 | 0.7114 / 0.6988 / 0.0010 | T T T T | no harm |

Layer 1 sparsity (BU0TEBD; pre-registered direction: k down, one-slot up; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e059 | -0.2451/-0.1545/-0.1829 | +0.0143/+0.0072/+0.0163 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | coco | e059 | -0.0801/-0.0499/-0.0911 | +0.0208/+0.0021/+0.0297 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e059 | -0.0606/-0.0890/-0.0539 | +0.0158/+0.0321/+0.0148 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e059 | -0.0251/-0.0115/-0.0164 | +0.0135/+0.0014/+0.0066 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e059 | -0.1613/-0.1275/-0.0840 | +0.0142/+0.0033/+0.0026 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | flickr | e059 | -0.0801/-0.0506/-0.0270 | +0.0257/+0.0127/-0.0021 | met/met/partial | met 2/3, partial 1/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e059 | train effective k | 1.8906 | 1.8169 | -0.0801/-0.0499/-0.0911 | -0.0737 |
| coco | e059 | val effective k | 2.9707 | 2.7766 | -0.2451/-0.1545/-0.1829 | -0.1941 |
| coco | e059 | train one-slot share | 0.3553 | 0.3728 | +0.0208/+0.0021/+0.0297 | +0.0175 |
| coco | e059 | val one-slot share | 0.0517 | 0.0643 | +0.0143/+0.0072/+0.0163 | +0.0126 |
| coco | e059 | train free_plan_agree | 0.4360 | 0.4420 | +0.0164/+0.0029/-0.0012 | +0.0060 |
| coco | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e059 | base_H | 0.9811 | 0.9817 | +0.0020/-0.0023/+0.0020 | +0.0006 |
| coco | e059 | dup | 0.5331 | 0.5234 | -0.0132/-0.0070/-0.0088 | -0.0097 |
| coco | e059 | val codon_joint | 0.3167 | 0.3165 | -0.0209/-0.0025/+0.0228 | -0.0002 |
| coco | e059 | train entropy | 0.4847 | 0.4783 | +0.0140/+0.0020/-0.0353 | -0.0064 |
| coco | e059 | train quant | 0.0224 | 0.0226 | -0.0001/+0.0027/-0.0020 | +0.0002 |
| coco | e059 | train text_code_kl | 0.4393 | 0.4412 | +0.0175/+0.0231/-0.0351 | +0.0018 |
| coco | e059 | train plan distill | 0.7377 | 0.7551 | +0.0167/+0.0055/+0.0298 | +0.0173 |
| coco | e059 | EMA eff. codewords | 53.1086 | 54.5251 | +2.6876/+0.4611/+1.1008 | +1.4165 |
| coco | e059 | EMA worst max ratio | 6.8181 | 4.6852 | -1.0725/-3.6688/-1.6572 | -2.1328 |
| nus | e059 | train effective k | 1.4056 | 1.3879 | -0.0251/-0.0115/-0.0164 | -0.0177 |
| nus | e059 | val effective k | 1.8175 | 1.7496 | -0.0606/-0.0890/-0.0539 | -0.0678 |
| nus | e059 | train one-slot share | 0.6190 | 0.6262 | +0.0135/+0.0014/+0.0066 | +0.0072 |
| nus | e059 | val one-slot share | 0.3257 | 0.3466 | +0.0158/+0.0321/+0.0148 | +0.0209 |
| nus | e059 | train free_plan_agree | 0.5511 | 0.5527 | -0.0069/+0.0093/+0.0022 | +0.0015 |
| nus | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e059 | base_H | 0.9854 | 0.9847 | +0.0012/-0.0068/+0.0035 | -0.0007 |
| nus | e059 | dup | 0.3925 | 0.3879 | -0.0102/+0.0120/-0.0158 | -0.0047 |
| nus | e059 | val codon_joint | 0.2010 | 0.1942 | +0.0000/-0.0062/-0.0143 | -0.0068 |
| nus | e059 | train entropy | 0.6232 | 0.6411 | +0.0183/+0.0243/+0.0108 | +0.0178 |
| nus | e059 | train quant | 0.0395 | 0.0401 | -0.0024/+0.0024/+0.0016 | +0.0006 |
| nus | e059 | train text_code_kl | 0.7001 | 0.6829 | -0.0282/+0.0091/-0.0327 | -0.0173 |
| nus | e059 | train plan distill | 0.8143 | 0.8207 | +0.0192/-0.0084/+0.0084 | +0.0064 |
| nus | e059 | EMA eff. codewords | 55.3012 | 55.3678 | -0.7308/+0.1053/+0.8255 | +0.0667 |
| nus | e059 | EMA worst max ratio | 4.5250 | 4.6022 | -0.5533/+0.8787/-0.0938 | +0.0772 |
| flickr | e059 | train effective k | 1.8057 | 1.7531 | -0.0801/-0.0506/-0.0270 | -0.0526 |
| flickr | e059 | val effective k | 2.6777 | 2.5535 | -0.1613/-0.1275/-0.0840 | -0.1242 |
| flickr | e059 | train one-slot share | 0.3884 | 0.4005 | +0.0257/+0.0127/-0.0021 | +0.0121 |
| flickr | e059 | val one-slot share | 0.0771 | 0.0838 | +0.0142/+0.0033/+0.0026 | +0.0067 |
| flickr | e059 | train free_plan_agree | 0.4986 | 0.5024 | +0.0156/-0.0010/-0.0033 | +0.0038 |
| flickr | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e059 | base_H | 0.9706 | 0.9775 | +0.0081/+0.0016/+0.0111 | +0.0069 |
| flickr | e059 | dup | 0.3012 | 0.2864 | -0.0124/-0.0116/-0.0202 | -0.0147 |
| flickr | e059 | val codon_joint | 0.4486 | 0.4344 | +0.0129/-0.0065/-0.0492 | -0.0142 |
| flickr | e059 | train entropy | 0.4200 | 0.4142 | -0.0224/-0.0158/+0.0209 | -0.0058 |
| flickr | e059 | train quant | 0.0198 | 0.0204 | -0.0016/+0.0000/+0.0035 | +0.0006 |
| flickr | e059 | train text_code_kl | 0.6210 | 0.6287 | +0.0278/-0.0246/+0.0199 | +0.0077 |
| flickr | e059 | train plan distill | 0.7108 | 0.7239 | +0.0077/+0.0267/+0.0049 | +0.0131 |
| flickr | e059 | EMA eff. codewords | 55.4684 | 55.6548 | -0.4768/+0.4263/+0.6097 | +0.1864 |
| flickr | e059 | EMA worst max ratio | 4.1348 | 4.5683 | +0.4615/+0.9233/-0.0842 | +0.4335 |

## BU0TEBU P: **harm on flickr**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | +0.0059/+0.0034/+0.0106 | +0.0066 | -0.0103 | +0.0010 | 0.6174 / 0.4624 / 0.0031 | T T T T | no harm |
| nus | e009 | -0.0134/+0.0072/+0.0056 | -0.0002 | -0.0102 | +0.0052 | 0.7001 / 0.5602 / 0.0052 | T T T T | no harm |
| flickr | e009 | -0.0062/-0.0099/-0.0068 | -0.0076 | +0.0048 | -0.0000 | 0.7471 / 0.5734 / 0.0375 | T F T T | harm |

Layer 1 sparsity (BU0TEBU; pre-registered direction: k up, one-slot down; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e044 | +0.0963/+0.0795/+0.1485 | -0.0024/+0.0053/-0.0070 | met/partial/met | met 2/3, partial 1/3, not met 0/3 |
| secondary T (train) | coco | e044 | +0.0624/+0.0644/+0.0583 | -0.0182/-0.0169/-0.0121 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e009 | +0.1042/+0.1450/+0.1706 | -0.0233/-0.0359/-0.0514 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e009 | +0.1158/+0.0617/+0.0774 | -0.0608/-0.0323/-0.0360 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e009 | +0.0808/+0.0031/+0.1416 | -0.0019/+0.0126/-0.0054 | met/partial/met | met 2/3, partial 1/3, not met 0/3 |
| secondary T (train) | flickr | e009 | +0.1490/+0.0837/+0.1015 | -0.0215/-0.0014/-0.0094 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e044 | train effective k | 1.9116 | 1.9733 | +0.0624/+0.0644/+0.0583 | +0.0617 |
| coco | e044 | val effective k | 2.9662 | 3.0743 | +0.0963/+0.0795/+0.1485 | +0.1081 |
| coco | e044 | train one-slot share | 0.3444 | 0.3286 | -0.0182/-0.0169/-0.0121 | -0.0158 |
| coco | e044 | val one-slot share | 0.0536 | 0.0523 | -0.0024/+0.0053/-0.0070 | -0.0014 |
| coco | e044 | train free_plan_agree | 0.4347 | 0.4370 | +0.0028/+0.0072/-0.0030 | +0.0024 |
| coco | e044 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e044 | base_H | 0.9795 | 0.9817 | +0.0087/-0.0020/-0.0003 | +0.0021 |
| coco | e044 | dup | 0.5376 | 0.5479 | +0.0110/+0.0196/+0.0002 | +0.0103 |
| coco | e044 | val codon_joint | 0.2925 | 0.2607 | -0.0308/-0.0361/-0.0283 | -0.0317 |
| coco | e044 | train entropy | 0.5151 | 0.5459 | +0.0479/+0.0333/+0.0113 | +0.0309 |
| coco | e044 | train quant | 0.0255 | 0.0277 | +0.0051/+0.0014/+0.0001 | +0.0022 |
| coco | e044 | train text_code_kl | 0.4656 | 0.4748 | +0.0139/-0.0065/+0.0201 | +0.0092 |
| coco | e044 | train plan distill | 0.7317 | 0.7048 | -0.0249/-0.0364/-0.0194 | -0.0269 |
| coco | e044 | EMA eff. codewords | 53.4396 | 54.5799 | +1.7965/+1.5026/+0.1217 | +1.1403 |
| coco | e044 | EMA worst max ratio | 6.7095 | 5.5550 | -0.1406/-3.2821/-0.0410 | -1.1546 |
| nus | e009 | train effective k | 1.5454 | 1.6303 | +0.1158/+0.0617/+0.0774 | +0.0849 |
| nus | e009 | val effective k | 1.9791 | 2.1190 | +0.1042/+0.1450/+0.1706 | +0.1400 |
| nus | e009 | train one-slot share | 0.5055 | 0.4625 | -0.0608/-0.0323/-0.0360 | -0.0430 |
| nus | e009 | val one-slot share | 0.2368 | 0.1999 | -0.0233/-0.0359/-0.0514 | -0.0368 |
| nus | e009 | train free_plan_agree | 0.5082 | 0.4961 | +0.0005/-0.0141/-0.0225 | -0.0120 |
| nus | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e009 | base_H | 0.9856 | 0.9829 | +0.0017/-0.0027/-0.0071 | -0.0027 |
| nus | e009 | dup | 0.4398 | 0.4500 | -0.0121/+0.0174/+0.0253 | +0.0102 |
| nus | e009 | val codon_joint | 0.1216 | 0.1194 | +0.0002/-0.0029/-0.0039 | -0.0022 |
| nus | e009 | train entropy | 0.8473 | 0.8484 | -0.0158/+0.0022/+0.0170 | +0.0011 |
| nus | e009 | train quant | 0.0612 | 0.0614 | -0.0002/-0.0008/+0.0017 | +0.0002 |
| nus | e009 | train text_code_kl | 1.0220 | 1.0405 | +0.0317/-0.0267/+0.0505 | +0.0185 |
| nus | e009 | train plan distill | 0.8114 | 0.7869 | -0.0578/-0.0098/-0.0060 | -0.0245 |
| nus | e009 | EMA eff. codewords | 58.7767 | 58.2760 | -0.5359/-0.4013/-0.5648 | -0.5007 |
| nus | e009 | EMA worst max ratio | 3.7640 | 3.9673 | +0.3353/-0.1216/+0.3961 | +0.2033 |
| flickr | e009 | train effective k | 2.3628 | 2.4742 | +0.1490/+0.0837/+0.1015 | +0.1114 |
| flickr | e009 | val effective k | 3.1142 | 3.1893 | +0.0808/+0.0031/+0.1416 | +0.0752 |
| flickr | e009 | train one-slot share | 0.1549 | 0.1441 | -0.0215/-0.0014/-0.0094 | -0.0107 |
| flickr | e009 | val one-slot share | 0.0325 | 0.0343 | -0.0019/+0.0126/-0.0054 | +0.0018 |
| flickr | e009 | train free_plan_agree | 0.4390 | 0.4379 | -0.0154/+0.0069/+0.0050 | -0.0012 |
| flickr | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e009 | base_H | 0.9634 | 0.9755 | +0.0160/+0.0043/+0.0159 | +0.0121 |
| flickr | e009 | dup | 0.4266 | 0.4218 | +0.0104/-0.0104/-0.0144 | -0.0048 |
| flickr | e009 | val codon_joint | 0.2197 | 0.2131 | -0.0164/+0.0118/-0.0150 | -0.0065 |
| flickr | e009 | train entropy | 0.7936 | 0.8125 | +0.0205/+0.0194/+0.0168 | +0.0189 |
| flickr | e009 | train quant | 0.0574 | 0.0583 | +0.0004/+0.0005/+0.0018 | +0.0009 |
| flickr | e009 | train text_code_kl | 1.0694 | 1.0736 | -0.0010/+0.0267/-0.0131 | +0.0042 |
| flickr | e009 | train plan distill | 0.5495 | 0.5156 | -0.0400/-0.0313/-0.0302 | -0.0338 |
| flickr | e009 | EMA eff. codewords | 58.8196 | 59.1312 | +0.9630/+0.3116/-0.3395 | +0.3117 |
| flickr | e009 | EMA worst max ratio | 3.0881 | 2.5982 | -0.4373/-0.3332/-0.6992 | -0.4899 |

## BU0TEBU L: **harm on nus**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | +0.0074/+0.0124/-0.0013 | +0.0062 | +0.0048 | -0.0021 | 0.6125 / 0.4669 / 0.0031 | T T T T | no harm |
| nus | e059 | -0.0005/-0.0080/-0.0084 | -0.0056 | +0.0201 | +0.0000 | 0.6883 / 0.6075 / 0.0000 | T F T T | harm |
| flickr | e059 | +0.0071/+0.0097/+0.0112 | +0.0093 | -0.0014 | +0.0042 | 0.7114 / 0.6988 / 0.0010 | T T T T | no harm |

Layer 1 sparsity (BU0TEBU; pre-registered direction: k up, one-slot down; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e059 | +0.0612/+0.0415/+0.1460 | +0.0021/+0.0117/-0.0063 | partial/partial/met | met 1/3, partial 2/3, not met 0/3 |
| secondary T (train) | coco | e059 | +0.0520/+0.0706/+0.0567 | -0.0160/-0.0207/-0.0120 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e059 | +0.1416/+0.1145/+0.1337 | -0.0574/-0.0422/-0.0502 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e059 | +0.0624/+0.0555/+0.0528 | -0.0378/-0.0337/-0.0311 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e059 | +0.0591/+0.1029/+0.1484 | +0.0072/+0.0005/-0.0061 | partial/partial/met | met 1/3, partial 2/3, not met 0/3 |
| secondary T (train) | flickr | e059 | +0.0395/+0.0448/+0.0669 | -0.0092/-0.0066/-0.0230 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e059 | train effective k | 1.8906 | 1.9504 | +0.0520/+0.0706/+0.0567 | +0.0598 |
| coco | e059 | val effective k | 2.9707 | 3.0536 | +0.0612/+0.0415/+0.1460 | +0.0829 |
| coco | e059 | train one-slot share | 0.3553 | 0.3391 | -0.0160/-0.0207/-0.0120 | -0.0163 |
| coco | e059 | val one-slot share | 0.0517 | 0.0542 | +0.0021/+0.0117/-0.0063 | +0.0025 |
| coco | e059 | train free_plan_agree | 0.4360 | 0.4420 | +0.0087/+0.0122/-0.0027 | +0.0061 |
| coco | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e059 | base_H | 0.9811 | 0.9839 | +0.0075/-0.0000/+0.0009 | +0.0028 |
| coco | e059 | dup | 0.5331 | 0.5283 | -0.0128/-0.0023/+0.0008 | -0.0048 |
| coco | e059 | val codon_joint | 0.3167 | 0.2929 | -0.0431/-0.0167/-0.0119 | -0.0239 |
| coco | e059 | train entropy | 0.4847 | 0.5117 | +0.0510/+0.0219/+0.0080 | +0.0270 |
| coco | e059 | train quant | 0.0224 | 0.0238 | +0.0030/+0.0010/+0.0001 | +0.0014 |
| coco | e059 | train text_code_kl | 0.4393 | 0.4517 | +0.0236/+0.0156/-0.0019 | +0.0124 |
| coco | e059 | train plan distill | 0.7377 | 0.7082 | -0.0235/-0.0447/-0.0203 | -0.0295 |
| coco | e059 | EMA eff. codewords | 53.1086 | 54.0626 | +0.7909/+1.4475/+0.6235 | +0.9540 |
| coco | e059 | EMA worst max ratio | 6.8181 | 5.5924 | +0.9162/-2.0520/-2.5411 | -1.2256 |
| nus | e059 | train effective k | 1.4056 | 1.4625 | +0.0624/+0.0555/+0.0528 | +0.0569 |
| nus | e059 | val effective k | 1.8175 | 1.9474 | +0.1416/+0.1145/+0.1337 | +0.1299 |
| nus | e059 | train one-slot share | 0.6190 | 0.5848 | -0.0378/-0.0337/-0.0311 | -0.0342 |
| nus | e059 | val one-slot share | 0.3257 | 0.2757 | -0.0574/-0.0422/-0.0502 | -0.0499 |
| nus | e059 | train free_plan_agree | 0.5511 | 0.5473 | -0.0103/+0.0024/-0.0037 | -0.0039 |
| nus | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e059 | base_H | 0.9854 | 0.9877 | -0.0000/+0.0020/+0.0048 | +0.0023 |
| nus | e059 | dup | 0.3925 | 0.3725 | -0.0050/-0.0269/-0.0284 | -0.0201 |
| nus | e059 | val codon_joint | 0.2010 | 0.1916 | -0.0221/+0.0027/-0.0090 | -0.0095 |
| nus | e059 | train entropy | 0.6232 | 0.6224 | +0.0061/-0.0095/+0.0010 | -0.0008 |
| nus | e059 | train quant | 0.0395 | 0.0395 | -0.0016/+0.0013/+0.0001 | -0.0001 |
| nus | e059 | train text_code_kl | 0.7001 | 0.6713 | -0.0667/+0.0020/-0.0219 | -0.0288 |
| nus | e059 | train plan distill | 0.8143 | 0.7954 | -0.0140/-0.0277/-0.0152 | -0.0189 |
| nus | e059 | EMA eff. codewords | 55.3012 | 55.1950 | -0.6450/-1.0074/+1.3338 | -0.1062 |
| nus | e059 | EMA worst max ratio | 4.5250 | 4.4682 | -0.3564/+0.4586/-0.2726 | -0.0568 |
| flickr | e059 | train effective k | 1.8057 | 1.8561 | +0.0395/+0.0448/+0.0669 | +0.0504 |
| flickr | e059 | val effective k | 2.6777 | 2.7812 | +0.0591/+0.1029/+0.1484 | +0.1035 |
| flickr | e059 | train one-slot share | 0.3884 | 0.3755 | -0.0092/-0.0066/-0.0230 | -0.0129 |
| flickr | e059 | val one-slot share | 0.0771 | 0.0776 | +0.0072/+0.0005/-0.0061 | +0.0006 |
| flickr | e059 | train free_plan_agree | 0.4986 | 0.5028 | +0.0180/+0.0044/-0.0100 | +0.0041 |
| flickr | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e059 | base_H | 0.9706 | 0.9757 | +0.0002/+0.0002/+0.0152 | +0.0052 |
| flickr | e059 | dup | 0.3012 | 0.3026 | +0.0229/-0.0176/-0.0011 | +0.0014 |
| flickr | e059 | val codon_joint | 0.4486 | 0.4562 | +0.0542/+0.0080/-0.0394 | +0.0076 |
| flickr | e059 | train entropy | 0.4200 | 0.4147 | -0.0302/-0.0006/+0.0149 | -0.0053 |
| flickr | e059 | train quant | 0.0198 | 0.0188 | -0.0045/-0.0004/+0.0019 | -0.0010 |
| flickr | e059 | train text_code_kl | 0.6210 | 0.6246 | +0.0364/-0.0269/+0.0013 | +0.0036 |
| flickr | e059 | train plan distill | 0.7108 | 0.6873 | -0.0362/-0.0174/-0.0168 | -0.0235 |
| flickr | e059 | EMA eff. codewords | 55.4684 | 55.9615 | +0.1059/+0.5541/+0.8192 | +0.4931 |
| flickr | e059 | EMA worst max ratio | 4.1348 | 3.7895 | +0.0153/-0.6241/-0.4271 | -0.3453 |

