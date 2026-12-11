# TF table: BU0TFS / BU0TFD = BU0 with a top-p window one .05 step sparser / denser (Delta = arm - BU0, paired by seed; validation split, trainer in-run eval + training-EMA usage; P and L are two epochs of the same runs; arms never pooled; not a significance test)

Windows: BU0 {'coco': ('0.6', '0.95'), 'nus': ('0.4', '0.8'), 'flickr': ('0.6', '0.95')}; BU0TFS {'coco': ('0.55', '0.9'), 'nus': ('0.35', '0.75'), 'flickr': ('0.55', '0.9')}; BU0TFD {'coco': ('0.65', '0.99'), 'nus': ('0.45', '0.85'), 'flickr': ('0.65', '0.99')}

## BU0TFS P: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | +0.0031/+0.0083/-0.0039 | +0.0025 | +0.0109 | +0.0021 | 0.6174 / 0.4624 / 0.0031 | T T T T | no harm |
| nus | e009 | -0.0002/+0.0020/-0.0066 | -0.0016 | -0.0039 | -0.0010 | 0.7001 / 0.5602 / 0.0052 | T T T T | no harm |
| flickr | e009 | -0.0067/-0.0127/+0.0112 | -0.0027 | +0.0247 | -0.0000 | 0.7471 / 0.5734 / 0.0375 | T T T T | no harm |

Layer 1 sparsity (BU0TFS; pre-registered direction: k down, one-slot up; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e044 | -0.3523/-0.3532/-0.2799 | +0.0334/+0.0381/+0.0264 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | coco | e044 | -0.1249/-0.1249/-0.1712 | +0.0493/+0.0429/+0.0685 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e009 | -0.2451/-0.2500/-0.1655 | +0.1243/+0.1232/+0.0769 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e009 | -0.0788/-0.1355/-0.1105 | +0.0546/+0.0921/+0.0762 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e009 | -0.3612/-0.3157/-0.2982 | +0.0207/+0.0108/+0.0143 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | flickr | e009 | -0.2732/-0.2771/-0.2693 | +0.0744/+0.0656/+0.0743 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e044 | train effective k | 1.9116 | 1.7713 | -0.1249/-0.1249/-0.1712 | -0.1403 |
| coco | e044 | val effective k | 2.9662 | 2.6377 | -0.3523/-0.3532/-0.2799 | -0.3285 |
| coco | e044 | train one-slot share | 0.3444 | 0.3980 | +0.0493/+0.0429/+0.0685 | +0.0536 |
| coco | e044 | val one-slot share | 0.0536 | 0.0862 | +0.0334/+0.0381/+0.0264 | +0.0326 |
| coco | e044 | train free_plan_agree | 0.4347 | 0.4468 | +0.0187/+0.0147/+0.0030 | +0.0121 |
| coco | e044 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e044 | base_H | 0.9795 | 0.9777 | +0.0054/-0.0008/-0.0100 | -0.0018 |
| coco | e044 | dup | 0.5376 | 0.5268 | -0.0023/-0.0196/-0.0107 | -0.0109 |
| coco | e044 | val codon_joint | 0.2925 | 0.2964 | -0.0109/+0.0025/+0.0200 | +0.0039 |
| coco | e044 | train entropy | 0.5151 | 0.5076 | +0.0195/+0.0024/-0.0443 | -0.0075 |
| coco | e044 | train quant | 0.0255 | 0.0256 | +0.0012/+0.0007/-0.0017 | +0.0000 |
| coco | e044 | train text_code_kl | 0.4656 | 0.4515 | +0.0054/-0.0195/-0.0281 | -0.0141 |
| coco | e044 | train plan distill | 0.7317 | 0.7677 | +0.0307/+0.0220/+0.0553 | +0.0360 |
| coco | e044 | EMA eff. codewords | 53.4396 | 54.5806 | +2.0627/+1.4660/-0.1058 | +1.1409 |
| coco | e044 | EMA worst max ratio | 6.7095 | 4.3193 | -2.0724/-3.8686/-1.2296 | -2.3902 |
| nus | e009 | train effective k | 1.5454 | 1.4371 | -0.0788/-0.1355/-0.1105 | -0.1083 |
| nus | e009 | val effective k | 1.9791 | 1.7589 | -0.2451/-0.2500/-0.1655 | -0.2202 |
| nus | e009 | train one-slot share | 0.5055 | 0.5798 | +0.0546/+0.0921/+0.0762 | +0.0743 |
| nus | e009 | val one-slot share | 0.2368 | 0.3449 | +0.1243/+0.1232/+0.0769 | +0.1081 |
| nus | e009 | train free_plan_agree | 0.5082 | 0.5292 | +0.0279/+0.0230/+0.0121 | +0.0210 |
| nus | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e009 | base_H | 0.9856 | 0.9839 | +0.0023/-0.0062/-0.0010 | -0.0016 |
| nus | e009 | dup | 0.4398 | 0.4437 | +0.0110/+0.0022/-0.0015 | +0.0039 |
| nus | e009 | val codon_joint | 0.1216 | 0.1236 | +0.0039/+0.0036/-0.0013 | +0.0021 |
| nus | e009 | train entropy | 0.8473 | 0.8463 | -0.0105/+0.0064/+0.0011 | -0.0010 |
| nus | e009 | train quant | 0.0612 | 0.0617 | -0.0003/-0.0011/+0.0028 | +0.0005 |
| nus | e009 | train text_code_kl | 1.0220 | 0.9979 | +0.0216/-0.0302/-0.0639 | -0.0241 |
| nus | e009 | train plan distill | 0.8114 | 0.8349 | -0.0011/+0.0327/+0.0388 | +0.0235 |
| nus | e009 | EMA eff. codewords | 58.7767 | 58.4637 | -0.4941/-0.3285/-0.1165 | -0.3130 |
| nus | e009 | EMA worst max ratio | 3.7640 | 3.3984 | -1.0093/-0.1313/+0.0437 | -0.3656 |
| flickr | e009 | train effective k | 2.3628 | 2.0896 | -0.2732/-0.2771/-0.2693 | -0.2732 |
| flickr | e009 | val effective k | 3.1142 | 2.7891 | -0.3612/-0.3157/-0.2982 | -0.3250 |
| flickr | e009 | train one-slot share | 0.1549 | 0.2263 | +0.0744/+0.0656/+0.0743 | +0.0714 |
| flickr | e009 | val one-slot share | 0.0325 | 0.0478 | +0.0207/+0.0108/+0.0143 | +0.0153 |
| flickr | e009 | train free_plan_agree | 0.4390 | 0.4397 | +0.0062/-0.0071/+0.0027 | +0.0006 |
| flickr | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e009 | base_H | 0.9634 | 0.9648 | +0.0048/-0.0088/+0.0083 | +0.0014 |
| flickr | e009 | dup | 0.4266 | 0.4019 | -0.0213/-0.0189/-0.0340 | -0.0247 |
| flickr | e009 | val codon_joint | 0.2197 | 0.2288 | +0.0097/+0.0013/+0.0165 | +0.0091 |
| flickr | e009 | train entropy | 0.7936 | 0.7741 | -0.0212/-0.0020/-0.0354 | -0.0195 |
| flickr | e009 | train quant | 0.0574 | 0.0554 | -0.0023/-0.0012/-0.0026 | -0.0021 |
| flickr | e009 | train text_code_kl | 1.0694 | 0.9906 | -0.1016/-0.0487/-0.0861 | -0.0788 |
| flickr | e009 | train plan distill | 0.5495 | 0.6472 | +0.0936/+0.1044/+0.0953 | +0.0978 |
| flickr | e009 | EMA eff. codewords | 58.8196 | 58.5307 | -0.2978/+0.1859/-0.7546 | -0.2889 |
| flickr | e009 | EMA worst max ratio | 3.0881 | 3.2674 | +0.0836/+0.1917/+0.2625 | +0.1792 |

## BU0TFS L: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | +0.0002/+0.0177/-0.0023 | +0.0052 | +0.0106 | -0.0010 | 0.6125 / 0.4669 / 0.0031 | T T T T | no harm |
| nus | e059 | +0.0059/+0.0083/-0.0185 | -0.0014 | +0.0063 | +0.0010 | 0.6883 / 0.6075 / 0.0000 | T T T T | no harm |
| flickr | e059 | -0.0119/+0.0060/+0.0033 | -0.0009 | +0.0156 | +0.0000 | 0.7114 / 0.6988 / 0.0010 | T T T T | no harm |

Layer 1 sparsity (BU0TFS; pre-registered direction: k down, one-slot up; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e059 | -0.3531/-0.3741/-0.2883 | +0.0348/+0.0386/+0.0264 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | coco | e059 | -0.1262/-0.1252/-0.1720 | +0.0490/+0.0445/+0.0705 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e059 | -0.1681/-0.1708/-0.1021 | +0.0872/+0.0873/+0.0482 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e059 | -0.0857/-0.0843/-0.0742 | +0.0670/+0.0664/+0.0561 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e059 | -0.2592/-0.2495/-0.2170 | +0.0315/+0.0304/+0.0259 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | flickr | e059 | -0.1541/-0.1257/-0.1373 | +0.0697/+0.0587/+0.0626 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e059 | train effective k | 1.8906 | 1.7495 | -0.1262/-0.1252/-0.1720 | -0.1411 |
| coco | e059 | val effective k | 2.9707 | 2.6322 | -0.3531/-0.3741/-0.2883 | -0.3385 |
| coco | e059 | train one-slot share | 0.3553 | 0.4100 | +0.0490/+0.0445/+0.0705 | +0.0547 |
| coco | e059 | val one-slot share | 0.0517 | 0.0850 | +0.0348/+0.0386/+0.0264 | +0.0333 |
| coco | e059 | train free_plan_agree | 0.4360 | 0.4488 | +0.0166/+0.0217/+0.0001 | +0.0128 |
| coco | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e059 | base_H | 0.9811 | 0.9773 | -0.0001/-0.0031/-0.0082 | -0.0038 |
| coco | e059 | dup | 0.5331 | 0.5224 | -0.0043/-0.0170/-0.0106 | -0.0106 |
| coco | e059 | val codon_joint | 0.3167 | 0.3252 | -0.0177/+0.0074/+0.0359 | +0.0085 |
| coco | e059 | train entropy | 0.4847 | 0.4727 | +0.0186/-0.0077/-0.0470 | -0.0120 |
| coco | e059 | train quant | 0.0224 | 0.0223 | +0.0002/+0.0006/-0.0011 | -0.0001 |
| coco | e059 | train text_code_kl | 0.4393 | 0.4279 | +0.0190/+0.0015/-0.0547 | -0.0114 |
| coco | e059 | train plan distill | 0.7377 | 0.7738 | +0.0330/+0.0172/+0.0579 | +0.0361 |
| coco | e059 | EMA eff. codewords | 53.1086 | 54.4055 | +1.3908/+1.7896/+0.7104 | +1.2969 |
| coco | e059 | EMA worst max ratio | 6.8181 | 4.5508 | +0.1918/-3.7119/-3.2818 | -2.2673 |
| nus | e059 | train effective k | 1.4056 | 1.3242 | -0.0857/-0.0843/-0.0742 | -0.0814 |
| nus | e059 | val effective k | 1.8175 | 1.6704 | -0.1681/-0.1708/-0.1021 | -0.1470 |
| nus | e059 | train one-slot share | 0.6190 | 0.6821 | +0.0670/+0.0664/+0.0561 | +0.0632 |
| nus | e059 | val one-slot share | 0.3257 | 0.3999 | +0.0872/+0.0873/+0.0482 | +0.0742 |
| nus | e059 | train free_plan_agree | 0.5511 | 0.5627 | +0.0172/+0.0184/-0.0009 | +0.0116 |
| nus | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e059 | base_H | 0.9854 | 0.9884 | +0.0015/+0.0020/+0.0057 | +0.0030 |
| nus | e059 | dup | 0.3925 | 0.3862 | +0.0011/-0.0033/-0.0166 | -0.0063 |
| nus | e059 | val codon_joint | 0.2010 | 0.1872 | +0.0005/-0.0154/-0.0264 | -0.0138 |
| nus | e059 | train entropy | 0.6232 | 0.6455 | -0.0033/+0.0371/+0.0328 | +0.0222 |
| nus | e059 | train quant | 0.0395 | 0.0414 | -0.0033/+0.0028/+0.0063 | +0.0019 |
| nus | e059 | train text_code_kl | 0.7001 | 0.7066 | -0.0273/+0.0645/-0.0178 | +0.0065 |
| nus | e059 | train plan distill | 0.8143 | 0.8416 | +0.0199/+0.0207/+0.0412 | +0.0273 |
| nus | e059 | EMA eff. codewords | 55.3012 | 55.6384 | +0.1845/+0.0466/+0.7806 | +0.3372 |
| nus | e059 | EMA worst max ratio | 4.5250 | 4.0416 | -1.4064/+0.1527/-0.1966 | -0.4834 |
| flickr | e059 | train effective k | 1.8057 | 1.6666 | -0.1541/-0.1257/-0.1373 | -0.1390 |
| flickr | e059 | val effective k | 2.6777 | 2.4358 | -0.2592/-0.2495/-0.2170 | -0.2419 |
| flickr | e059 | train one-slot share | 0.3884 | 0.4521 | +0.0697/+0.0587/+0.0626 | +0.0636 |
| flickr | e059 | val one-slot share | 0.0771 | 0.1063 | +0.0315/+0.0304/+0.0259 | +0.0293 |
| flickr | e059 | train free_plan_agree | 0.4986 | 0.5054 | +0.0095/+0.0064/+0.0045 | +0.0068 |
| flickr | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e059 | base_H | 0.9706 | 0.9730 | +0.0045/-0.0038/+0.0067 | +0.0025 |
| flickr | e059 | dup | 0.3012 | 0.2856 | -0.0060/-0.0076/-0.0333 | -0.0156 |
| flickr | e059 | val codon_joint | 0.4486 | 0.4611 | +0.0243/+0.0287/-0.0155 | +0.0125 |
| flickr | e059 | train entropy | 0.4200 | 0.4067 | -0.0124/-0.0293/+0.0019 | -0.0133 |
| flickr | e059 | train quant | 0.0198 | 0.0202 | -0.0001/-0.0018/+0.0029 | +0.0003 |
| flickr | e059 | train text_code_kl | 0.6210 | 0.6085 | +0.0073/-0.0514/+0.0067 | -0.0125 |
| flickr | e059 | train plan distill | 0.7108 | 0.7566 | +0.0493/+0.0403/+0.0479 | +0.0458 |
| flickr | e059 | EMA eff. codewords | 55.4684 | 55.6220 | -0.0537/-0.3647/+0.8793 | +0.1536 |
| flickr | e059 | EMA worst max ratio | 4.1348 | 4.0340 | +0.5599/+0.7427/-1.6047 | -0.1007 |

## BU0TFD P: **harm on flickr**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | +0.0165/-0.0137/-0.0002 | +0.0008 | -0.0016 | -0.0031 | 0.6174 / 0.4624 / 0.0031 | T T T T | no harm |
| nus | e009 | -0.0057/+0.0087/-0.0022 | +0.0003 | -0.0073 | -0.0021 | 0.7001 / 0.5602 / 0.0052 | T T T T | no harm |
| flickr | e009 | -0.0046/-0.0140/-0.0147 | -0.0111 | -0.0109 | +0.0135 | 0.7471 / 0.5734 / 0.0375 | F F T T | harm |

Layer 1 sparsity (BU0TFD; pre-registered direction: k up, one-slot down; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e044 | +0.2320/+0.2256/+0.2976 | -0.0112/-0.0068/-0.0220 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | coco | e044 | +0.1617/+0.1440/+0.1402 | -0.0519/-0.0472/-0.0410 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e009 | +0.1376/+0.1769/+0.2322 | -0.0321/-0.0392/-0.0797 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e009 | +0.1267/+0.0849/+0.1224 | -0.0649/-0.0420/-0.0660 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e009 | +0.2627/+0.1737/+0.2650 | -0.0122/-0.0052/-0.0093 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | flickr | e009 | +0.2882/+0.1732/+0.2884 | -0.0511/-0.0160/-0.0505 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e044 | train effective k | 1.9116 | 2.0602 | +0.1617/+0.1440/+0.1402 | +0.1486 |
| coco | e044 | val effective k | 2.9662 | 3.2180 | +0.2320/+0.2256/+0.2976 | +0.2517 |
| coco | e044 | train one-slot share | 0.3444 | 0.2977 | -0.0519/-0.0472/-0.0410 | -0.0467 |
| coco | e044 | val one-slot share | 0.0536 | 0.0403 | -0.0112/-0.0068/-0.0220 | -0.0134 |
| coco | e044 | train free_plan_agree | 0.4347 | 0.4301 | +0.0001/-0.0025/-0.0114 | -0.0046 |
| coco | e044 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e044 | base_H | 0.9795 | 0.9749 | +0.0020/+0.0002/-0.0162 | -0.0047 |
| coco | e044 | dup | 0.5376 | 0.5393 | +0.0018/+0.0091/-0.0060 | +0.0016 |
| coco | e044 | val codon_joint | 0.2925 | 0.2882 | +0.0016/-0.0166/+0.0023 | -0.0042 |
| coco | e044 | train entropy | 0.5151 | 0.5389 | +0.0294/+0.0262/+0.0157 | +0.0238 |
| coco | e044 | train quant | 0.0255 | 0.0269 | +0.0027/+0.0012/+0.0003 | +0.0014 |
| coco | e044 | train text_code_kl | 0.4656 | 0.4804 | +0.0179/+0.0138/+0.0126 | +0.0148 |
| coco | e044 | train plan distill | 0.7317 | 0.6824 | -0.0611/-0.0528/-0.0340 | -0.0493 |
| coco | e044 | EMA eff. codewords | 53.4396 | 53.8117 | +0.6618/+0.1372/+0.3171 | +0.3720 |
| coco | e044 | EMA worst max ratio | 6.7095 | 5.9824 | +0.5341/-1.5175/-1.1978 | -0.7271 |
| nus | e009 | train effective k | 1.5454 | 1.6567 | +0.1267/+0.0849/+0.1224 | +0.1113 |
| nus | e009 | val effective k | 1.9791 | 2.1613 | +0.1376/+0.1769/+0.2322 | +0.1823 |
| nus | e009 | train one-slot share | 0.5055 | 0.4479 | -0.0649/-0.0420/-0.0660 | -0.0577 |
| nus | e009 | val one-slot share | 0.2368 | 0.1864 | -0.0321/-0.0392/-0.0797 | -0.0503 |
| nus | e009 | train free_plan_agree | 0.5082 | 0.4987 | +0.0052/-0.0098/-0.0239 | -0.0095 |
| nus | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e009 | base_H | 0.9856 | 0.9847 | +0.0030/-0.0040/-0.0015 | -0.0008 |
| nus | e009 | dup | 0.4398 | 0.4471 | +0.0043/+0.0063/+0.0111 | +0.0073 |
| nus | e009 | val codon_joint | 0.1216 | 0.1244 | -0.0013/+0.0122/-0.0023 | +0.0029 |
| nus | e009 | train entropy | 0.8473 | 0.8441 | -0.0066/-0.0132/+0.0102 | -0.0032 |
| nus | e009 | train quant | 0.0612 | 0.0609 | -0.0000/-0.0030/+0.0019 | -0.0004 |
| nus | e009 | train text_code_kl | 1.0220 | 1.0259 | +0.0394/-0.0057/-0.0221 | +0.0039 |
| nus | e009 | train plan distill | 0.8114 | 0.7724 | -0.0657/-0.0283/-0.0230 | -0.0390 |
| nus | e009 | EMA eff. codewords | 58.7767 | 58.6538 | +0.0885/+0.1412/-0.5983 | -0.1229 |
| nus | e009 | EMA worst max ratio | 3.7640 | 3.6055 | -0.6234/+0.5434/-0.3954 | -0.1585 |
| flickr | e009 | train effective k | 2.3628 | 2.6128 | +0.2882/+0.1732/+0.2884 | +0.2499 |
| flickr | e009 | val effective k | 3.1142 | 3.3480 | +0.2627/+0.1737/+0.2650 | +0.2338 |
| flickr | e009 | train one-slot share | 0.1549 | 0.1157 | -0.0511/-0.0160/-0.0505 | -0.0392 |
| flickr | e009 | val one-slot share | 0.0325 | 0.0236 | -0.0122/-0.0052/-0.0093 | -0.0089 |
| flickr | e009 | train free_plan_agree | 0.4390 | 0.4367 | -0.0129/+0.0041/+0.0017 | -0.0023 |
| flickr | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e009 | base_H | 0.9634 | 0.9740 | +0.0198/+0.0015/+0.0105 | +0.0106 |
| flickr | e009 | dup | 0.4266 | 0.4375 | +0.0224/+0.0082/+0.0020 | +0.0109 |
| flickr | e009 | val codon_joint | 0.2197 | 0.2257 | -0.0052/+0.0263/-0.0029 | +0.0060 |
| flickr | e009 | train entropy | 0.7936 | 0.8029 | +0.0096/+0.0010/+0.0174 | +0.0093 |
| flickr | e009 | train quant | 0.0574 | 0.0576 | +0.0004/-0.0006/+0.0007 | +0.0002 |
| flickr | e009 | train text_code_kl | 1.0694 | 1.0875 | +0.0179/+0.0004/+0.0360 | +0.0181 |
| flickr | e009 | train plan distill | 0.5495 | 0.4732 | -0.0907/-0.0482/-0.0899 | -0.0763 |
| flickr | e009 | EMA eff. codewords | 58.8196 | 58.5167 | -0.6177/-0.7941/+0.5032 | -0.3029 |
| flickr | e009 | EMA worst max ratio | 3.0881 | 2.9718 | -0.3843/+0.7307/-0.6953 | -0.1163 |

## BU0TFD L: **harm on nus**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | +0.0164/-0.0014/-0.0016 | +0.0045 | -0.0094 | -0.0031 | 0.6125 / 0.4669 / 0.0031 | T T T T | no harm |
| nus | e059 | -0.0007/-0.0100/-0.0012 | -0.0040 | +0.0116 | +0.0010 | 0.6883 / 0.6075 / 0.0000 | T F T T | harm |
| flickr | e059 | +0.0007/+0.0119/+0.0149 | +0.0092 | -0.0096 | +0.0000 | 0.7114 / 0.6988 / 0.0010 | T T T T | no harm |

Layer 1 sparsity (BU0TFD; pre-registered direction: k up, one-slot down; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e059 | +0.2151/+0.1917/+0.3184 | -0.0100/-0.0043/-0.0225 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | coco | e059 | +0.1597/+0.1424/+0.1241 | -0.0544/-0.0513/-0.0363 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e059 | +0.1641/+0.1772/+0.1979 | -0.0627/-0.0699/-0.0795 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e059 | +0.0879/+0.0993/+0.1058 | -0.0540/-0.0664/-0.0698 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e059 | +0.2132/+0.2610/+0.2639 | -0.0139/-0.0235/-0.0213 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | flickr | e059 | +0.1681/+0.1351/+0.1706 | -0.0659/-0.0483/-0.0665 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e059 | train effective k | 1.8906 | 2.0327 | +0.1597/+0.1424/+0.1241 | +0.1421 |
| coco | e059 | val effective k | 2.9707 | 3.2125 | +0.2151/+0.1917/+0.3184 | +0.2417 |
| coco | e059 | train one-slot share | 0.3553 | 0.3080 | -0.0544/-0.0513/-0.0363 | -0.0474 |
| coco | e059 | val one-slot share | 0.0517 | 0.0394 | -0.0100/-0.0043/-0.0225 | -0.0123 |
| coco | e059 | train free_plan_agree | 0.4360 | 0.4344 | +0.0028/+0.0030/-0.0106 | -0.0016 |
| coco | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e059 | base_H | 0.9811 | 0.9787 | -0.0042/+0.0040/-0.0070 | -0.0024 |
| coco | e059 | dup | 0.5331 | 0.5425 | +0.0232/-0.0059/+0.0110 | +0.0094 |
| coco | e059 | val codon_joint | 0.3167 | 0.3151 | -0.0075/-0.0224/+0.0250 | -0.0016 |
| coco | e059 | train entropy | 0.4847 | 0.5054 | +0.0320/+0.0273/+0.0029 | +0.0207 |
| coco | e059 | train quant | 0.0224 | 0.0236 | +0.0016/+0.0028/-0.0007 | +0.0012 |
| coco | e059 | train text_code_kl | 0.4393 | 0.4654 | +0.0535/+0.0362/-0.0116 | +0.0260 |
| coco | e059 | train plan distill | 0.7377 | 0.6881 | -0.0628/-0.0558/-0.0302 | -0.0496 |
| coco | e059 | EMA eff. codewords | 53.1086 | 53.3048 | +1.2959/-0.2171/-0.4902 | +0.1962 |
| coco | e059 | EMA worst max ratio | 6.8181 | 6.3837 | +1.3315/-1.7034/-0.9312 | -0.4344 |
| nus | e059 | train effective k | 1.4056 | 1.5033 | +0.0879/+0.0993/+0.1058 | +0.0977 |
| nus | e059 | val effective k | 1.8175 | 1.9972 | +0.1641/+0.1772/+0.1979 | +0.1797 |
| nus | e059 | train one-slot share | 0.6190 | 0.5555 | -0.0540/-0.0664/-0.0698 | -0.0634 |
| nus | e059 | val one-slot share | 0.3257 | 0.2550 | -0.0627/-0.0699/-0.0795 | -0.0707 |
| nus | e059 | train free_plan_agree | 0.5511 | 0.5484 | -0.0025/-0.0036/-0.0023 | -0.0028 |
| nus | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e059 | base_H | 0.9854 | 0.9894 | +0.0034/+0.0066/+0.0020 | +0.0040 |
| nus | e059 | dup | 0.3925 | 0.3810 | -0.0102/-0.0076/-0.0169 | -0.0116 |
| nus | e059 | val codon_joint | 0.2010 | 0.1948 | -0.0029/-0.0078/-0.0079 | -0.0062 |
| nus | e059 | train entropy | 0.6232 | 0.6174 | -0.0026/+0.0015/-0.0166 | -0.0059 |
| nus | e059 | train quant | 0.0395 | 0.0403 | -0.0028/+0.0044/+0.0009 | +0.0008 |
| nus | e059 | train text_code_kl | 0.7001 | 0.6823 | -0.0584/+0.0207/-0.0156 | -0.0178 |
| nus | e059 | train plan distill | 0.8143 | 0.7747 | -0.0360/-0.0417/-0.0411 | -0.0396 |
| nus | e059 | EMA eff. codewords | 55.3012 | 55.6713 | +0.1765/+0.1920/+0.7420 | +0.3702 |
| nus | e059 | EMA worst max ratio | 4.5250 | 4.4336 | -1.4019/+1.3287/-0.2011 | -0.0914 |
| flickr | e059 | train effective k | 1.8057 | 1.9636 | +0.1681/+0.1351/+0.1706 | +0.1579 |
| flickr | e059 | val effective k | 2.6777 | 2.9237 | +0.2132/+0.2610/+0.2639 | +0.2461 |
| flickr | e059 | train one-slot share | 0.3884 | 0.3282 | -0.0659/-0.0483/-0.0665 | -0.0602 |
| flickr | e059 | val one-slot share | 0.0771 | 0.0575 | -0.0139/-0.0235/-0.0213 | -0.0196 |
| flickr | e059 | train free_plan_agree | 0.4986 | 0.5031 | +0.0122/-0.0033/+0.0048 | +0.0045 |
| flickr | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e059 | base_H | 0.9706 | 0.9729 | +0.0005/-0.0024/+0.0089 | +0.0023 |
| flickr | e059 | dup | 0.3012 | 0.3107 | +0.0318/-0.0091/+0.0060 | +0.0096 |
| flickr | e059 | val codon_joint | 0.4486 | 0.4386 | -0.0251/+0.0161/-0.0212 | -0.0100 |
| flickr | e059 | train entropy | 0.4200 | 0.4322 | +0.0347/+0.0004/+0.0015 | +0.0122 |
| flickr | e059 | train quant | 0.0198 | 0.0216 | +0.0021/+0.0027/+0.0007 | +0.0018 |
| flickr | e059 | train text_code_kl | 0.6210 | 0.6305 | +0.0191/-0.0056/+0.0149 | +0.0095 |
| flickr | e059 | train plan distill | 0.7108 | 0.6524 | -0.0733/-0.0355/-0.0661 | -0.0583 |
| flickr | e059 | EMA eff. codewords | 55.4684 | 55.0791 | -1.0229/-0.9163/+0.7714 | -0.3893 |
| flickr | e059 | EMA worst max ratio | 4.1348 | 4.2439 | +0.3535/+1.2016/-1.2277 | +0.1091 |

