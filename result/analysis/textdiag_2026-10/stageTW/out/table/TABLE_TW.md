# TW table: BU0TW = BU0 with the top-p window {'coco': ('0.4', '0.8'), 'nus': ('0.3', '0.7'), 'flickr': ('0.4', '0.8')} instead of {'coco': ('0.6', '0.95'), 'nus': ('0.4', '0.8'), 'flickr': ('0.6', '0.95')} (Delta = arm - BU0, paired by seed; validation split, trainer in-run eval + training-EMA usage; P and L are two epochs of the same runs; not a significance test)

## P: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | +0.0066/+0.0011/-0.0096 | -0.0006 | +0.0313 | -0.0031 | 0.6174 / 0.4624 / 0.0031 | T T T T | no harm |
| nus | e009 | -0.0057/-0.0046/+0.0068 | -0.0011 | +0.0079 | -0.0052 | 0.7001 / 0.5602 / 0.0052 | T T T T | no harm |
| flickr | e009 | -0.0001/-0.0108/+0.0040 | -0.0023 | +0.0385 | -0.0302 | 0.7471 / 0.5734 / 0.0375 | T T T T | no harm |

Layer 1 sparsity (pre-registered direction: effective k down AND one-slot share up; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e044 | -0.8809/-0.7701/-0.7908 | +0.1288/+0.1194/+0.1213 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | coco | e044 | -0.4351/-0.4348/-0.4511 | +0.2133/+0.2107/+0.2174 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e009 | -0.3981/-0.4171/-0.3515 | +0.2060/+0.2184/+0.1880 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e009 | -0.1812/-0.2385/-0.2305 | +0.1352/+0.1789/+0.1767 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e009 | -0.8959/-0.8714/-0.8254 | +0.1217/+0.1083/+0.1153 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | flickr | e009 | -0.6103/-0.7338/-0.6101 | +0.2029/+0.2613/+0.1976 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e044 | train effective k | 1.9116 | 1.4713 | -0.4351/-0.4348/-0.4511 | -0.4403 |
| coco | e044 | val effective k | 2.9662 | 2.1523 | -0.8809/-0.7701/-0.7908 | -0.8139 |
| coco | e044 | train one-slot share | 0.3444 | 0.5582 | +0.2133/+0.2107/+0.2174 | +0.2138 |
| coco | e044 | val one-slot share | 0.0536 | 0.1768 | +0.1288/+0.1194/+0.1213 | +0.1232 |
| coco | e044 | train free_plan_agree | 0.4347 | 0.4595 | +0.0360/+0.0217/+0.0167 | +0.0248 |
| coco | e044 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e044 | base_H | 0.9795 | 0.9814 | +0.0047/+0.0066/-0.0058 | +0.0018 |
| coco | e044 | dup | 0.5376 | 0.5064 | -0.0401/-0.0218/-0.0319 | -0.0313 |
| coco | e044 | val codon_joint | 0.2925 | 0.3080 | +0.0170/+0.0063/+0.0234 | +0.0156 |
| coco | e044 | train entropy | 0.5151 | 0.4853 | -0.0142/-0.0196/-0.0557 | -0.0298 |
| coco | e044 | train quant | 0.0255 | 0.0239 | +0.0001/-0.0003/-0.0047 | -0.0016 |
| coco | e044 | train text_code_kl | 0.4656 | 0.4311 | -0.0269/-0.0437/-0.0329 | -0.0345 |
| coco | e044 | train plan distill | 0.7317 | 0.8926 | +0.1564/+0.1561/+0.1701 | +0.1609 |
| coco | e044 | EMA eff. codewords | 53.4396 | 55.2375 | +1.8267/+1.9559/+1.6110 | +1.7979 |
| coco | e044 | EMA worst max ratio | 6.7095 | 4.1004 | -2.1715/-3.2092/-2.4468 | -2.6092 |
| nus | e009 | train effective k | 1.5454 | 1.3286 | -0.1812/-0.2385/-0.2305 | -0.2167 |
| nus | e009 | val effective k | 1.9791 | 1.5902 | -0.3981/-0.4171/-0.3515 | -0.3889 |
| nus | e009 | train one-slot share | 0.5055 | 0.6691 | +0.1352/+0.1789/+0.1767 | +0.1636 |
| nus | e009 | val one-slot share | 0.2368 | 0.4409 | +0.2060/+0.2184/+0.1880 | +0.2041 |
| nus | e009 | train free_plan_agree | 0.5082 | 0.5348 | +0.0336/+0.0292/+0.0171 | +0.0266 |
| nus | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e009 | base_H | 0.9856 | 0.9849 | +0.0010/-0.0035/+0.0006 | -0.0006 |
| nus | e009 | dup | 0.4398 | 0.4319 | -0.0213/+0.0053/-0.0076 | -0.0079 |
| nus | e009 | val codon_joint | 0.1216 | 0.1221 | -0.0002/+0.0008/+0.0011 | +0.0006 |
| nus | e009 | train entropy | 0.8473 | 0.8346 | -0.0172/-0.0129/-0.0080 | -0.0127 |
| nus | e009 | train quant | 0.0612 | 0.0608 | -0.0003/-0.0024/+0.0014 | -0.0004 |
| nus | e009 | train text_code_kl | 1.0220 | 1.0234 | +0.0459/+0.0028/-0.0445 | +0.0014 |
| nus | e009 | train plan distill | 0.8114 | 0.8878 | +0.0508/+0.0880/+0.0905 | +0.0765 |
| nus | e009 | EMA eff. codewords | 58.7767 | 58.6890 | +0.0440/+0.2410/-0.5480 | -0.0877 |
| nus | e009 | EMA worst max ratio | 3.7640 | 3.6528 | +0.0114/-0.3750/+0.0300 | -0.1112 |
| flickr | e009 | train effective k | 2.3628 | 1.7114 | -0.6103/-0.7338/-0.6101 | -0.6514 |
| flickr | e009 | val effective k | 3.1142 | 2.2499 | -0.8959/-0.8714/-0.8254 | -0.8643 |
| flickr | e009 | train one-slot share | 0.1549 | 0.3755 | +0.2029/+0.2613/+0.1976 | +0.2206 |
| flickr | e009 | val one-slot share | 0.0325 | 0.1476 | +0.1217/+0.1083/+0.1153 | +0.1151 |
| flickr | e009 | train free_plan_agree | 0.4390 | 0.4578 | +0.0209/+0.0030/+0.0325 | +0.0188 |
| flickr | e009 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e009 | base_H | 0.9634 | 0.9754 | +0.0236/+0.0004/+0.0122 | +0.0121 |
| flickr | e009 | dup | 0.4266 | 0.3881 | -0.0184/-0.0316/-0.0656 | -0.0385 |
| flickr | e009 | val codon_joint | 0.2197 | 0.2266 | +0.0220/+0.0071/-0.0084 | +0.0069 |
| flickr | e009 | train entropy | 0.7936 | 0.7789 | -0.0350/-0.0301/+0.0210 | -0.0147 |
| flickr | e009 | train quant | 0.0574 | 0.0552 | -0.0046/-0.0051/+0.0031 | -0.0022 |
| flickr | e009 | train text_code_kl | 1.0694 | 0.9848 | -0.1242/+0.0147/-0.1441 | -0.0845 |
| flickr | e009 | train plan distill | 0.5495 | 0.7763 | +0.2042/+0.2754/+0.2009 | +0.2268 |
| flickr | e009 | EMA eff. codewords | 58.8196 | 59.3029 | +0.5038/+0.1241/+0.8221 | +0.4833 |
| flickr | e009 | EMA worst max ratio | 3.0881 | 2.6403 | -0.3022/-0.4339/-0.6075 | -0.4479 |

## L: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | +0.0138/+0.0047/-0.0149 | +0.0012 | +0.0241 | -0.0021 | 0.6125 / 0.4669 / 0.0031 | T T T T | no harm |
| nus | e059 | +0.0049/-0.0086/+0.0013 | -0.0008 | +0.0067 | +0.0000 | 0.6883 / 0.6075 / 0.0000 | T T T T | no harm |
| flickr | e059 | +0.0048/+0.0037/+0.0066 | +0.0050 | +0.0163 | -0.0010 | 0.7114 / 0.6988 / 0.0010 | T T T T | no harm |

Layer 1 sparsity (pre-registered direction: effective k down AND one-slot share up; per seed met / partial / not met):

| route | dataset | epoch | d eff-k s42/43/44 | d one-slot s42/43/44 | labels | summary |
|---|---|---|---|---|---|---|
| primary D (val) | coco | e059 | -0.8821/-0.7928/-0.7801 | +0.1297/+0.1226/+0.1192 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | coco | e059 | -0.4293/-0.4207/-0.4473 | +0.2138/+0.2077/+0.2202 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | nus | e059 | -0.2914/-0.3354/-0.2880 | +0.1681/+0.2044/+0.1748 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | nus | e059 | -0.1536/-0.1718/-0.1607 | +0.1244/+0.1436/+0.1315 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| primary D (val) | flickr | e059 | -0.7594/-0.7856/-0.7576 | +0.1834/+0.1986/+0.1886 | met/met/met | met 3/3, partial 0/3, not met 0/3 |
| secondary T (train) | flickr | e059 | -0.4034/-0.4010/-0.3908 | +0.2211/+0.2332/+0.2191 | met/met/met | met 3/3, partial 0/3, not met 0/3 |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e059 | train effective k | 1.8906 | 1.4582 | -0.4293/-0.4207/-0.4473 | -0.4324 |
| coco | e059 | val effective k | 2.9707 | 2.1524 | -0.8821/-0.7928/-0.7801 | -0.8183 |
| coco | e059 | train one-slot share | 0.3553 | 0.5692 | +0.2138/+0.2077/+0.2202 | +0.2139 |
| coco | e059 | val one-slot share | 0.0517 | 0.1755 | +0.1297/+0.1226/+0.1192 | +0.1238 |
| coco | e059 | train free_plan_agree | 0.4360 | 0.4650 | +0.0410/+0.0279/+0.0181 | +0.0290 |
| coco | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| coco | e059 | base_H | 0.9811 | 0.9818 | +0.0075/-0.0052/-0.0004 | +0.0006 |
| coco | e059 | dup | 0.5331 | 0.5089 | -0.0313/-0.0174/-0.0237 | -0.0241 |
| coco | e059 | val codon_joint | 0.3167 | 0.3349 | +0.0075/+0.0057/+0.0413 | +0.0182 |
| coco | e059 | train entropy | 0.4847 | 0.4629 | +0.0087/-0.0252/-0.0491 | -0.0218 |
| coco | e059 | train quant | 0.0224 | 0.0212 | +0.0010/-0.0009/-0.0039 | -0.0013 |
| coco | e059 | train text_code_kl | 0.4393 | 0.4139 | -0.0012/-0.0346/-0.0405 | -0.0254 |
| coco | e059 | train plan distill | 0.7377 | 0.8928 | +0.1505/+0.1477/+0.1669 | +0.1550 |
| coco | e059 | EMA eff. codewords | 53.1086 | 54.3833 | +0.6878/+1.7725/+1.3637 | +1.2747 |
| coco | e059 | EMA worst max ratio | 6.8181 | 5.0578 | +0.6593/-3.0954/-2.8446 | -1.7602 |
| nus | e059 | train effective k | 1.4056 | 1.2436 | -0.1536/-0.1718/-0.1607 | -0.1620 |
| nus | e059 | val effective k | 1.8175 | 1.5125 | -0.2914/-0.3354/-0.2880 | -0.3049 |
| nus | e059 | train one-slot share | 0.6190 | 0.7521 | +0.1244/+0.1436/+0.1315 | +0.1331 |
| nus | e059 | val one-slot share | 0.3257 | 0.5081 | +0.1681/+0.2044/+0.1748 | +0.1824 |
| nus | e059 | train free_plan_agree | 0.5511 | 0.5797 | +0.0215/+0.0325/+0.0315 | +0.0285 |
| nus | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| nus | e059 | base_H | 0.9854 | 0.9879 | +0.0001/+0.0054/+0.0020 | +0.0025 |
| nus | e059 | dup | 0.3925 | 0.3859 | +0.0017/-0.0072/-0.0145 | -0.0067 |
| nus | e059 | val codon_joint | 0.2010 | 0.1851 | -0.0100/-0.0150/-0.0228 | -0.0159 |
| nus | e059 | train entropy | 0.6232 | 0.6396 | +0.0152/+0.0093/+0.0244 | +0.0163 |
| nus | e059 | train quant | 0.0395 | 0.0423 | -0.0001/+0.0040/+0.0046 | +0.0028 |
| nus | e059 | train text_code_kl | 0.7001 | 0.7062 | -0.0140/+0.0187/+0.0135 | +0.0061 |
| nus | e059 | train plan distill | 0.8143 | 0.8595 | +0.0477/+0.0458/+0.0419 | +0.0451 |
| nus | e059 | EMA eff. codewords | 55.3012 | 55.0939 | -0.7027/-0.0398/+0.1208 | -0.2073 |
| nus | e059 | EMA worst max ratio | 4.5250 | 4.9350 | -0.4454/+0.8212/+0.8541 | +0.4100 |
| flickr | e059 | train effective k | 1.8057 | 1.4073 | -0.4034/-0.4010/-0.3908 | -0.3984 |
| flickr | e059 | val effective k | 2.6777 | 1.9101 | -0.7594/-0.7856/-0.7576 | -0.7676 |
| flickr | e059 | train one-slot share | 0.3884 | 0.6129 | +0.2211/+0.2332/+0.2191 | +0.2245 |
| flickr | e059 | val one-slot share | 0.0771 | 0.2673 | +0.1834/+0.1986/+0.1886 | +0.1902 |
| flickr | e059 | train free_plan_agree | 0.4986 | 0.5412 | +0.0508/+0.0400/+0.0370 | +0.0426 |
| flickr | e059 | val free_plan_agree | 0.0000 | 0.0000 | +0.0000/+0.0000/+0.0000 | +0.0000 |
| flickr | e059 | base_H | 0.9706 | 0.9722 | +0.0033/+0.0039/-0.0022 | +0.0017 |
| flickr | e059 | dup | 0.3012 | 0.2849 | -0.0131/-0.0162/-0.0196 | -0.0163 |
| flickr | e059 | val codon_joint | 0.4486 | 0.4110 | -0.0005/-0.0455/-0.0668 | -0.0376 |
| flickr | e059 | train entropy | 0.4200 | 0.4383 | +0.0041/+0.0161/+0.0345 | +0.0183 |
| flickr | e059 | train quant | 0.0198 | 0.0223 | -0.0004/+0.0021/+0.0058 | +0.0025 |
| flickr | e059 | train text_code_kl | 0.6210 | 0.6084 | +0.0113/-0.0706/+0.0216 | -0.0126 |
| flickr | e059 | train plan distill | 0.7108 | 0.8249 | +0.1075/+0.1216/+0.1132 | +0.1141 |
| flickr | e059 | EMA eff. codewords | 55.4684 | 56.0290 | -0.0381/+0.3586/+1.3613 | +0.5606 |
| flickr | e059 | EMA worst max ratio | 4.1348 | 3.9756 | +0.0281/-0.1197/-0.3858 | -0.1591 |

