# EK table: BU0DE0 = BU0 with --dna_entropy_weight 0.0 (Delta = arm - BU0, paired by seed; validation split, trainer in-run eval + training-EMA usage; not a significance test)

## P: **harm on coco**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | -0.0151/+0.0004/-0.0189 | -0.0112 | -0.0199 | -0.0010 | 0.6174 / 0.4624 / 0.0031 | F T T T | harm |
| nus | e009 | +0.0065/+0.0049/+0.0022 | +0.0045 | -0.0428 | +0.0042 | 0.7001 / 0.5602 / 0.0052 | T T T T | no harm |
| flickr | e009 | -0.0095/-0.0017/+0.0013 | -0.0033 | -0.0055 | -0.0146 | 0.7471 / 0.5734 / 0.0375 | T T T T | no harm |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e044 | base_H | 0.9795 | 0.9641 | -0.0070/-0.0066/-0.0326 | -0.0154 |
| coco | e044 | dup | 0.5376 | 0.5576 | +0.0124/+0.0278/+0.0196 | +0.0199 |
| coco | e044 | val codon_joint | 0.2925 | 0.0674 | -0.2288/-0.2279/-0.2184 | -0.2251 |
| coco | e044 | train entropy (unweighted) | 0.5151 | 0.9412 | +0.4410/+0.4434/+0.3939 | +0.4261 |
| coco | e044 | train quant | 0.0255 | 0.0544 | +0.0293/+0.0296/+0.0278 | +0.0289 |
| coco | e044 | train base balance | 0.0234 | 0.0094 | -0.0149/-0.0160/-0.0112 | -0.0140 |
| coco | e044 | train text_code_kl | 0.4656 | 0.4723 | +0.0166/-0.0039/+0.0074 | +0.0067 |
| coco | e044 | EMA eff. codewords | 53.4396 | 53.4056 | +0.3308/+0.1894/-0.6223 | -0.0340 |
| coco | e044 | EMA worst max ratio | 6.7095 | 6.7465 | -0.2092/-1.3358/+1.6559 | +0.0370 |
| nus | e009 | base_H | 0.9856 | 0.9713 | -0.0046/-0.0153/-0.0229 | -0.0143 |
| nus | e009 | dup | 0.4398 | 0.4826 | +0.0224/+0.0358/+0.0703 | +0.0428 |
| nus | e009 | val codon_joint | 0.1216 | 0.0343 | -0.0831/-0.0904/-0.0882 | -0.0872 |
| nus | e009 | train entropy (unweighted) | 0.8473 | 1.1192 | +0.2598/+0.2729/+0.2832 | +0.2719 |
| nus | e009 | train quant | 0.0612 | 0.0811 | +0.0203/+0.0178/+0.0215 | +0.0199 |
| nus | e009 | train base balance | 0.0109 | 0.0052 | -0.0057/-0.0054/-0.0061 | -0.0057 |
| nus | e009 | train text_code_kl | 1.0220 | 1.0636 | +0.0551/+0.0237/+0.0458 | +0.0416 |
| nus | e009 | EMA eff. codewords | 58.7767 | 57.9117 | -0.9105/-0.2416/-1.4430 | -0.8650 |
| nus | e009 | EMA worst max ratio | 3.7640 | 4.0439 | -0.6171/+0.1484/+1.3084 | +0.2799 |
| flickr | e009 | base_H | 0.9634 | 0.9567 | -0.0034/-0.0018/-0.0146 | -0.0066 |
| flickr | e009 | dup | 0.4266 | 0.4321 | +0.0091/+0.0038/+0.0036 | +0.0055 |
| flickr | e009 | val codon_joint | 0.2197 | 0.0438 | -0.1765/-0.1687/-0.1824 | -0.1759 |
| flickr | e009 | train entropy (unweighted) | 0.7936 | 1.1048 | +0.3083/+0.3037/+0.3217 | +0.3113 |
| flickr | e009 | train quant | 0.0574 | 0.0832 | +0.0252/+0.0246/+0.0276 | +0.0258 |
| flickr | e009 | train base balance | 0.0192 | 0.0066 | -0.0134/-0.0122/-0.0122 | -0.0126 |
| flickr | e009 | train text_code_kl | 1.0694 | 1.0837 | -0.0233/+0.0618/+0.0045 | +0.0143 |
| flickr | e009 | EMA eff. codewords | 58.8196 | 58.8425 | -0.1602/-0.1050/+0.3340 | +0.0229 |
| flickr | e009 | EMA worst max ratio | 3.0881 | 3.3059 | +0.0529/+0.1818/+0.4187 | +0.2178 |

## L: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | -0.0013/+0.0132/-0.0143 | -0.0008 | -0.0206 | -0.0031 | 0.6125 / 0.4669 / 0.0031 | T T T T | no harm |
| nus | e059 | +0.0137/-0.0087/-0.0038 | +0.0004 | -0.0350 | +0.0010 | 0.6883 / 0.6075 / 0.0000 | T T T T | no harm |
| flickr | e059 | -0.0096/+0.0012/+0.0032 | -0.0017 | +0.0061 | -0.0010 | 0.7114 / 0.6988 / 0.0010 | T T T T | no harm |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e059 | base_H | 0.9811 | 0.9647 | -0.0171/-0.0077/-0.0244 | -0.0164 |
| coco | e059 | dup | 0.5331 | 0.5537 | +0.0169/+0.0131/+0.0319 | +0.0206 |
| coco | e059 | val codon_joint | 0.3167 | 0.0746 | -0.2547/-0.2527/-0.2191 | -0.2421 |
| coco | e059 | train entropy (unweighted) | 0.4847 | 0.9286 | +0.4708/+0.4537/+0.4072 | +0.4439 |
| coco | e059 | train quant | 0.0224 | 0.0514 | +0.0298/+0.0293/+0.0279 | +0.0290 |
| coco | e059 | train base balance | 0.0239 | 0.0095 | -0.0157/-0.0162/-0.0111 | -0.0143 |
| coco | e059 | train text_code_kl | 0.4393 | 0.4508 | +0.0254/+0.0109/-0.0019 | +0.0115 |
| coco | e059 | EMA eff. codewords | 53.1086 | 53.6166 | +0.4623/+0.5413/+0.5205 | +0.5080 |
| coco | e059 | EMA worst max ratio | 6.8181 | 5.9039 | +0.5217/-0.8226/-2.4415 | -0.9141 |
| nus | e059 | base_H | 0.9854 | 0.9725 | -0.0134/-0.0137/-0.0118 | -0.0129 |
| nus | e059 | dup | 0.3925 | 0.4275 | +0.0566/+0.0269/+0.0216 | +0.0350 |
| nus | e059 | val codon_joint | 0.2010 | 0.0419 | -0.1517/-0.1623/-0.1634 | -0.1591 |
| nus | e059 | train entropy (unweighted) | 0.6232 | 1.0581 | +0.4193/+0.4450/+0.4402 | +0.4348 |
| nus | e059 | train quant | 0.0395 | 0.0666 | +0.0245/+0.0282/+0.0284 | +0.0271 |
| nus | e059 | train base balance | 0.0147 | 0.0062 | -0.0078/-0.0084/-0.0095 | -0.0086 |
| nus | e059 | train text_code_kl | 0.7001 | 0.6919 | -0.0249/+0.0069/-0.0067 | -0.0083 |
| nus | e059 | EMA eff. codewords | 55.3012 | 53.6337 | -1.5647/-1.2972/-2.1404 | -1.6674 |
| nus | e059 | EMA worst max ratio | 4.5250 | 4.9980 | -0.8321/+1.3744/+0.8767 | +0.4730 |
| flickr | e059 | base_H | 0.9706 | 0.9592 | -0.0142/-0.0100/-0.0100 | -0.0114 |
| flickr | e059 | dup | 0.3012 | 0.2950 | -0.0067/-0.0056/-0.0062 | -0.0061 |
| flickr | e059 | val codon_joint | 0.4486 | 0.0668 | -0.3686/-0.3653/-0.4115 | -0.3818 |
| flickr | e059 | train entropy (unweighted) | 0.4200 | 0.9751 | +0.5505/+0.5539/+0.5609 | +0.5551 |
| flickr | e059 | train quant | 0.0198 | 0.0568 | +0.0358/+0.0370/+0.0382 | +0.0370 |
| flickr | e059 | train base balance | 0.0296 | 0.0081 | -0.0198/-0.0186/-0.0261 | -0.0215 |
| flickr | e059 | train text_code_kl | 0.6210 | 0.6237 | +0.0585/-0.0312/-0.0192 | +0.0027 |
| flickr | e059 | EMA eff. codewords | 55.4684 | 54.0154 | -1.8176/-1.9366/-0.6050 | -1.4530 |
| flickr | e059 | EMA worst max ratio | 4.1348 | 5.9895 | +1.3701/+2.0817/+2.1123 | +1.8547 |

## BU0DE0 - BU0DN0 (descriptive only; BU0DN0 = whole dna term removed, stageQR; mean over seeds 42/43/44)

| endpoint | dataset | epoch | d mAP@R | d unique | d dead |
|---|---|---|---|---|---|
| P | coco | e044 | -0.0069 | -0.0023 | +0.0010 |
| P | nus | e009 | -0.0008 | -0.0105 | +0.0052 |
| P | flickr | e009 | -0.0014 | +0.0185 | -0.0146 |
| L | coco | e059 | -0.0022 | -0.0073 | -0.0010 |
| L | nus | e059 | +0.0067 | -0.0165 | +0.0000 |
| L | flickr | e059 | +0.0060 | +0.0166 | -0.0021 |

Report-only readings, BU0DE0 - BU0DN0 (descriptive; supervision R3):

| endpoint | dataset | epoch | quantity | mean delta |
|---|---|---|---|---|
| P | coco | e044 | base_H | -0.0010 |
| P | coco | e044 | dup | +0.0023 |
| P | coco | e044 | val codon_joint | -0.0025 |
| P | coco | e044 | train entropy (unweighted) | NA |
| P | coco | e044 | train quant | +0.0004 |
| P | coco | e044 | train base balance | NA |
| P | coco | e044 | train text_code_kl | +0.0115 |
| P | coco | e044 | EMA eff. codewords | -0.4823 |
| P | coco | e044 | EMA worst max ratio | -0.0119 |
| P | nus | e009 | base_H | -0.0080 |
| P | nus | e009 | dup | +0.0105 |
| P | nus | e009 | val codon_joint | +0.0003 |
| P | nus | e009 | train entropy (unweighted) | NA |
| P | nus | e009 | train quant | +0.0001 |
| P | nus | e009 | train base balance | NA |
| P | nus | e009 | train text_code_kl | +0.0163 |
| P | nus | e009 | EMA eff. codewords | -0.5365 |
| P | nus | e009 | EMA worst max ratio | +0.0906 |
| P | flickr | e009 | base_H | +0.0090 |
| P | flickr | e009 | dup | -0.0185 |
| P | flickr | e009 | val codon_joint | +0.0001 |
| P | flickr | e009 | train entropy (unweighted) | NA |
| P | flickr | e009 | train quant | +0.0010 |
| P | flickr | e009 | train base balance | NA |
| P | flickr | e009 | train text_code_kl | -0.0259 |
| P | flickr | e009 | EMA eff. codewords | +0.3665 |
| P | flickr | e009 | EMA worst max ratio | +0.1013 |
| L | coco | e059 | base_H | -0.0002 |
| L | coco | e059 | dup | +0.0073 |
| L | coco | e059 | val codon_joint | +0.0019 |
| L | coco | e059 | train entropy (unweighted) | NA |
| L | coco | e059 | train quant | -0.0006 |
| L | coco | e059 | train base balance | NA |
| L | coco | e059 | train text_code_kl | +0.0184 |
| L | coco | e059 | EMA eff. codewords | -0.1495 |
| L | coco | e059 | EMA worst max ratio | +0.1414 |
| L | nus | e059 | base_H | -0.0060 |
| L | nus | e059 | dup | +0.0165 |
| L | nus | e059 | val codon_joint | +0.0008 |
| L | nus | e059 | train entropy (unweighted) | NA |
| L | nus | e059 | train quant | -0.0010 |
| L | nus | e059 | train base balance | NA |
| L | nus | e059 | train text_code_kl | +0.0050 |
| L | nus | e059 | EMA eff. codewords | +0.2867 |
| L | nus | e059 | EMA worst max ratio | -0.8687 |
| L | flickr | e059 | base_H | +0.0073 |
| L | flickr | e059 | dup | -0.0166 |
| L | flickr | e059 | val codon_joint | +0.0029 |
| L | flickr | e059 | train entropy (unweighted) | NA |
| L | flickr | e059 | train quant | -0.0013 |
| L | flickr | e059 | train base balance | NA |
| L | flickr | e059 | train text_code_kl | -0.0017 |
| L | flickr | e059 | EMA eff. codewords | -0.0879 |
| L | flickr | e059 | EMA worst max ratio | +1.2380 |

