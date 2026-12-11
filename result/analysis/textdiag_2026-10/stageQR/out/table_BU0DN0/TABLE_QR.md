# QR table: BU0DN0 = BU0 with --lambda_dna 0.0 (Delta = arm - BU0, paired by seed; validation split, trainer in-run eval + training-EMA usage; not a significance test)

## P: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | -0.0021/-0.0156/+0.0047 | -0.0043 | -0.0176 | -0.0021 | 0.6174 / 0.4624 / 0.0031 | T T T T | no harm |
| nus | e009 | -0.0005/+0.0079/+0.0086 | +0.0053 | -0.0323 | -0.0010 | 0.7001 / 0.5602 / 0.0052 | T T T T | no harm |
| flickr | e009 | -0.0114/-0.0056/+0.0113 | -0.0019 | -0.0240 | +0.0000 | 0.7471 / 0.5734 / 0.0375 | T T T T | no harm |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e044 | base_H | 0.9795 | 0.9651 | -0.0107/-0.0106/-0.0220 | -0.0144 |
| coco | e044 | dup | 0.5376 | 0.5553 | +0.0063/+0.0299/+0.0167 | +0.0176 |
| coco | e044 | val codon_joint | 0.2925 | 0.0699 | -0.2287/-0.2216/-0.2175 | -0.2226 |
| coco | e044 | train entropy | 0.5151 | NA | NA/NA/NA | NA |
| coco | e044 | train quant | 0.0255 | 0.0540 | +0.0318/+0.0281/+0.0256 | +0.0285 |
| coco | e044 | EMA eff. codewords | 53.4396 | 53.8878 | +1.4644/-0.4731/+0.3533 | +0.4482 |
| coco | e044 | EMA worst max ratio | 6.7095 | 6.7584 | -0.2439/+0.8781/-0.4877 | +0.0488 |
| nus | e009 | base_H | 0.9856 | 0.9793 | -0.0013/-0.0047/-0.0128 | -0.0063 |
| nus | e009 | dup | 0.4398 | 0.4721 | +0.0166/+0.0246/+0.0558 | +0.0323 |
| nus | e009 | val codon_joint | 0.1216 | 0.0340 | -0.0831/-0.0925/-0.0872 | -0.0876 |
| nus | e009 | train entropy | 0.8473 | NA | NA/NA/NA | NA |
| nus | e009 | train quant | 0.0612 | 0.0809 | +0.0191/+0.0186/+0.0215 | +0.0197 |
| nus | e009 | EMA eff. codewords | 58.7767 | 58.4481 | -0.4622/+0.1116/-0.6352 | -0.3286 |
| nus | e009 | EMA worst max ratio | 3.7640 | 3.9533 | -0.7408/+0.7451/+0.5638 | +0.1893 |
| flickr | e009 | base_H | 0.9634 | 0.9478 | -0.0376/-0.0115/+0.0023 | -0.0156 |
| flickr | e009 | dup | 0.4266 | 0.4506 | +0.0549/+0.0002/+0.0169 | +0.0240 |
| flickr | e009 | val codon_joint | 0.2197 | 0.0437 | -0.1748/-0.1694/-0.1839 | -0.1760 |
| flickr | e009 | train entropy | 0.7936 | NA | NA/NA/NA | NA |
| flickr | e009 | train quant | 0.0574 | 0.0822 | +0.0265/+0.0232/+0.0248 | +0.0248 |
| flickr | e009 | EMA eff. codewords | 58.8196 | 58.4760 | +0.0265/-0.4643/-0.5928 | -0.3436 |
| flickr | e009 | EMA worst max ratio | 3.0881 | 3.2045 | -0.0282/+0.4473/-0.0698 | +0.1164 |

## L: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | +0.0034/-0.0082/+0.0091 | +0.0014 | -0.0133 | -0.0021 | 0.6125 / 0.4669 / 0.0031 | T T T T | no harm |
| nus | e059 | -0.0015/-0.0184/+0.0011 | -0.0063 | -0.0186 | +0.0010 | 0.6883 / 0.6075 / 0.0000 | T T T T | no harm |
| flickr | e059 | -0.0132/-0.0135/+0.0035 | -0.0077 | -0.0104 | +0.0010 | 0.7114 / 0.6988 / 0.0010 | T T T T | no harm |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e059 | base_H | 0.9811 | 0.9649 | -0.0162/-0.0167/-0.0156 | -0.0162 |
| coco | e059 | dup | 0.5331 | 0.5464 | +0.0079/+0.0200/+0.0121 | +0.0133 |
| coco | e059 | val codon_joint | 0.3167 | 0.0727 | -0.2643/-0.2482/-0.2196 | -0.2440 |
| coco | e059 | train entropy | 0.4847 | NA | NA/NA/NA | NA |
| coco | e059 | train quant | 0.0224 | 0.0520 | +0.0328/+0.0294/+0.0265 | +0.0296 |
| coco | e059 | EMA eff. codewords | 53.1086 | 53.7661 | +0.5850/+0.3402/+1.0473 | +0.6575 |
| coco | e059 | EMA worst max ratio | 6.8181 | 5.7625 | -0.0605/-0.9344/-2.1718 | -1.0556 |
| nus | e059 | base_H | 0.9854 | 0.9785 | -0.0056/-0.0021/-0.0131 | -0.0069 |
| nus | e059 | dup | 0.3925 | 0.4111 | +0.0188/+0.0054/+0.0314 | +0.0186 |
| nus | e059 | val codon_joint | 0.2010 | 0.0411 | -0.1530/-0.1619/-0.1650 | -0.1599 |
| nus | e059 | train entropy | 0.6232 | NA | NA/NA/NA | NA |
| nus | e059 | train quant | 0.0395 | 0.0676 | +0.0252/+0.0294/+0.0296 | +0.0281 |
| nus | e059 | EMA eff. codewords | 55.3012 | 53.3470 | -2.2827/-1.7140/-1.8658 | -1.9542 |
| nus | e059 | EMA worst max ratio | 4.5250 | 5.8667 | +0.2673/+1.1782/+2.5795 | +1.3416 |
| flickr | e059 | base_H | 0.9706 | 0.9518 | -0.0324/-0.0122/-0.0116 | -0.0187 |
| flickr | e059 | dup | 0.3012 | 0.3116 | +0.0093/+0.0089/+0.0131 | +0.0104 |
| flickr | e059 | val codon_joint | 0.4486 | 0.0639 | -0.3701/-0.3684/-0.4155 | -0.3847 |
| flickr | e059 | train entropy | 0.4200 | NA | NA/NA/NA | NA |
| flickr | e059 | train quant | 0.0198 | 0.0581 | +0.0377/+0.0372/+0.0400 | +0.0383 |
| flickr | e059 | EMA eff. codewords | 55.4684 | 54.1032 | -0.6871/-1.5828/-1.8256 | -1.3652 |
| flickr | e059 | EMA worst max ratio | 4.1348 | 4.7515 | +0.4005/+0.9828/+0.4670 | +0.6167 |

