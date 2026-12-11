# QR table: BU0QU0 = BU0 with --lambda_quant 0.0 (Delta = arm - BU0, paired by seed; validation split, trainer in-run eval + training-EMA usage; not a significance test)

## P: **harm on nus**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | +0.0240/-0.0043/-0.0039 | +0.0053 | +0.0054 | +0.0000 | 0.6174 / 0.4624 / 0.0031 | T T T T | no harm |
| nus | e009 | -0.0130/-0.0038/-0.0174 | -0.0114 | +0.0019 | +0.0010 | 0.7001 / 0.5602 / 0.0052 | F F T T | harm |
| flickr | e009 | -0.0074/-0.0189/+0.0091 | -0.0057 | +0.0163 | -0.0063 | 0.7471 / 0.5734 / 0.0375 | T T T T | no harm |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e044 | base_H | 0.9795 | 0.9780 | +0.0059/+0.0023/-0.0127 | -0.0015 |
| coco | e044 | dup | 0.5376 | 0.5323 | -0.0099/+0.0006/-0.0068 | -0.0054 |
| coco | e044 | val codon_joint | 0.2925 | 0.2640 | -0.0346/-0.0364/-0.0144 | -0.0285 |
| coco | e044 | train entropy | 0.5151 | 0.5533 | +0.0659/+0.0581/-0.0095 | +0.0382 |
| coco | e044 | train quant | 0.0255 | NA | NA/NA/NA | NA |
| coco | e044 | EMA eff. codewords | 53.4396 | 53.0464 | +1.0139/-0.0485/-2.1452 | -0.3933 |
| coco | e044 | EMA worst max ratio | 6.7095 | 6.6063 | +0.5379/-2.3080/+1.4604 | -0.1032 |
| nus | e009 | base_H | 0.9856 | 0.9820 | +0.0008/-0.0079/-0.0036 | -0.0036 |
| nus | e009 | dup | 0.4398 | 0.4378 | -0.0172/+0.0207/-0.0093 | -0.0019 |
| nus | e009 | val codon_joint | 0.1216 | 0.1110 | -0.0079/-0.0141/-0.0098 | -0.0106 |
| nus | e009 | train entropy | 0.8473 | 0.8717 | +0.0053/+0.0358/+0.0322 | +0.0244 |
| nus | e009 | train quant | 0.0612 | NA | NA/NA/NA | NA |
| nus | e009 | EMA eff. codewords | 58.7767 | 58.4090 | -0.4946/-0.3250/-0.2835 | -0.3677 |
| nus | e009 | EMA worst max ratio | 3.7640 | 3.0827 | -1.2417/-0.3819/-0.4204 | -0.6813 |
| flickr | e009 | base_H | 0.9634 | 0.9730 | +0.0209/+0.0071/+0.0008 | +0.0096 |
| flickr | e009 | dup | 0.4266 | 0.4103 | +0.0007/-0.0202/-0.0293 | -0.0163 |
| flickr | e009 | val codon_joint | 0.2197 | 0.1932 | -0.0354/-0.0165/-0.0274 | -0.0265 |
| flickr | e009 | train entropy | 0.7936 | 0.8242 | +0.0332/+0.0174/+0.0414 | +0.0306 |
| flickr | e009 | train quant | 0.0574 | NA | NA/NA/NA | NA |
| flickr | e009 | EMA eff. codewords | 58.8196 | 58.6966 | +0.2701/-0.1034/-0.5356 | -0.1230 |
| flickr | e009 | EMA worst max ratio | 3.0881 | 2.8020 | -0.1268/-0.0546/-0.6769 | -0.2861 |

## L: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | +0.0212/+0.0067/-0.0019 | +0.0087 | +0.0072 | -0.0010 | 0.6125 / 0.4669 / 0.0031 | T T T T | no harm |
| nus | e059 | +0.0020/-0.0108/-0.0052 | -0.0047 | +0.0098 | +0.0000 | 0.6883 / 0.6075 / 0.0000 | T T T T | no harm |
| flickr | e059 | -0.0004/-0.0082/+0.0177 | +0.0030 | +0.0065 | +0.0010 | 0.7114 / 0.6988 / 0.0010 | T T T T | no harm |

Report only (no expected direction):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta |
|---|---|---|---|---|---|---|
| coco | e059 | base_H | 0.9811 | 0.9819 | +0.0051/+0.0011/-0.0039 | +0.0008 |
| coco | e059 | dup | 0.5331 | 0.5259 | -0.0120/-0.0092/-0.0004 | -0.0072 |
| coco | e059 | val codon_joint | 0.3167 | 0.2850 | -0.0475/-0.0389/-0.0087 | -0.0317 |
| coco | e059 | train entropy | 0.4847 | 0.5161 | +0.0670/+0.0358/-0.0086 | +0.0314 |
| coco | e059 | train quant | 0.0224 | NA | NA/NA/NA | NA |
| coco | e059 | EMA eff. codewords | 53.1086 | 53.0999 | +0.0720/+0.6084/-0.7063 | -0.0087 |
| coco | e059 | EMA worst max ratio | 6.8181 | 6.1593 | +2.2952/-3.1957/-1.0756 | -0.6587 |
| nus | e059 | base_H | 0.9854 | 0.9884 | +0.0017/+0.0037/+0.0037 | +0.0030 |
| nus | e059 | dup | 0.3925 | 0.3828 | -0.0012/-0.0198/-0.0084 | -0.0098 |
| nus | e059 | val codon_joint | 0.2010 | 0.1755 | -0.0237/-0.0127/-0.0402 | -0.0255 |
| nus | e059 | train entropy | 0.6232 | 0.6508 | +0.0159/+0.0141/+0.0526 | +0.0275 |
| nus | e059 | train quant | 0.0395 | NA | NA/NA/NA | NA |
| nus | e059 | EMA eff. codewords | 55.3012 | 55.2156 | -0.2022/-0.5277/+0.4733 | -0.0855 |
| nus | e059 | EMA worst max ratio | 4.5250 | 4.0097 | -1.5988/+0.6454/-0.5925 | -0.5153 |
| flickr | e059 | base_H | 0.9706 | 0.9772 | +0.0039/+0.0012/+0.0147 | +0.0066 |
| flickr | e059 | dup | 0.3012 | 0.2947 | +0.0009/-0.0007/-0.0198 | -0.0065 |
| flickr | e059 | val codon_joint | 0.4486 | 0.3991 | -0.0210/-0.0312/-0.0962 | -0.0495 |
| flickr | e059 | train entropy | 0.4200 | 0.4449 | +0.0034/+0.0040/+0.0671 | +0.0248 |
| flickr | e059 | train quant | 0.0198 | NA | NA/NA/NA | NA |
| flickr | e059 | EMA eff. codewords | 55.4684 | 54.8625 | -1.1545/-0.7419/+0.0788 | -0.6059 |
| flickr | e059 | EMA worst max ratio | 4.1348 | 4.1945 | +0.7975/+0.2193/-0.8374 | +0.0598 |

