# CJ table: BU0 + lambda_codon_joint +.01 (Delta = arm - BU0, paired by seed; validation split, trainer in-run eval + training-EMA usage; not a significance test)

## P: **harm on flickr**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | -0.0026/+0.0030/-0.0010 | -0.0002 | +0.0137 | +0.0010 | 0.6174 / 0.4624 / 0.0031 | T T T T | no harm |
| nus | e009 | -0.0078/+0.0148/-0.0229 | -0.0053 | +0.0040 | -0.0021 | 0.7001 / 0.5602 / 0.0052 | T T T T | no harm |
| flickr | e009 | -0.0104/-0.0102/-0.0102 | -0.0102 | +0.0243 | +0.0094 | 0.7471 / 0.5734 / 0.0375 | F F T T | harm |

Balance (Delta vs BU0; expected direction: val codon_joint down, EMA eff. codewords up, EMA worst max ratio down):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta | label | mean delta vs CUR-B |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | val codon_joint | 0.2925 | 0.2345 | -0.0739/-0.0592/-0.0408 | -0.0579 | toward even 3/3 | -0.0513 |
| coco | e044 | EMA eff. codewords | 53.4396 | 54.1182 | +0.8827/+1.7872/-0.6341 | +0.6786 | mixed 2/3 toward | +0.2938 |
| coco | e044 | EMA worst max ratio | 6.7095 | 6.0763 | -0.4060/-0.9389/-0.5550 | -0.6333 | toward even 3/3 | -0.0627 |
| nus | e009 | val codon_joint | 0.1216 | 0.1106 | -0.0038/-0.0098/-0.0192 | -0.0109 | toward even 3/3 | -0.0121 |
| nus | e009 | EMA eff. codewords | 58.7767 | 58.2335 | -0.8055/-0.4983/-0.3259 | -0.5432 | away 3/3 | -0.2684 |
| nus | e009 | EMA worst max ratio | 3.7640 | 4.1869 | +0.5346/+0.4718/+0.2624 | +0.4229 | away 3/3 | +0.6394 |
| flickr | e009 | val codon_joint | 0.2197 | 0.1617 | -0.0693/-0.0511/-0.0536 | -0.0580 | toward even 3/3 | -0.0648 |
| flickr | e009 | EMA eff. codewords | 58.8196 | 59.0590 | +0.0307/+0.2458/+0.4418 | +0.2394 | toward even 3/3 | +0.1017 |
| flickr | e009 | EMA worst max ratio | 3.0881 | 2.7665 | -0.5160/-0.5597/+0.1108 | -0.3216 | mixed 2/3 toward | -0.2252 |

Report-only mean deltas vs BU0: coco train codon_joint -0.0678, dup -0.0137, base_H +0.0000; nus train codon_joint -0.0135, dup -0.0040, base_H +0.0008; flickr train codon_joint -0.0610, dup -0.0243, base_H +0.0148
Context mean deltas vs CUR-B (BU-on): coco mAP@R -0.0076, unique +0.0087, dead +0.0031; nus mAP@R -0.0074, unique +0.0024, dead +0.0000; flickr mAP@R -0.0111, unique +0.0235, dead +0.0104

## L: **no harm on all three**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | BU0 mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | +0.0046/+0.0093/-0.0059 | +0.0027 | +0.0121 | +0.0000 | 0.6125 / 0.4669 / 0.0031 | T T T T | no harm |
| nus | e059 | +0.0081/-0.0027/-0.0035 | +0.0006 | +0.0122 | +0.0000 | 0.6883 / 0.6075 / 0.0000 | T T T T | no harm |
| flickr | e059 | -0.0060/+0.0024/-0.0168 | -0.0068 | +0.0203 | +0.0010 | 0.7114 / 0.6988 / 0.0010 | T T T T | no harm |

Balance (Delta vs BU0; expected direction: val codon_joint down, EMA eff. codewords up, EMA worst max ratio down):

| dataset | epoch | quantity | BU0 mean | arm mean | delta s42/43/44 | mean delta | label | mean delta vs CUR-B |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | val codon_joint | 0.3167 | 0.2454 | -0.0996/-0.0754/-0.0391 | -0.0714 | toward even 3/3 | -0.0661 |
| coco | e059 | EMA eff. codewords | 53.1086 | 53.9612 | -0.0349/+1.9124/+0.6804 | +0.8526 | mixed 2/3 toward | +0.2955 |
| coco | e059 | EMA worst max ratio | 6.8181 | 6.1633 | +2.7846/-2.6396/-2.1091 | -0.6547 | mixed 2/3 toward | +1.0671 |
| nus | e059 | val codon_joint | 0.2010 | 0.1678 | -0.0193/-0.0416/-0.0388 | -0.0332 | toward even 3/3 | -0.0269 |
| nus | e059 | EMA eff. codewords | 55.3012 | 55.2558 | -0.3773/+0.2644/-0.0231 | -0.0453 | mixed 1/3 toward | -0.6087 |
| nus | e059 | EMA worst max ratio | 4.5250 | 4.0328 | -2.0032/+0.0545/+0.4720 | -0.4922 | mixed 1/3 toward | -0.0766 |
| flickr | e059 | val codon_joint | 0.4486 | 0.3230 | -0.1044/-0.1108/-0.1616 | -0.1256 | toward even 3/3 | -0.1182 |
| flickr | e059 | EMA eff. codewords | 55.4684 | 55.3506 | -1.3917/+0.7117/+0.3266 | -0.1178 | mixed 2/3 toward | -0.4284 |
| flickr | e059 | EMA worst max ratio | 4.1348 | 4.5416 | +1.8323/-0.3169/-0.2948 | +0.4068 | mixed 2/3 toward | +0.8987 |

Report-only mean deltas vs BU0: coco train codon_joint -0.0807, dup -0.0121, base_H +0.0046; nus train codon_joint -0.0299, dup -0.0122, base_H -0.0052; flickr train codon_joint -0.1406, dup -0.0203, base_H +0.0098
Context mean deltas vs CUR-B (BU-on): coco mAP@R -0.0005, unique -0.0043, dead +0.0031; nus mAP@R -0.0004, unique +0.0089, dead +0.0000; flickr mAP@R -0.0110, unique +0.0159, dead -0.0010

