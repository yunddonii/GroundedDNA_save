# Stage V8 round 3 — CIR against RLA (PREREGISTRATION_R3_COMBO.md 3.5; reported, not a verdict)

One seed per combination (42). The verdict is the compare_step.py screen against CURRENT. 'inside the RLA range' uses RLA seeds 42-44; a value outside it is a description, not statistical significance. CIR - RLA = moving the same relation term from the pre-VQ tokens (cosine) to the local codon probabilities (expected Hamming): position AND similarity change together; CIR is not RLA plus a term (PREREGISTRATION_R4_CIR.md).


## coco_T10W15

| reading | CURRENT s42 | RLA s42 [42-44 range] | CIR s42 | CIR - RLA s42 | inside the RLA range |
|---|---|---|---|---|---|
| mAP@R | 0.6260 | 0.5981 [0.5797-0.6001] | 0.6104 | +0.0123 | no |
| U/N final DNA | 0.4637 | 0.5314 [0.5314-0.5576] | 0.4404 | -0.0910 | no |
| pair collision | 0.0015 | 0.0014 [0.0008-0.0014] | 0.0023 | +0.0009 | no |
| P(collision | no shared label) | 0.0001 | 0.0001 [0.0001-0.0001] | 0.0003 | +0.0002 | no |
| E1 primary | 0.2036 | 0.2370 [0.2257-0.2547] | 0.4023 | +0.1653 | no |
| N1 primary | 0.4846 | 0.5248 [0.5203-0.5581] | 0.7284 | +0.2036 | no |
| U1 primary | 0.0259 | 0.0260 [0.0260-0.0309] | 0.0470 | +0.0210 | no |
| decoding AP primary | 0.5558 | 0.5478 [0.5462-0.5533] | 0.4986 | -0.0492 | no |
| decoding coverage primary | 1.0000 | 1.0000 [1.0000-1.0000] | 1.0000 | +0.0000 | yes |
| E1 slot 2 | 0.2146 | 0.1675 [0.1603-0.1905] | 0.1921 | +0.0246 | no |
| N1 slot 2 | 0.4193 | 0.3403 [0.3040-0.3403] | 0.4112 | +0.0709 | no |
| U1 slot 2 | 0.0385 | 0.0418 [0.0348-0.0418] | 0.0453 | +0.0035 | no |
| decoding AP slot 2 | 0.6580 | 0.6246 [0.6082-0.6328] | 0.6153 | -0.0093 | yes |
| decoding coverage slot 2 | 0.9990 | 0.9990 [0.9950-0.9990] | 0.9960 | -0.0030 | yes |
| E1 action | 0.2666 | 0.3010 [0.2495-0.3010] | 0.3052 | +0.0042 | no |
| N1 action | 0.5311 | 0.4573 [0.3945-0.4767] | 0.4554 | -0.0019 | yes |
| U1 action | 0.0687 | 0.0710 [0.0699-0.0762] | 0.0638 | -0.0072 | no |
| decoding AP action | 0.5797 | 0.5140 [0.4940-0.5294] | 0.5090 | -0.0050 | yes |
| decoding coverage action | 1.0000 | 0.9980 [0.9950-0.9980] | 0.9980 | +0.0000 | yes |
| E1 scene | 0.1873 | 0.2910 [0.1903-0.2910] | 0.4171 | +0.1262 | no |
| N1 scene | 0.4140 | 0.5543 [0.5155-0.5626] | 0.7097 | +0.1555 | no |
| U1 scene | 0.0240 | 0.0256 [0.0213-0.0256] | 0.0457 | +0.0201 | no |
| decoding AP scene | 0.5839 | 0.5902 [0.5818-0.6103] | 0.5742 | -0.0160 | no |
| decoding coverage scene | 0.9990 | 1.0000 [0.9960-1.0000] | 0.9970 | -0.0030 | yes |
| codon-stage share of lost unique codes | 0.0748 | 0.2194 [0.1914-0.2493] | 0.2002 | -0.0192 | yes |
| distinct RAW codons per slot 0-4 | 58 / 52 / 48 / 39 / 51 | 58 / 48 / 45 / 42 / 43 | 58 / 31 / 33 / 24 / 30 | | |

## nus_base

| reading | CURRENT s42 | RLA s42 [42-44 range] | CIR s42 | CIR - RLA s42 | inside the RLA range |
|---|---|---|---|---|---|
| mAP@R | 0.6929 | 0.7027 [0.6894-0.7027] | 0.7129 | +0.0102 | no |
| U/N final DNA | 0.5484 | 0.7462 [0.7462-0.7534] | 0.5206 | -0.2256 | no |
| pair collision | 0.0013 | 0.0003 [0.0003-0.0005] | 0.0009 | +0.0006 | no |
| P(collision | no shared label) | 0.0002 | 0.0000 [0.0000-0.0000] | 0.0001 | +0.0001 | no |
| E1 primary | 0.2006 | 0.4021 [0.3269-0.4021] | 0.5627 | +0.1606 | no |
| N1 primary | 0.4632 | 0.6325 [0.5084-0.6325] | 0.6947 | +0.0622 | no |
| U1 primary | 0.0267 | 0.0253 [0.0253-0.0291] | 0.0673 | +0.0420 | no |
| decoding AP primary | 0.4251 | 0.4512 [0.4501-0.4625] | 0.4102 | -0.0411 | no |
| decoding coverage primary | 1.0000 | 1.0000 [0.9990-1.0000] | 0.9971 | -0.0029 | no |
| E1 slot 2 | 0.1699 | 0.2810 [0.2094-0.2810] | 0.4218 | +0.1408 | no |
| N1 slot 2 | 0.3733 | 0.4730 [0.4623-0.4899] | 0.5699 | +0.0969 | no |
| U1 slot 2 | 0.0316 | 0.0412 [0.0332-0.0473] | 0.0936 | +0.0524 | no |
| decoding AP slot 2 | 0.7475 | 0.7835 [0.7603-0.7835] | 0.7556 | -0.0279 | no |
| decoding coverage slot 2 | 1.0000 | 0.9971 [0.9971-1.0000] | 0.9990 | +0.0019 | yes |
| E1 action | 0.3869 | 0.3861 [0.2345-0.3861] | 0.5043 | +0.1182 | no |
| N1 action | 0.5108 | 0.5130 [0.4659-0.5789] | 0.5400 | +0.0270 | yes |
| U1 action | 0.0400 | 0.0414 [0.0402-0.0427] | 0.0777 | +0.0363 | no |
| decoding AP action | 0.6428 | 0.5916 [0.5916-0.6238] | 0.5859 | -0.0057 | no |
| decoding coverage action | 0.9962 | 0.9971 [0.9971-1.0000] | 0.9981 | +0.0010 | yes |
| E1 scene | 0.1971 | 0.2760 [0.1731-0.2760] | 0.3872 | +0.1113 | no |
| N1 scene | 0.5258 | 0.5519 [0.4557-0.5519] | 0.6948 | +0.1429 | no |
| U1 scene | 0.0283 | 0.0300 [0.0181-0.0300] | 0.0467 | +0.0167 | no |
| decoding AP scene | 0.5134 | 0.5450 [0.5334-0.5450] | 0.5352 | -0.0098 | yes |
| decoding coverage scene | 0.9990 | 0.9952 [0.9952-1.0000] | 0.9971 | +0.0019 | yes |
| codon-stage share of lost unique codes | 0.1228 | 0.4433 [0.3906-0.4733] | 0.4656 | +0.0223 | yes |
| distinct RAW codons per slot 0-4 | 55 / 45 / 36 / 37 / 41 | 54 / 41 / 37 / 38 / 39 | 54 / 24 / 8 / 21 / 23 | | |

## flickr25k_base

| reading | CURRENT s42 | RLA s42 [42-44 range] | CIR s42 | CIR - RLA s42 | inside the RLA range |
|---|---|---|---|---|---|
| mAP@R | 0.7425 | 0.7895 [0.7383-0.7895] | 0.7872 | -0.0023 | yes |
| U/N final DNA | 0.5364 | 0.6302 [0.6242-0.6964] | 0.4660 | -0.1642 | no |
| pair collision | 0.0020 | 0.0008 [0.0007-0.0009] | 0.0016 | +0.0008 | no |
| P(collision | no shared label) | 0.0002 | 0.0000 [0.0000-0.0001] | 0.0001 | +0.0001 | no |
| E1 primary | 0.1833 | 0.3635 [0.2795-0.3635] | 0.6852 | +0.3217 | no |
| N1 primary | 0.4308 | 0.7184 [0.5744-0.7184] | 0.7679 | +0.0495 | no |
| U1 primary | 0.0263 | 0.0509 [0.0326-0.0509] | 0.1001 | +0.0492 | no |
| decoding AP primary | 0.4085 | 0.4118 [0.3906-0.4118] | 0.3517 | -0.0601 | no |
| decoding coverage primary | 1.0000 | 0.9980 [0.9920-1.0000] | 0.9920 | -0.0060 | yes |
| E1 slot 2 | 0.1577 | 0.3677 [0.1959-0.3677] | 0.4797 | +0.1121 | no |
| N1 slot 2 | 0.3883 | 0.5436 [0.3972-0.5436] | 0.6198 | +0.0762 | no |
| U1 slot 2 | 0.0613 | 0.1141 [0.0668-0.1376] | 0.1989 | +0.0848 | no |
| decoding AP slot 2 | 0.6801 | 0.6887 [0.6796-0.7113] | 0.6607 | -0.0280 | no |
| decoding coverage slot 2 | 1.0000 | 0.9920 [0.9860-1.0000] | 0.9940 | +0.0020 | yes |
| E1 action | 0.1982 | 0.2106 [0.1939-0.2246] | 0.2303 | +0.0196 | no |
| N1 action | 0.4622 | 0.4373 [0.4185-0.4373] | 0.4396 | +0.0023 | no |
| U1 action | 0.0411 | 0.0420 [0.0420-0.0450] | 0.0855 | +0.0435 | no |
| decoding AP action | 0.5346 | 0.5262 [0.5262-0.5584] | 0.5042 | -0.0219 | no |
| decoding coverage action | 0.9980 | 0.9980 [0.9960-1.0000] | 0.9920 | -0.0060 | no |
| E1 scene | 0.0996 | 0.1985 [0.1824-0.2408] | 0.3581 | +0.1595 | no |
| N1 scene | 0.2960 | 0.4245 [0.4245-0.5112] | 0.6647 | +0.2403 | no |
| U1 scene | 0.0252 | 0.0379 [0.0379-0.0511] | 0.1002 | +0.0623 | no |
| decoding AP scene | 0.5428 | 0.5058 [0.5058-0.5305] | 0.4924 | -0.0134 | no |
| decoding coverage scene | 0.9940 | 0.9860 [0.9860-0.9960] | 0.9980 | +0.0120 | no |
| codon-stage share of lost unique codes | 0.1635 | 0.4171 [0.3543-0.4358] | 0.4732 | +0.0561 | no |
| distinct RAW codons per slot 0-4 | 45 / 44 / 31 / 36 / 41 | 47 / 33 / 25 / 34 / 33 | 48 / 24 / 14 / 17 / 16 | | |
