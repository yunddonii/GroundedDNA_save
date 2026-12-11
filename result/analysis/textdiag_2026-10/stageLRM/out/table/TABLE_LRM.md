# LRM table (Delta = arm - CUR-B, paired by seed; validation split, trainer in-run eval; not a significance test)

## BU0@P: **removal supported**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | CUR-B mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | -0.0260/+0.0031/+0.0007 | -0.0074 | -0.0051 | +0.0021 | 0.6248 / 0.4674 / 0.0010 | T T T T | no harm |
| nus | e009 | +0.0023/-0.0123/+0.0036 | -0.0021 | -0.0016 | +0.0021 | 0.7022 / 0.5618 / 0.0031 | T T T T | no harm |
| flickr | e009 | -0.0103/+0.0015/+0.0063 | -0.0008 | -0.0008 | +0.0010 | 0.7479 / 0.5742 / 0.0365 | T T T T | no harm |

Report-only mean deltas: coco dup +0.0051, cb_unique -0.0000, base_H +0.0008; nus dup +0.0016, cb_unique +0.0000, base_H -0.0009; flickr dup +0.0008, cb_unique +0.0001, base_H -0.0060

## QU0@P: **not supported**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | CUR-B mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e044 | -0.0171/+0.0001/-0.0050 | -0.0073 | +0.0098 | -0.0010 | 0.6248 / 0.4674 / 0.0010 | T T T T | no harm |
| nus | e009 | -0.0051/-0.0100/-0.0095 | -0.0082 | +0.0025 | +0.0000 | 0.7022 / 0.5618 / 0.0031 | F F T T | harm |
| flickr | e009 | -0.0094/-0.0163/-0.0123 | -0.0127 | +0.0178 | -0.0042 | 0.7479 / 0.5742 / 0.0365 | F F T T | harm |

Report-only mean deltas: coco dup -0.0098, cb_unique +0.0000, base_H +0.0044; nus dup -0.0025, cb_unique -0.0000, base_H -0.0011; flickr dup -0.0178, cb_unique +0.0004, base_H +0.0074

## BU0@L: **removal supported**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | CUR-B mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | -0.0255/+0.0015/+0.0143 | -0.0032 | -0.0164 | +0.0031 | 0.6157 / 0.4834 / 0.0000 | T T T T | no harm |
| nus | e059 | -0.0059/+0.0053/-0.0024 | -0.0010 | -0.0033 | +0.0000 | 0.6894 / 0.6108 / 0.0000 | T T T T | no harm |
| flickr | e059 | +0.0054/-0.0060/-0.0119 | -0.0042 | -0.0044 | -0.0021 | 0.7155 / 0.7033 / 0.0031 | T T T T | no harm |

Report-only mean deltas: coco dup +0.0164, cb_unique +0.0001, base_H +0.0032; nus dup +0.0033, cb_unique -0.0001, base_H -0.0012; flickr dup +0.0044, cb_unique -0.0001, base_H -0.0024

## QU0@L: **not supported**

| dataset | epoch | dmAP@R s42/43/44 | mean dmAP | mean dunique | mean ddead | CUR-B mAP / unique / dead (mean) | D1 D2 D3 D4 | status |
|---|---|---|---|---|---|---|---|---|
| coco | e059 | -0.0124/+0.0144/-0.0030 | -0.0003 | -0.0086 | +0.0021 | 0.6157 / 0.4834 / 0.0000 | T T T T | no harm |
| nus | e059 | -0.0057/-0.0018/-0.0181 | -0.0085 | +0.0099 | +0.0000 | 0.6894 / 0.6108 / 0.0000 | F F T T | harm |
| flickr | e059 | -0.0023/-0.0106/-0.0185 | -0.0105 | +0.0044 | -0.0010 | 0.7155 / 0.7033 / 0.0031 | F F T T | harm |

Report-only mean deltas: coco dup +0.0086, cb_unique +0.0000, base_H +0.0082; nus dup -0.0099, cb_unique -0.0002, base_H -0.0032; flickr dup -0.0044, cb_unique -0.0001, base_H +0.0008

