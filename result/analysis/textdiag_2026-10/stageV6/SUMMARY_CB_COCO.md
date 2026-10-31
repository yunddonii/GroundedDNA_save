# Addendum CB — cause separation (MS-COCO N44, seed-paired vs the v6 base finals; deployed codes, codon level)

Primary: own lift per axis, mean relative change (kept ≥ −.05). n = 3, descriptive, no test.

| arm | own Δ% primary / other / action / scene (all pairs) | own Δ% (axis-exclusive pairs) | ΔS4 pre / BIO / BIOG | Δ val mAP@R | Δ unique | Δ slot cos / Δ slots per patch | Δ Code-to-Word AP | Δ Agreement | Δ top-1 D / entry p / entry o | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| S  (patch marginal relaxed) | -1.8 / +18.4 / +8.6 / -4.3 | -5.4 / +13.7 / +11.2 / -6.9 | -0.073 / +0.014 / -0.075 | -0.0057 | -0.021 | +0.030 / +0.00 | -0.003 | -0.006 | -0.022 / -0.009 / -0.024 | not promising |
| SN (S + no top-p mask) | -6.6 / -11.0 / -17.0 / -18.6 | -10.9 / -12.4 / -19.8 / -19.1 | -0.131 / -0.079 / -0.140 | -0.0171 | -0.071 | +0.144 / +0.80 | -0.010 | -0.024 | -0.013 / -0.083 / -0.031 | not promising |
| G  (AA2 grounded keys, existing) | +8.2 / +9.9 / +11.1 / -2.5 | +8.2 / +10.9 / -8.0 / +1.7 | -0.001 / +0.059 / -0.008 | +0.0237 | -0.050 | +0.017 / -0.61 | -0.004 | +0.224 | +0.190 / +0.183 / +0.153 | not promising |
| SG (AA2 + relaxed marginal) | +21.1 / +8.0 / +26.9 / -4.6 | +21.4 / +9.9 / +1.8 / -0.6 | +0.033 / +0.082 / +0.024 | +0.0262 | -0.007 | -0.030 / -0.76 | +0.016 | +0.223 | +0.129 / +0.081 / +0.150 | PROMISING |
| P  (text_code_kl on the deployed path) | +21.7 / +49.9 / +19.7 / +0.3 | +16.9 / +45.7 / +11.8 / +4.4 | +0.032 / +0.065 / +0.019 | +0.0173 | -0.030 | +0.046 / +0.06 | +0.001 | +0.008 | +0.009 / -0.007 / -0.007 | PROMISING |

Base per-seed reference: s42 mAP 0.6029 S4 0.512; s43 mAP 0.6039 S4 0.593; s44 mAP 0.6141 S4 0.555

