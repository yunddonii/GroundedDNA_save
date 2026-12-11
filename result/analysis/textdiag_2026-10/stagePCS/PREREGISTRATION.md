# PCS: PCM1 with two fixed multipliers — written before any PCS run (2026-11-05 17:30 KST)

Basis: decision_pcm_completed_scale_followup_20261105.txt. Selection-informed: chosen after seeing the original PCM failures. The multipliers come only from recorded first-batch training gradients, not from validation. A result does not prove that scale caused the original failures. Our application hypothesis, not a reproduction of PCME++.

**Change.** Original PCM1, seed 42, COCO T10W15 N44, NUS N9, Flickr N9, with only two constants: local = global / 5 + sum_m[gamma_local BCE_local_m + VIB_local_m] / 5; text-DNA = mean_m[gamma_text BCE_text_m + VIB_text_m]. gamma_path = 1 / original PCM1 first-batch gradient ratio.

| dataset | R_local | R_text | gamma_local | gamma_text |
|---|---|---|---|---|
| COCO | 5.53743839263916 | 3.308793783187866 | 0.18058891658808993 | 0.30222493921532556 |
| NUS | 7.157240867614746 | 4.06370735168457 | 0.1397186455642179 | 0.24608071237842946 |
| Flickr | 6.973828315734863 | 4.611257076263428 | 0.1433932633161798 | 0.2168606051368351 |

Unchanged: lambdas, global term, text-code KL, VIB coefficient and reduction, head initialization and optimizer, input (clean, aug1), two EMA writes, relation masks, a and b rules, all other losses, horizon, seeds, BIOG. No dynamic reweighting. PCM0 is not rerun, so this says nothing about uncertainty at the new scale.

**Order and budget (one pass, no repeat, no rescue).** Preflight (pins, no earlier status or run dir, monitor alive, 3 idle GPUs, /home >= 4,120 MiB, /data >= 5,000 MiB, start no later than 2026-11-06 12:30 KST) → one two-epoch Flickr smoke under `smoke_probe.py` → 3 cells → 12 scorers (decoder at hash 0, 3 decoder calls) → summary. CURRENT and original PCM1 outputs reused. Run dirs on /data/yschoi/gdna_fixedh_route/pcs. Monitor: own alert 1,800 / pause 2,000 MiB; /home pause 4,100; at 3 h it pauses only this pilot and reports.

**Smoke gate.** Existing path, args, finite, compact, input, forward count, RNG and EMA counter checks; first-batch fingerprints equal the original PCM1 smoke's; first-batch old gradient equals the original's; new / old within .95-1.05 on both paths (an implementation check of the multiplication, not a performance gate). On failure: report the discrepancy; do not adjust coefficients or repeat.

**Screen and advance (unchanged).** Final BIOG vs CURRENT seed 42: mAP >= -.008, U/N >= -.05, S4 >= 0, own and near rel >= -5 % each axis, codon AP at hash 0 >= -.005 each axis, validity 1.0, length 15. Advance also needs U/N >= +.010 and pair down. Reported separately: scaled vs CURRENT and scaled vs original PCM1, every axis, total pair and conditional no-label collisions (never mixed), U/N and pair at tuple, RAW and BIOG. Incomplete inputs are INCOMPLETE, not FAIL.

**Reading.** One seed is a screen, not adoption. A miss rejects neither hypothesis nor other relation designs. No automatic seed, combination, mapping change or grid. Official test, refit and APPROVAL_FILE stay closed.
