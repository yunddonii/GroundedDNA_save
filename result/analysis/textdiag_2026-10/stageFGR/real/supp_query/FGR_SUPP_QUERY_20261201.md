# FGR supplemental: query-confirmed subset (secondary reading; the primary set is all frozen conditions)

Query judgement = the same blind model judge (Qwen2.5-VL-7B), not human truth. OA confirms that an actor of the category doing the
verb exists; it does not test patient / theme, instance identity or relation roles.

| type | conditions | query yes | query no | query unknown |
|---|---|---|---|---|
| OA | 150 | 130 | 20 | 0 |
| OS | 100 | 91 | 9 | 0 |

## OA

| model | primary set: n / lower | query-confirmed: n / lower |
|---|---|---|
| CURRENT_s42 | 150 / 0.522 | 130 / 0.567 |
| CURRENT_s43 | 150 / 0.503 | 130 / 0.553 |
| CURRENT_s44 | 150 / 0.489 | 130 / 0.537 |
| OFF_s42 | 150 / 0.466 | 130 / 0.502 |
| OFF_s43 | 150 / 0.441 | 130 / 0.486 |
| OFF_s44 | 150 / 0.429 | 130 / 0.475 |
| CPD_s42 | 150 / 0.507 | 130 / 0.552 |
| bihalf_s42_gf | 150 / 0.424 | 130 / 0.468 |
| cibhash_s42_gf | 150 / 0.501 | 130 / 0.547 |
| cimon_s42_gf | 150 / 0.411 | 130 / 0.454 |
| crovca_s42_gf | 150 / 0.488 | 130 / 0.531 |
| greedyhash_s42_gf | 150 / 0.335 | 130 / 0.368 |
| hhch_s42_gf | 150 / 0.158 | 130 / 0.176 |
| mls3rduh_s42_gf | 150 / 0.378 | 130 / 0.410 |
| oh_s42_gf | 150 / 0.452 | 130 / 0.497 |
| sdc_paper_s42_gf | 150 / 0.525 | 130 / 0.579 |

| pair (same seed) | primary: lower diff [95 %] | query-confirmed: lower diff [95 %] |
|---|---|---|
| CURRENT_s42 - OFF_s42 | +0.056 [+0.011, +0.103] (n 150) | +0.065 [+0.022, +0.114] (n 130) |
| CURRENT_s43 - OFF_s43 | +0.062 [+0.024, +0.103] (n 150) | +0.067 [+0.025, +0.114] (n 130) |
| CURRENT_s44 - OFF_s44 | +0.060 [+0.017, +0.106] (n 150) | +0.062 [+0.011, +0.110] (n 130) |

## OS

| model | primary set: n / lower | query-confirmed: n / lower |
|---|---|---|
| CURRENT_s42 | 100 / 0.545 | 91 / 0.579 |
| CURRENT_s43 | 100 / 0.544 | 91 / 0.584 |
| CURRENT_s44 | 100 / 0.544 | 91 / 0.581 |
| OFF_s42 | 100 / 0.484 | 91 / 0.515 |
| OFF_s43 | 100 / 0.474 | 91 / 0.511 |
| OFF_s44 | 100 / 0.423 | 91 / 0.459 |
| CPD_s42 | 100 / 0.556 | 91 / 0.597 |
| bihalf_s42_gf | 100 / 0.374 | 91 / 0.398 |
| cibhash_s42_gf | 100 / 0.515 | 91 / 0.538 |
| cimon_s42_gf | 100 / 0.371 | 91 / 0.397 |
| crovca_s42_gf | 100 / 0.544 | 91 / 0.568 |
| greedyhash_s42_gf | 100 / 0.256 | 91 / 0.271 |
| hhch_s42_gf | 100 / 0.130 | 91 / 0.140 |
| mls3rduh_s42_gf | 100 / 0.298 | 91 / 0.321 |
| oh_s42_gf | 100 / 0.493 | 91 / 0.521 |
| sdc_paper_s42_gf | 100 / 0.572 | 91 / 0.605 |

| pair (same seed) | primary: lower diff [95 %] | query-confirmed: lower diff [95 %] |
|---|---|---|
| CURRENT_s42 - OFF_s42 | +0.061 [+0.006, +0.118] (n 100) | +0.064 [+0.005, +0.123] (n 91) |
| CURRENT_s43 - OFF_s43 | +0.070 [+0.020, +0.120] (n 100) | +0.073 [+0.014, +0.126] (n 91) |
| CURRENT_s44 - OFF_s44 | +0.121 [+0.065, +0.180] (n 100) | +0.122 [+0.063, +0.182] (n 91) |

## all

| model | primary set: n / lower | query-confirmed: n / lower |
|---|---|---|
| CURRENT_s42 | 250 / 0.531 | 221 / 0.572 |
| CURRENT_s43 | 250 / 0.520 | 221 / 0.566 |
| CURRENT_s44 | 250 / 0.511 | 221 / 0.555 |
| OFF_s42 | 250 / 0.473 | 221 / 0.507 |
| OFF_s43 | 250 / 0.454 | 221 / 0.496 |
| OFF_s44 | 250 / 0.426 | 221 / 0.469 |
| CPD_s42 | 250 / 0.527 | 221 / 0.570 |
| bihalf_s42_gf | 250 / 0.404 | 221 / 0.439 |
| cibhash_s42_gf | 250 / 0.507 | 221 / 0.543 |
| cimon_s42_gf | 250 / 0.395 | 221 / 0.430 |
| crovca_s42_gf | 250 / 0.510 | 221 / 0.546 |
| greedyhash_s42_gf | 250 / 0.304 | 221 / 0.329 |
| hhch_s42_gf | 250 / 0.147 | 221 / 0.161 |
| mls3rduh_s42_gf | 250 / 0.346 | 221 / 0.373 |
| oh_s42_gf | 250 / 0.468 | 221 / 0.507 |
| sdc_paper_s42_gf | 250 / 0.544 | 221 / 0.590 |

| pair (same seed) | primary: lower diff [95 %] | query-confirmed: lower diff [95 %] |
|---|---|---|
| CURRENT_s42 - OFF_s42 | +0.058 [+0.023, +0.095] (n 250) | +0.065 [+0.025, +0.101] (n 221) |
| CURRENT_s43 - OFF_s43 | +0.065 [+0.036, +0.096] (n 250) | +0.069 [+0.037, +0.104] (n 221) |
| CURRENT_s44 - OFF_s44 | +0.084 [+0.049, +0.120] (n 250) | +0.086 [+0.044, +0.126] (n 221) |

