# Addendum GATE G1 — linear probes of axis words from deployed pre-quantisation slot tokens (v6 base, held-out, seed means)

OWN = the axis's slot token; OTHERS = the other local tokens + global; CONTEXT = all five; CODEWORD = the slot's quantised token. AP = per-image AP over the
decoder's train-selected vocabulary (queries with >= 1 positive); ridge (alpha 10) fitted on opt_train rows only. Descriptive, no test.

## coco

| axis | OWN | OTHERS | CONTEXT | CODEWORD | CONTEXT − max(OWN, OTHERS) | OWN − CODEWORD |
|---|---|---|---|---|---|---|
| primary_object | 0.669 | 0.659 | 0.664 | 0.577 | -0.005 | +0.093 |
| other_object | 0.760 | 0.760 | 0.762 | 0.668 | +0.002 | +0.093 |
| action | 0.666 | 0.671 | 0.677 | 0.593 | +0.005 | +0.074 |
| scene_type | 0.745 | 0.724 | 0.732 | 0.613 | -0.013 | +0.132 |

## nus

| axis | OWN | OTHERS | CONTEXT | CODEWORD | CONTEXT − max(OWN, OTHERS) | OWN − CODEWORD |
|---|---|---|---|---|---|---|
| primary_object | 0.649 | 0.675 | 0.676 | 0.450 | +0.000 | +0.198 |
| condition | 0.830 | 0.826 | 0.833 | 0.757 | +0.003 | +0.073 |
| action | 0.730 | 0.746 | 0.737 | 0.650 | -0.009 | +0.080 |
| scene_type | 0.671 | 0.651 | 0.657 | 0.553 | -0.014 | +0.119 |

## flickr25k

| axis | OWN | OTHERS | CONTEXT | CODEWORD | CONTEXT − max(OWN, OTHERS) | OWN − CODEWORD |
|---|---|---|---|---|---|---|
| primary_object | 0.554 | 0.557 | 0.550 | 0.422 | -0.007 | +0.132 |
| condition | 0.788 | 0.759 | 0.762 | 0.704 | -0.026 | +0.084 |
| action | 0.606 | 0.618 | 0.608 | 0.545 | -0.010 | +0.061 |
| scene_type | 0.686 | 0.651 | 0.660 | 0.559 | -0.026 | +0.128 |

Pre-registered reading: action-axis context gain >= .02 on 0 of 3 datasets -> do NOT pursue the context reader this week
