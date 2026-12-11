# CJ Addendum 1: supervision 87 running review (2026-12-05 17:2x KST; written while the 9 cells run, before any CJ cell result)

This addendum adds reporting conditions and one after-launch supplement. Nothing pinned or running changes:
- `PREREGISTRATION_CJ.md` (65293b03), `PINS_CJ.txt` (65966e25), the runner, the checker, `table_cj.py` and the D1–D4 rule are unchanged.
- The table that `table_cj.py` writes is read with the conditions below. It is not regenerated.
- Supervision 87's review is an after-launch review. It is not recorded as prelaunch clearance.

## 1. Size of the change
- +.01 is a fixed absolute step. Relative to each base value it is:

  | dataset | base | arm | relative increase |
  |---|---|---|---|
  | COCO | .03 | .04 | +33.3 % |
  | NUS | .05 | .06 | +20 % |
  | Flickr | .02 | .03 | +50 % |

- It is not the same relative change on the three datasets, and reports must not call it one.
- No other weight and no sweep is added.

## 2. Reading
- "no harm" means only that no D1–D4 rule failed.
- B1 and B2 measure different things:
  - B1 (`val_loss_codon_joint`) is a soft per-slot codon KL.
  - B2 is the training-EMA codeword distribution.
- A B1 decrease is not read as any of these:
  - even use of hard codons or GF-DNA;
  - fewer tuple collisions;
  - better SR / interpretability.
- B2 caveats:
  - Revival injects the median count into re-initialized codewords.
  - B2 covers about 100 EMA updates of training batches.
- P and L are reported separately. N = 3 seeds; no significance test.
- No automatic adoption. The final choice remains CURRENT-BU0.

## 3. Comparator text files (AFTER-LAUNCH supplement)
- The comparator runs' `args.txt` / `log.csv` were not in PINS_CJ. They are now recorded after launch (cells started 17:16:00, runner 17:16:15):
  - 9 BU0 runs + 9 CUR-B runs, args.txt and log.csv each = 36 files, with path and sha256.
  - File: `aux/BASE_TEXT_MANIFEST_20261205_after_launch.json` (sha 7eec7fbe8ecbda906a6ebc780e048d932a4963200cdfdbd4ab20e58a8a7da82f), recorded 17:26:56 KST.
  - No checkpoint or cache was opened or hashed for it.
- At terminal, before the table is read in a report:
  - The 36 files are re-hashed and compared with this manifest. A mismatch puts the comparison on hold and is reported.
  - The BU0 P / L main metrics (mAP@R, unique, dead per seed) read by `table_cj.py` are compared with the stored `stageLRM/out/table/TABLE_LRM.json` (68d72b772393409d774c39af38d7878c5edaf54917c5ce94e95ba0fcbcfab36f).

## 4. NaN handling of B2b
- In `table_cj.ema()`:
  - B2a is the mean of per-bank perplexities. A non-finite bank makes B2a non-finite, so it becomes NA.
  - B2b is Python `max()` over banks. That call skips a NaN that is not first in the list.
- Rule for reports: if B2a is NA for a cell, the B2 reading of that cell is NA. A finite B2b alone is not used to claim a balance change.
- No such case had been observed when this was written. It does not affect the D verdicts.
