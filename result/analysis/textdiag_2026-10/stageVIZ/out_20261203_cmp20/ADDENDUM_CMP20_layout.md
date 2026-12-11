# ADDENDUM to PRENOTE_CMP20.md (written 2026-12-03 13:55 KST, after the run)

The prenote (sha256 a3e3113c3686f28e7fc50d17f74831e6f0ce567fd6aa686b171985533abd6a45) is unchanged. Nothing in it proved
impossible. This file records small layout and process details that differ from, or add to, its wording. None changes a
model, a code file, the ranking, a measure, a statistic, the eligible set or the drawn queries.

1. Query title (prenote section 8): the q_index and the first human caption (COCO) or the labels (NUS) are drawn in a
   block title line directly above the query image, spanning the page width, not inside the narrow query-image axes
   title. This keeps long captions on one line.
2. The query's labels are also printed under the query image for NUS, not only for COCO.
3. Before the single real run, the rendering function was checked once in the session scratchpad with SYNTHETIC images
   and values only (`fig3cmp.py --layout-test`; no real code, label, caption or image file read). After that check the
   x-label padding and the dpi (100 -> 120) were changed. The script sha256 recorded at the start and at the end of the
   real run is 4c2dda05dac7d27383637e53fee08a882f078bd7edb0cc2a21a9a17193afdaf4 (unchanged during the run).
4. `opened_files.n_images` in CMP20_RECORD.json is 726, not 40 x 21 = 840, because it counts distinct files: the same
   gallery image often appears in both rows of a query.
5. After the run, single query blocks of the PNGs were cropped into the session scratchpad so the agent could look at them
   at full resolution. Those crops are not outputs.
