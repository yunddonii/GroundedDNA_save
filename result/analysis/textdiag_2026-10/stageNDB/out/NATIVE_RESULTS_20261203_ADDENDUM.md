# Native-DNA results — reporting addendum (supervision groundeddna-80; the scored JSON / MD and pins are unchanged)

- Supervised Koike TCBB 2026 has higher GF tie-aware mAP@R than CURRENT on all three datasets: +3.74 / +18.20 / +10.32 percentage points (COCO /
  NUS / Flickr). CURRENT does not beat every native model on retrieval.
- COCO: CURRENT s@10 .3952 is above the native range .1369-.3013; CURRENT SR A-layer O-p / A / L are above all four native comparators, while Koike
  2026's O (= label-level AP) exceeds CURRENT. SR axes and s@10 are distinct whole-code semantic proxies, not proof of all-slot disentanglement or
  human-verified relations.
- Denominators: in the Flickr rows n_q = 495 counts the AP / label-valid queries, while P(d10 = 0) uses all 500 queries (CURRENT .314 = 157 / 500).
- Unchanged qualifications: two supervision panels (U0-FD vs S); PRIMO-15 = frozen 80-nt predictor length-transfer diagnostic; CURRENT trained with
  captions; seed 42, validation-only native stage-1 E* vs the stored CURRENT final; substitute caches; query bootstrap does not cover training-seed
  uncertainty; the S1 historical anchor failure stays failed (the full-horizon results do not turn it into a pass).
