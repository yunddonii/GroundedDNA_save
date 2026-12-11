## 2026-12-09 [user decisions: "cosine 유지 (권장)" after the BI report and the text_code_kl discussion; earlier "임시폴더+conda 압축 (권장)" for the TK cells' disk floor] 🟢 `text_code_kl` stays cosine (CURRENT-BU0 unchanged; no Euclidean switch, no removal arm). Disk: this session's scratchpad (81,986 files, ~5.1 GB) and the conda tarballs in ~/.conda/pkgs (379 files, 3.99 GB) were deleted; the 27,600 MiB cells floor was kept

- Basis shown to the user: ED0 (cosine caption codeword ≠ quantizer codeword in 15.4 % of text / 9.2 % of image slot observations);
  EK (Euclidean: no harm on D1–D4, more codewords used in 5/6); BI F2 (place / scene gain, COCO object loss −.018 P / −.007 L, Flickr scene
  loss, fewer own-codon hits for COCO action at P); removal never tested on BU0 (on the October recipe it cost −.004 mAP but replacing it
  lowered the codon-level slot signal on 2/3 seeds). Options offered: keep cosine (recommended) / removal arm / Euclidean switch.
- Cleanup record: `stageTK/disk_cleanup_20261209/` (BEFORE / AFTER, file lists, conda log). /home/anaconda3/pkgs is not writable and was
  untouched; the dna_hashing env imports were checked after the cleanup.

