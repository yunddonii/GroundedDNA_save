(2026-11-29 19:22 KST) supervision groundeddna-55 CURB-PIN-VERIFY-EXIT, accepted and fixed.
  make_t2ct_curb_pins_87a3539a.sh : the builder as reviewed (v1). Its last lines were
      mv $P.tmp $P ; ( cd $T && sha256sum -c --quiet $P ) && echo PINS_OK ; sha256sum $P
    so a failed verification (left side of an AND-list) did not stop the script under set -e, the PIN was already issued by mv, and the
    final sha256sum made the whole script end rc 0.
  red_old_builder_87a3539a_20261129.txt : reproduction on a synthetic tree (tests/test_t2ct_curb_pins.py fixture; one listed file changed
    right after hashing): old builder rc 0, PINS_OK not printed, the PIN ISSUED, sha256sum reported 1 FAILED.
  Fix (make_t2ct_curb_pins.sh 42a4b6c2): line count check of the temporary list, then `sha256sum -c --quiet "$P.tmp" || exit 1`, then an
    exclusive `ln` (never overwrites) and only then PINS_OK. Root paths are on their own lines (T= / TD= / HF= / CD= / APPLIED=) so a test
    copy can point them into tmp_path.
  New tests tests/test_t2ct_curb_pins.py: 5 passed (normal issue; verify-only failure -> nonzero, no PINS_OK, no PIN, no tmp; existing
    PIN refused and unchanged; gate-1 PIN broken; missing listed file).
  mutants_pin_builder_20261129.txt : 2/2 detected (verify of the new list removed; gate-1 PIN check removed).
  The battery run 2 targets (runner df02df0b, checker e678fc24, tests 701f930b) were not changed.
