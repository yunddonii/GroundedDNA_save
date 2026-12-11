#!/usr/bin/env bash
# Synthetic checks of mirror_main_bundles_20261209.sh v2 (and the v1 defects) on scratch paths only.
set -u
V2=$1; V1=$2; ROOT=$3
rm -rf "$ROOT/cases"; mkdir -p "$ROOT/cases" "$ROOT/bin"
cat > "$ROOT/bin/rsync" <<'FAKE'
#!/usr/bin/env bash
dry=0; for a in "$@"; do [ "$a" = "--dry-run" ] && dry=1; done
if [ "${FAKE_RSYNC_MODE:-pass}" = dryfail ] && [ $dry -eq 1 ]; then exit 23; fi
/usr/bin/rsync "$@"; rc=$?
if [ "${FAKE_RSYNC_MODE:-pass}" = readonly ] && [ $dry -eq 0 ] && [ $rc -eq 0 ]; then chmod a-w "${@: -1}"; fi
exit $rc
FAKE
chmod +x "$ROOT/bin/rsync"
mk() {  # mk <case> -> sets C, makes td/stageX, ma/textdiag_old, plan with one NEW row
  C="$ROOT/cases/$1"; mkdir -p "$C/td/stageX/sub" "$C/ma/textdiag_old"
  echo a > "$C/td/stageX/a.md"; echo b > "$C/td/stageX/b.npy"; echo '{}' > "$C/td/stageX/sub/c.json"
  printf 'stageX\tNEW\t%s/ma/textdiag_stageX_20261209\n' "$C" > "$C/plan.tsv"
}
run() {  # run <script> <arg...>; uses C
  MIRROR_TD="$C/td" MIRROR_MA="$C/ma" MIRROR_PLAN="$C/plan.tsv" MIRROR_WT=/home/yschoi/gdna_textdiag PATH="$ROOT/bin:$PATH" bash "$@" > "$C/out.txt" 2>&1
  echo $?
}
pass=0; fail=0
expect() {  # expect <name> <want rc> <got rc> <extra condition 0/1>
  if [ "$2" = "$3" ] && [ "$4" = 0 ]; then echo "PASS $1 (rc $3)"; pass=$((pass+1)); else echo "FAIL $1 want rc $2 got $3 extra=$4: $(head -c 300 "$C/out.txt")"; fail=$((fail+1)); fi
}
D() { echo "$C/ma/textdiag_stageX_20261209"; }
# 1 normal
mk normal; rc=$(run "$V2" stageX); x=1
[ -f "$(D)/a.md" ] && [ -f "$(D)/sub/c.json" ] && [ ! -e "$(D)/b.npy" ] && [ -s "$(D)/MIRROR_README.md" ] && grep -q '^OK NEW stageX' "$C/out.txt" && x=0
expect normal 0 "$rc" $x
# 2 verify dry run fails with no stdout
mk dryfail; rc=$(FAKE_RSYNC_MODE=dryfail run "$V2" stageX); x=1; grep -q '^OK' "$C/out.txt" || x=0
expect dryrun_fail_no_stdout 7 "$rc" $x
# 3 README write fails (destination made read-only after the copy)
mk readme; rc=$(FAKE_RSYNC_MODE=readonly run "$V2" stageX); x=1; grep -q '^OK' "$C/out.txt" || x=0; chmod -R u+w "$C/ma"
expect readme_write_fail 10 "$rc" $x
# 4 no plan row for the requested source
mk missing; rc=$(run "$V2" stageY); x=1; [ -z "$(ls -A "$C/ma" | grep -v textdiag_old)" ] && x=0
expect no_plan_row 2 "$rc" $x
# 5 plan row present, source folder missing
mk nosrc; printf 'stageZ\tNEW\t%s/ma/textdiag_stageZ\n' "$C" >> "$C/plan.tsv"; rc=$(run "$V2" stageZ); x=1; [ ! -e "$C/ma/textdiag_stageZ" ] && x=0
expect source_missing 2 "$rc" $x
# 6 duplicate row
mk dup; cat "$C/plan.tsv" "$C/plan.tsv" > "$C/p2"; mv "$C/p2" "$C/plan.tsv"; rc=$(run "$V2" stageX); x=1; [ ! -e "$(D)" ] && x=0
expect duplicate_row 2 "$rc" $x
# 7 malformed row (2 fields)
mk twocol; printf 'stageQ\tNEW\n' >> "$C/plan.tsv"; rc=$(run "$V2" stageX); x=1; [ ! -e "$(D)" ] && x=0
expect two_field_row 2 "$rc" $x
# 8 destination outside MA
mk outside; mkdir -p "$C/elsewhere"; printf 'stageX\tNEW\t%s/elsewhere/textdiag_stageX\n' "$C" > "$C/plan.tsv"; rc=$(run "$V2" stageX); x=1; [ ! -e "$C/elsewhere/textdiag_stageX" ] && x=0
expect destination_outside 2 "$rc" $x
# 9 source folder is a symlink
mk srclink; ln -s stageX "$C/td/stageL"; printf 'stageL\tNEW\t%s/ma/textdiag_stageL\n' "$C" > "$C/plan.tsv"; rc=$(run "$V2" stageL); x=1; [ ! -e "$C/ma/textdiag_stageL" ] && x=0
expect source_symlink 2 "$rc" $x
# 10 ADD parent bundle reached through a symlink
mk dstlink; mkdir -p "$C/real_bundle"; ln -s "$C/real_bundle" "$C/ma/textdiag_linked"; printf 'stageX\tADD\t%s/ma/textdiag_linked/worktree_mirror_20261209\n' "$C" > "$C/plan.tsv"; rc=$(run "$V2" stageX); x=1; [ -z "$(ls -A "$C/real_bundle")" ] && x=0
expect destination_parent_symlink 2 "$rc" $x
# 11 unsupported source name
mk badname; rc=$(run "$V2" ../stageX); x=0
expect unsupported_name 2 "$rc" $x
# 12 destination exists
mk exists; mkdir "$(D)"; rc=$(run "$V2" stageX); x=1; [ -z "$(ls -A "$(D)")" ] && x=0
expect destination_exists 2 "$rc" $x
# 13 ADD into an existing bundle
mk add; printf 'stageX\tADD\t%s/ma/textdiag_old/worktree_mirror_20261209\n' "$C" > "$C/plan.tsv"; rc=$(run "$V2" stageX); x=1; [ -f "$C/ma/textdiag_old/worktree_mirror_20261209/a.md" ] && grep -q '^OK ADD' "$C/out.txt" && x=0
expect add_normal 0 "$rc" $x
# v1 defect reproduction (v1 copy with its constants pointed at the scratch case; expected: v1 reports OK)
for m in dryfail readonly; do
  mk v1_$m; sed -e "s#^TD=.*#TD=$C/td#" -e "s#^PLAN=.*#PLAN=$C/plan.tsv#" "$V1" > "$C/v1.sh"
  rc=$(FAKE_RSYNC_MODE=$m run "$C/v1.sh" stageX); chmod -R u+w "$C/ma"
  if grep -q '^OK NEW stageX' "$C/out.txt"; then echo "V1-DEFECT-REPRODUCED $m: v1 printed OK (rc $rc)"; else echo "V1 $m: no OK (rc $rc): $(head -c 200 "$C/out.txt")"; fi
done
echo "v2 checks: pass=$pass fail=$fail"
[ $fail -eq 0 ]
