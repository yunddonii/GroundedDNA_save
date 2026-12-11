# T2CT 적용 후 회귀 요약 (T2CT_apply1_postregression_20261129, 감독 groundeddna-1a)

## 적용
- 사전 확인: `DEV/PRE_APPLY_REVIEW_20261129.txt`(e8059d08), 14:21:06 KST
  - 고정 hash 7개(package e23bc402, PIN d8889ed7, BASE 6b51b202, CHANGED ad63f3eb, apply e86b0a19, wrapper 67187a52, test cbb39f9d)가 승인과 같다.
  - PIN 34줄 verify rc 0, snapshot = CHANGED, shared base6 = BASE, 새 test 없음, pre_apply와 기록 없음, 출력 경로 없음
  - tmux / ps / cwd에 importer 0, nvidia-smi rc 0이고 compute process 0
  - `--dry-run` rc 0, 아무것도 쓰지 않음
- 적용: `bash /home/yschoi/gdna_bb_dev/t2ct_20261129/apply_t2ct.sh --apply`, 14:21:27–14:21:28, rc 0. 허가는 소진됐다.
  - 로그: `DEV/apply_run_20261129.log`(e802b70e)
- 독립 확인(14:21:38)
  - APPLIED_AT이 비어 있지 않다("2026-11-29 14:21:28 KST").
  - POST_APPLY가 정확히 4줄이고 live hash와 같으며, SNAPSHOT_CHANGED와 같다.
  - backup 3개가 고정 base identity와 같고, backup 자기 검사도 통과한다.
  - 바꾸지 않은 base 3개(loss, extraction, dataloaders)도 그대로다.

## 회귀 (단독, 동시 실행 없음)
- 명령: `bash /home/yschoi/gdna_bb_dev/t2ct_20261129/run_suite_t2ct_v2.sh /home/yschoi/gdna_textdiag <this dir> present:cbb39f9d…`
  - tmux `t2ct_suite_applied_20261129`, 14:21:52–14:33:07, 676 s, status rc 0
  - cmd / log / status: `stageV8/r7_checks/tmux/t2ct_suite_applied_20261129.*`
- 결과
  - pytest rc 1. 100 failed / 2115 passed / 55 skipped / 7 warnings / 1 error / 40 subtests passed
  - 이벤트 구성: FAILED 98 + SUBFAILED 2, ERROR 1
  - source_unchanged_rc 0, testfile_unchanged_rc 0
  - 실행 뒤 shared tree는 그대로 POST_APPLY와 같다.
- 집중 테스트(같은 CPU 조건, 적용된 shared tree): **58 passed**, rc 0(`focused.log` c4f2ef26, 정확한 명령 포함)

**비교** (`tools/compare_suite_events.py` 424dbca8, report-only)
- 이 parser는 FAILED, SUBFAILED(params), ERROR를 따로 나누고, 이름과 건수의 multiset으로 비교한다.
- 음성 대조: FAILED 1줄을 빼고 ERROR 1줄을 더한 사본에서 두 차이를 모두 검출했다.

| 기준 | FAILED | SUBFAILED | ERROR | passed | 판정 |
|---|---|---|---|---|---|
| **suite30_db**(11-25, 같은 shared tree, 같은 pytest 명령) | 동일 multiset | 동일 | 동일 | +58 | 새로 관측된 실패·오류의 추가나 변화가 없다 |
| pristine_v2 / snap_v3(scratch 사본) | +1 / −22 | 동일 | −3 | +140 / +82 | 차이는 전부 사본 쪽 원인이다(아래) |

**suite30_db가 적용 전 기준인 근거**
- 그 run의 source_before에서 핵심 5개 파일(model, loss, train, config, dataloaders)이 T2CT base와 같은 sha다.
- 그 뒤 `tests/`에서 바뀐 `.py`는 `test_codon_input_mix.py` 하나뿐이다(mtime으로 확인).
- pytest 호출 문자열이 같다.
- 한계: shared tree의 다른 파일(scripts, result 등)이 11-25 이후 바뀌었는지는 hash로 전부 확인하지 않았다.

**사본과의 차이 귀속**
- 사본(snapshot, pristine)은 `result/`, `artifacts/`, `cache_eval/`, `logs/`를 빼고 복사했다. 그래서 사본에서만 다음이 생겼다.
  - collection ERROR 3개: `test_region_router`, `test_rgs8_dispatch`는 `ModuleNotFoundError: region_router`, `test_stage2_tools`는 `FileNotFoundError: …/result/analysis/textdiag_2026-10/a3_v2.py`
  - 추가 FAILED 22개: `test_campaign_ledger` 18, `test_args_txt_sign` 2, `test_ablation_campaign_e2e` 1, `test_prompt_a_handoff` 1
- 사본에서 "없던" FAILED 1개(`tests/test_rgs8_dispatch.py::test_overlay_differs_only_at_role_sites`)는 사본에서 그 파일이 collection ERROR라 실행되지 않았기 때문이다. 이 실패는 suite30_db에도 있다. 즉 적용 전부터 shared tree에 있던 실패다.
- 개별 기존 실패의 원인은 이번에 다시 귀속하지 않았다.
- 결론 문구: **기록된 suite 조건에서 새로 관측된 실패·오류의 이름이나 건수가 추가되거나 바뀌지 않았다**(suite30_db 기준). 전체 pass나 전역적 무결함은 입증하지 않는다.

## 범위
- source 적용 완료와, 실제 old/new 학습 동일성(G-off, 실데이터, 별도 허가), 과학적 효과는 서로 다른 것이다.
- rollback은 필요하지 않았고 돌리지 않았다. 적용 허가는 소진됐고 재적용은 하지 않는다. scientific_goal_met=false.
