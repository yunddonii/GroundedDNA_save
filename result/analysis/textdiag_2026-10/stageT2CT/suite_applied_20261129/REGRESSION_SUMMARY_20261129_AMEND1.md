# REGRESSION_SUMMARY_20261129 amendment 1 (2026-11-29, 감독 groundeddna-7c APREG1–3; 재실행 없음, 수치 불변)

원본 `REGRESSION_SUMMARY_20261129.md`는 그대로 둔다. 아래 문장이 원본의 해당 부분을 대신한다.

## APREG1 — 사본에서만 실패한 22개의 직접 원인 (pristine_v2 로그에서 확인)
원본의 "result/, artifacts/, cache_eval/, logs/를 빼고 복사해서 생긴 것"이라는 한 문장으로 22개 전부를 설명하지 않는다. 원인은 사본이 무엇을 빼고 만들어졌는가이며, 테스트마다 다음과 같다.

| 테스트 파일 (건수) | 직접 원인 (로그의 E 줄) | 빠진 것 |
|---|---|---|
| `test_campaign_ledger` (18) | `CampaignRefused: required campaign source is missing or symlinked: …/artifacts/phase3_selection/selected_n.json` | `artifacts/` |
| `test_args_txt_sign` (2) | `FileNotFoundError: …/result/analysis/textdiag_2026-10/build_cmd.py` | `result/` |
| `test_ablation_campaign_e2e` (1, `test_the_selection_is_in_the_committed_tree`) | `git archive HEAD` returncode 128, `fatal: not a git repository` | **`.git`** — 사본은 `.git`도 빼고 만들었다 |
| `test_prompt_a_handoff` (1, `test_reusing_a_tag_that_already_has_artifacts_is_refused`) | runner가 기존 artifact를 찾아 rc 8로 거부해야 하는데 거부하지 않았다(`promptAblA_cifar_A_v4_P0val.log` 등 기존 기록을 찾는 테스트) | `logs/` / `result/`의 기존 기록. 그 runner가 어느 파일을 찾는지는 따로 확인하지 않았다 |

- collection ERROR 3개(`test_region_router`, `test_rgs8_dispatch`: `ModuleNotFoundError: region_router`; `test_stage2_tools`: `…/result/analysis/textdiag_2026-10/a3_v2.py` 없음)는 원본에 적은 대로다.

## APREG2 — suite30_db 비교의 성격
- suite30_db는 **과거(11-25)의 shared-tree 기록**이다. core 5개 파일의 sha와 pytest 명령 문자열이 이번 실행과 같다는 점에 근거한 역사적 비교다.
- `tests/`의 mtime 관측은 그 뒤 바뀐 `.py`가 새 파일 하나뿐이라는 관측일 뿐이다. 모든 파일의 과거 hash가 같다는 증명이 아니다.
- scripts/, result/ 등 다른 의존성은 완전히 묶이지 않았다.
- 따라서 이것을 새로 돌린 동시 대조군이나, 전역적·인과적 무회귀의 증거로 쓰지 않는다. 결론 문구는 원본 그대로다: "기록된 suite 조건에서 새로 관측된 실패·오류의 이름이나 건수가 추가되거나 바뀌지 않았다."

## APREG3 — 시작 시각
- 전체 suite의 시작은 tmux 원기록 `TMUX_RUN_START`에 따라 **14:21:51**이다(종료 14:33:07, 676 s).
- 원본의 14:21:52는 launch 명령을 출력한 시각이다. 1초 차이이고, 결과에는 영향이 없다.
