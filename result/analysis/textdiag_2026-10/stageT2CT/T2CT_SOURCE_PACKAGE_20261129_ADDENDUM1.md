# T2CT 소스 패키지 addendum 1 — 보고 문구 정정 (2026-11-29, 감독 groundeddna-1a §3; 재실행 없음)

원본 `T2CT_SOURCE_PACKAGE_20261129.md`(e23bc402)는 그대로 둔다. 아래 문장이 원본의 해당 문장을 대신한다.

1. **suite 결론 문구.** 원본 §3의 "이 변경 때문에 생긴 실패는 없다"를 다음 문장으로 바꾼다.
   - "기록된 suite 조건에서 새로 관측된 실패·오류의 이름이나 건수가 추가되거나 바뀌지 않았다."
   - 이것은 그 관측 조건에서의 증거다. 전체 pass나 전역적 무결함을 입증하지 않는다.
2. **121의 구성.** 121 failed는 FAILED 119와 SUBFAILED 2의 합이다.
   - SUBFAILED 2는 `tests/test_text_supervision_experiments.py::TextDNAHelperRegressionTest::test_factual_helper_matches_legacy_block_with_and_without_residual`의 `local_residual=False`와 `local_residual=True`다.
   - 오류(ERROR) 4개는 별도다: `test_matrix_self_source_transition.py`, `test_region_router.py`, `test_rgs8_dispatch.py`, `test_stage2_tools.py`.
   - pristine_v2, snap_v2, snap_v3에서 세 종류 모두 이름과 건수의 multiset이 같다. 확인 도구: `tools/compare_suite_events.py`. 고의로 고친 사본에서 차이를 검출하는 음성 대조도 통과했다.
   - 개별 기존 실패의 원인은 이번에 다시 귀속하지 않았다. 이 한계는 그대로 남는다.
3. **테스트 파일 identity의 범위.**
   - pristine_v2는 v1 wrapper로 돌렸다. 새 테스트 파일의 before/after 결속(sha 또는 부재)을 명시적으로 확인한 것은 최종 snapshot v3(wrapper v2, `present:cbb39f9d…`)뿐이다.
   - pristine 실행에 같은 검사를 했다고 소급해 쓰지 않는다.
   - pristine 사본에 그 파일이 없다는 것은 실행이 끝난 뒤(14:22) 사본을 직접 확인해 얻은 사실이다. pristine_v2 로그에도 그 파일 이름이 0회 나온다. 둘 다 실행 전후로 결속한 증거가 아니다.
4. **가짜 tree 테스트의 평가 주체.**
   - apply 15개와 wrapper 5개의 통과는 내가(owner) 실행해 보고한 결과다.
   - 감독은 이 보고와 fixture 코드를 정적으로 검토해 평가했다. 감독이 직접 실행한 결과가 아니다.
