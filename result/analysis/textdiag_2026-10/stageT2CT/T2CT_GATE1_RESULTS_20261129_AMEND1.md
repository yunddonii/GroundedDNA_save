# T2CT gate-1 결과 부록 1 — 보고 사실 정정 (2026-11-29, 감독 groundeddna-b2 G1-REPORT-COUNT / VALPATH / VALGATE; 재실행·소스 수정 없음)

원본 `T2CT_GATE1_RESULTS_20261129.md`(그 시점의 sha는 reply 18:0x에 있다)와 고정 사전 등록·gate-1 package·PIN·원 결과 JSON은 보존한다. 아래 문장이 원본의 해당 문장을 대신한다. 통과 판정은 바뀌지 않는다.

## C1. 항목 수 (G1-REPORT-COUNT)
- `run_gmech.json`의 Boolean 항목은 **21/21**이다. 원본·reply·STATE·MODI의 "22/22"는 틀렸다. log의 마지막 "PASS <경로>" 줄까지 센 집계 오류였다.
- 나머지 수는 맞다. `run_goff.json`은 17/17, `gmech_harness.json`은 23/23이다.
- G-off gate는 O1–O5 다섯 family이고, O2가 두 항목이라 Boolean은 **6/6**이다.
- 네 JSON의 `checks`에서 다시 셌다(18:2x).

## C2. validation의 text-DNA 경로 (G1-REPORT-VALPATH)
- 원본은 "정확한 소스 위치는 추적하지 않았다"고 적었다. 위치는 다음과 같다(감독 지적, 내가 소스에서 확인함).
  - `model_siglip2.py:6986–7006`의 fallback이다. 다음 세 조건이 모두 맞으면, training 전용 routing 분기(`compute_text_path`)와 별개로 지역 변수 `text_part_tokens`를 다시 만든다.
    - `lambda_text_hash` / `lambda_text_hash_ntxent` / `lambda_codeword_text_proto` / `lambda_text_codon_rel` 가운데 하나가 0보다 크다.
    - 그때까지 `text_part_tokens is None`이다.
    - `cached_text_part_raw`가 있다.
  - 그 뒤 `:7028–7046`에서 text-DNA를 계산한다.
  - image `base_indices`는 그보다 앞선 `:6964–6968`에서 이미 만들어진다.
- 공개 출력의 `text_part_tokens=None`(routing 단계의 값)과, 그 뒤 지역 변수를 다시 만드는 것을 혼동하지 않는다.
- 실제 배포 추출은 이 fallback을 타지 않는다. `extraction_siglip2.py:108–109`가 `cached_text_part_raw=None, cached_has_text=None`으로 부르고, `stageSR/sr_codes.py:137–138`이 그 `encode_split`을 쓴다.
- 이 설명은 이 고정 recipe의 보조 text 경로(trainer의 validation forward)에 한정한다.

## C3. val txt와 gate의 관계 (G1-REPORT-VALGATE)
- 원본의 "val txt는 어떤 gate에도 쓰지 않는다"를 좁혀 고친다.
  - `check_t2ct.py:161`은 val txt **열이 있는지**는 요구한다.
  - `:163`의 `must_finite`와 그 뒤 w1 / changed / 양수 판정에는 val txt **값**이 들어가지 않는다.
- 정확한 문장: "val txt는 열의 존재를 검사하지만, 그 값의 유한성·범위·양수 여부는 gate 조건이 아니다."

## 바뀌지 않는 것
- gate 1의 모든 통과 판정, 수치, 허가 소진, 범위(G-off는 한 경로의 동일성, G-mech는 기술 확인).
- G-mech raw↔raw는 복원한 e004의 CPU encoding 대 SR 추출의 dump 비교다. 원 GPU validation trace와 직접 비교한 결과가 아니다.
- scientific_goal_met=false. mutant run2 23/25(rc 1)와 보충 6/6 기록도 그대로다.
