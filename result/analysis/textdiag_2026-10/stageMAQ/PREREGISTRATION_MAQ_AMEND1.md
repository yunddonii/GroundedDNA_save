# MAQ 사전 등록 amendment 1 (2026-11-28 21:2x KST; 결과 전, 실행 전)

**근거.** 감독 `MAQ_package_science_review_20261128.json`과 "MAQ 추가 기술 검토"(config.pt 결합)를 반영한다.

**적용 방식.** 원본 `PREREGISTRATION_MAQ.md`(ceddc287)는 바꾸지 않는다. 이 문서가 그 위에 덧붙는다. 계산, draw 수, 주 비교는 바꾸지 않는다.

## M1. random 기준값과 구간의 정의 (명확화)
- B층 random 기준값은 세 draw의 pooled count(TP / FP / share / judged)를 먼저 평균한 뒤 계산한 비율이다.
  - precision 같은 비율은 draw마다 구한 비율의 단순 평균과 다를 수 있다. 보고에서도 이 정의로 표시한다.
- 구간은 query 행 bootstrap(1,000회, seed 0)이다. gallery와 고정된 random 3 draw에 **조건부**인 구간이다. draw 사이의 변동은 구간에 들어 있지 않다.

## M2. 출력 상한 (실행 가능하게 구현)
- 원본 §3의 "데이터셋당 2 GiB, 완료 후 확인"은 `maq_output_cap.py`로 구현했다.
  - 대상 파일은 데이터셋마다 다섯 개다: `maq_<ds>.npz`, `maq_<ds>.json`, `score_<ds>.json`, `extract_<ds>.log`, `score_<ds>.log`.
  - 그 합을 `output_cap_<ds>.json`에 기록한다.
- 합이 2 GiB(2,147,483,648 bytes)를 넘거나 파일이 하나라도 없으면 runner가 rc 13으로 멈춘다. 산출물은 지우지 않는다.

## M3. config.pt 결합 (새 실행 전 조건)
- 추출은 `slot_role_probe.parse_args_txt`로 인자를 읽는다. 이 함수는 `dna_utils/args_txt_sign.find_config_pt`가 고른 config.pt에서 음수 값의 부호를 복원한다.
  - 선택 규칙: endpoint 폴더의 config.pt가 먼저다. 그것이 없고 경로가 `epoch_ckpt/eNNN` 형태일 때만 run root의 config.pt를 쓴다.
- 11-28 준비 확인 결과, 세 endpoint 모두 endpoint config.pt가 없다. 그래서 run root의 config.pt가 선택된다. 복원되는 음수 값은 `codebook_freeze_after_epoch = -1` 하나다.
- 선택된 경로와 sha를 manifest와 PIN에 넣었다.
- `maq_config_bind.check`가 parse 전에 다음을 확인한다: 지금 helper가 고르는 파일이 선언된 경로와 같고, sha도 같다.
  - 선택된 파일이 없거나, 다른 경로이거나(예: endpoint config.pt가 새로 생겨 우선되는 경우), 바이트가 다르면 거부한다.
  - helper의 의미는 바꾸지 않는다.

## M4. gate의 상태 (보고 문구)
- 추출 gate R1–R5와 K = 1 회귀 gate는 이번 실제 실행에서 **처음** 확인된다.
- 패키지 §3의 "K = 1 회귀 gate 통과"는 실제 SR code 위에서 합성 후보로 채점 경로를 재생한 테스트 결과다. 실제 추출 경로를 미리 통과했다는 뜻이 아니다.
