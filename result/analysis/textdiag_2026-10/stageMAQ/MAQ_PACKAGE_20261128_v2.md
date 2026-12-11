# MAQ 패키지 v2 (2026-11-28 21:3x KST) — 감독 MAQ v1 검토와 추가 검토(config.pt) 반영본

**근거.**
- `MAQ_package_science_review_20261128.json`(출력 상한, 추정량 문구).
- "MAQ 추가 기술 검토"(config.pt 결합).

**보존한 것.**
- v1 패키지 `MAQ_PACKAGE_20261128.md`(5e5bf5f3).
- v1 PIN `PINS_MAQ_v1_02a4a4ac.txt`와 manifest `maq_manifest_v1_94bee1d7.json`.
- 쓰지 않은 중간본: `PINS_MAQ_pre_b8a5111d_unused.txt`, `PINS_MAQ_v2pre_beb57ea4_unused.txt`, `maq_manifest_v2pre_f56fe667_unused.json`.
- 변형 run 1–3.

**실행한 것.** 실제 추출이나 채점은 하지 않았다. 실제 기록에 대해서는 config.pt 결합 준비 확인(읽고 hash만 함)만 했다.

**수용 여부.** 지적을 모두 수용했다. 실질 이견은 없다.

## 1. 변경

| 지적 | 변경 | 파일 (sha) |
|---|---|---|
| 출력 2 GiB를 실제로 검사 | 데이터셋마다 다섯 파일(npz, sidecar json, score json, 두 log)의 합을 `output_cap_<ds>.json`에 기록한다. 2 GiB를 넘거나 파일이 하나라도 없으면 rc 13으로 멈춘다. 지우지 않는다 | `maq_output_cap.py` (799609cd), `run_maq.sh` |
| 추정량 문구 | random 기준값은 세 draw의 pooled count 평균으로 계산한 비율이다. 구간은 고정 gallery와 고정 3 draw에 조건부인 query bootstrap이다 | `PREREGISTRATION_MAQ_AMEND1.md` (d80553f3) M1 |
| config.pt 결합 | helper `args_txt_sign.find_config_pt`가 지금 고르는 파일이 manifest에 선언한 경로와 같고 sha도 같은지를 parse 전에 확인한다. 다르면 추출이 거부한다(rc 10). helper의 의미는 바꾸지 않았다 | `maq_config_bind.py` (eac6ea82), `maq_extract.py` (09fd1c86), `run_maq.sh` (1edc61cf), `make_maq_pins.py` (d1fb6b6f), AMEND1 M3 |
| gate 상태 문구 | R1–R5와 K = 1 회귀 gate는 실제 실행에서 처음 확인된다. v1 §3의 "K = 1 통과"는 실제 SR code 위에서 합성 후보로 돌린 테스트 결과다 | AMEND1 M4 |

- 계산, draw 수, 주 비교는 바꾸지 않았다. `maq_score.py`는 7c9d518b 그대로다.

## 2. config.pt 준비 확인 (실제 기록, 읽기만)
- 기록: `static/config_bind_prep_check_20261128.json`.
- 세 endpoint 모두 endpoint config.pt가 **없다**. 그래서 run root의 config.pt가 선택된다.
  - COCO d332fae7…, NUS 0d6a1e36…, Flickr d1947c25….
  - 세 파일과 helper가 PIN에 들어 있다.
- 복원되는 음수 값은 `codebook_freeze_after_epoch = -1` 하나다.

## 3. 검증 (owner 실행)

**테스트.** `tests/test_maq.py` **26 passed**. v1의 17개에 9개를 더했다.
- config 결합 5개:
  - 선언한 root config.pt를 받아들인다.
  - 새 endpoint config.pt가 생겨 우선되면 거부한다. 바이트가 같은 사본인 경우도 경로 검사가 거부한다.
  - 바이트 변경과 선택 없음(epoch_ckpt 형태가 아닌 경로)을 거부한다.
  - endpoint config.pt가 선언된 경우 그것을 쓰고, root를 선언했으면 거부한다.
- 출력 상한 4개: 정상, 경계(= 상한), 초과, 파일 누락. 파일은 지우지 않는다.

**변형.** `mutants_maq_run4.json`(8b181b35) **16/16 검출**, baseline 26 passed.
- run 3(dc931af2)은 15/16이었다. 놓친 것은 경로 검사였는데, 기존 테스트에서는 sha 검사가 먼저 잡았기 때문이다. 바이트가 같고 경로만 다른 테스트를 추가했다. 기록은 보존했다.

**PIN.** **PINS_MAQ v2 = ea3aa743**(159항목, `sha256sum -c` OK).
- manifest `maq_manifest.json`에 데이터셋별 `config_pt`, sha, 선택 규칙, endpoint config 존재 여부를 넣었다.

## 4. 요청
- `run_maq.sh` 1회(CPU, tmux `maq_run1_20261128`).
- 감독 계획대로 TCX cells와 겹치지 않게 돈다. 어느 쪽을 먼저 돌릴지는 감독이 정한다.
