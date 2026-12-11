# MAQ 복구 패키지 v3 (2026-11-28 22:1x KST) — run1 실패(rc 10) 뒤, 1회 복구 실행 요청

**근거.**
- 감독 지시 "MAQ run1 실패 확정 및 실행 순서 변경" §2.
- 실행 순서: TCX cells가 21:52:50부터 돌고 있다. MAQ 복구 실행은 **TCX가 끝난 뒤**, 겹치지 않게 요청한다.

**지금까지 실행한 것.** 실제 model load를 포함해 아무것도 실행하지 않았다. 아래 검증은 모두 합성 fixture와 가짜 child 실행이다.

## 1. run1 보존 (그대로 둠)

| 항목 | 내용 |
|---|---|
| 출력 | `out/run1/extract_flickr.log` |
| status | `stageV8/r7_checks/tmux/maq_run1_20261128.{status,log}`, rc=10 |
| 당시 PIN | `PINS_MAQ_v2_ea3aa743_run1.txt` |
| 당시 manifest | `maq_manifest_v2_f56fe667_run1.json` |
| 당시 source | `run_maq_v1_1edc61cf.sh.txt`, `maq_extract_v1_09fd1c86.py.txt` |
| 기록 | MODI 2026-11-28 "MAQ run1" 🔴 |

## 2. 변경 (`PREREGISTRATION_MAQ_AMEND2.md` ba243847)

| 항목 | 변경 | 파일 sha |
|---|---|---|
| X1 환경 | Python 시작 전에 export한다: GDNA_NUM_SEMANTIC_PARTS=5, CUDA_VISIBLE_DEVICES=, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, OMP 8, MKL 8, PYTHONHASHSEED 0. model 호출은 모두 `env -u PYTHONPATH -u POSTBIO_DUMP`로 한다. 값은 `run_tcrtsr.sh`와 같다 | run_maq.sh c8d8b12e |
| X2 slot 수 | `check_parts(MS)`가 model 생성 전에 5 / 4를 확인한다 | maq_extract.py 6bb720b5 |
| X3 preflight | 세 데이터셋 모두 생성, 로드, assert, config 결합, digest를 확인한 뒤에 추출한다. 수용 규약은 rc 3, 정확한 wrapper 마지막 줄, 단계 시작 뒤에 쓰인 기록, protocol, pass, identity(result_dir, ckpt, sr_codes, config.pt), 5 / 4, digest다. 그 밖은 rc 9로 멈추고 추출하지 않는다 | maq_preflight_check.py eaa6ced9 |
| X4 상한 | 2 GiB 대상은 원래 다섯 파일 그대로다. preflight 기록과 log는 넣지 않고, 보존한다 | run_maq.sh 주석, AMEND2 |
| X5 출력 | `out/run2`, tmux `maq_run2_20261128`, 새 PIN | — |

- 바뀌지 않은 것: maq_score.py 7c9d518b, maq_config_bind.py eac6ea82, maq_output_cap.py 799609cd, manifest f56fe667(내용과 sha 모두 같다), 원본 사전 등록, AMEND1, 주 비교.
- 추출 경로의 rc 0, R1–R5, K = 1, cap, 사후 PIN 조건은 완화하지 않았다.

## 3. 검증 (owner 실행, model load 없음)

**테스트.** `tests/test_maq.py` **41 passed**(19 s). v2의 26개에 15개를 더했다.

- slot 수 검사:
  - 5 / 4는 받고, 6 / 5, 5 / 5, 4 / 3은 거부한다.
  - 정적 검사: main에서 `check_parts(MS)`가 `SigLIP2SemanticOTModel(args)`보다 앞에 있다.
- preflight 규약:
  - 받는 경우: rc 3, 정확한 마지막 줄, 맞는 기록.
  - 거부하는 경우:
    - rc 0, rc 1
    - 마지막 줄이 다름
    - pass False, protocol 다름, checkpoint sha 다름, slot 6, digest 변화, config 경로 다름
    - 시작 시각보다 오래된 기록, 기록 없음
- **가짜 child runner** (실제 `run_maq.sh`의 M / TD / PY 세 줄만 tmp로 바꾼 복사본; 가짜 python이 child의 환경과 인자를 기록한다):
  - 부모 환경이 비어 있을 때와, 부모에 `GDNA_NUM_SEMANTIC_PARTS=6`, `POSTBIO_DUMP`, `PYTHONPATH`가 잘못 들어 있을 때 둘 다 확인했다.
    - model 호출 6번(preflight 3, 추출 3)이 모두 고정 환경 7개 값을 받았다.
    - POSTBIO_DUMP와 PYTHONPATH는 없었다.
    - preflight 3개가 모든 추출보다 먼저 돌았다.
    - runner는 rc 0, `[maq] ok`로 끝났다.
  - 규약에 맞지 않는 preflight(rc 0으로 끝남, 다른 identity의 기록) → runner rc 9, 추출 0회.

**변형.** `mutants_maq_run6.json`(169177d1) **26/26 검출**, baseline 41 passed. 새로 넣은 변형:
- runner의 5-slot export 제거, POSTBIO_DUMP unset 제거, preflight check에 실제 rc 대신 3을 넘김
- parts 검사 본문과 호출 위치
- preflight의 rc / 마지막 줄 / 오래된 기록 / identity / config 조건

**PIN v3** = **62f59821**(161항목, `sha256sum -c` OK). AMEND2, preflight check, 테스트, 변형 driver가 들어간다.

## 4. 요청 (TCX cells가 끝난 뒤, 1회)
- 명령: `GDNA_TMUX_STATE_DIR=<stageV8/r7_checks/tmux> tmux_run.sh maq_run2_20261128 bash <stageMAQ>/run_maq.sh`
- 착수 직전 확인:
  - TCX 프로세스가 모두 끝났다.
  - maq_run2 세션과 out/run2가 없다.
  - 전체 PIN 검증, CPU / offline.
- 범위는 v2와 같다: 데이터셋당 preflight 900 s, 추출 3,600 s, 채점 3,600 s, kill-after 60 s.
- 실패하면 보존하고 보고하며, 재시도하지 않는다.
