# MAQ 사전 등록 amendment 2 — run1 실패 뒤 복구 (2026-11-28 22:0x KST; 결과 전)

**근거.**
- run1이 rc 10으로 실패했다(21:42:22–21:42:31). 원인은 runner가 `GDNA_NUM_SEMANTIC_PARTS=5`를 설정하지 않은 것이다.
- 감독 지시 "MAQ run1 실패 확정 및 실행 순서 변경" §2를 따른다.

**바꾸지 않는 것.**
- 원본(ceddc287)과 AMEND1(d80553f3)의 계산, 규칙, draw, 주 비교, 추정량.
- checkpoint, config, cache, 모집단.
- 추출 경로의 성공 조건: rc 0, R1–R5, K = 1, cap, 사후 PIN. 완화하지 않는다.

## X1. 실행 환경
- runner는 Python을 시작하기 전에 export한다.
  - `GDNA_NUM_SEMANTIC_PARTS=5`, `CUDA_VISIBLE_DEVICES=`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`
  - `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, `PYTHONHASHSEED=0`
- model을 부르는 호출은 모두 `env -u PYTHONPATH -u POSTBIO_DUMP`로 시작한다.
- 이 환경은 기존 SR 추출 runner(`stageSR/tcrtsr/run_tcrtsr.sh`)의 값과 같다. 테스트가 두 파일을 대조한다.

## X2. slot 수 검사
- `maq_extract.check_parts`는 model 생성 전에 import된 module이 NUM_SEMANTIC_PARTS 5, NUM_LOCAL_PARTS 4인지 확인한다. 아니면 거부한다.

## X3. preflight (다음 복구 실행 안의 실제 runtime 단계)
- 데이터셋 셋 모두에서 먼저 확인한다: model 생성, checkpoint 로드, 런타임 assert, config.pt 결합, state digest 전후 일치. 그다음에야 추출을 시작한다.
- 이 단계는 checkpoint, whitening, config를 실제로 읽는다. 데이터 없는 검사가 아니다. 그래서 별도 복구 허가 안에서만 돈다.
- **수용 규약** (`maq_preflight_check.py`). 다음을 **모두** 만족해야 받는다.
  - wrapper rc가 3이다.
  - log의 마지막 줄이 정확히 `[postbio] the wrapper never saw a deployment forward`다. 이것은 preflight가 일부러 forward를 하지 않았을 때 wrapper가 내는 전용 종료다.
  - 새 기록(`preflight_<ds>.json`)이 단계 시작 뒤에 쓰였다.
  - 기록의 protocol이 `maq-preflight-v1`이고 pass가 True다.
  - 기록의 result_dir, checkpoint sha, sr_codes sha, config.pt 경로와 sha가 manifest와 같다.
  - slot 수가 5 / 4이고, state digest가 전후로 같다.
- rc 0을 포함한 다른 rc, 다른 마지막 줄, 오래되었거나 실패했거나 다른 run의 기록이면 거부한다(rc 9). 이때 추출은 하나도 시작하지 않는다.

## X4. 출력 상한
- 2 GiB 검사의 대상은 원래의 다섯 파일 그대로다: npz, sidecar json, score json, extract log, score log.
- preflight 기록과 log는 합에 넣지 않는다. 지우지도 않는다. 상한 규칙을 바꾸는 것이 아니다.

## X5. 출력과 기록
- 새 출력 폴더 `out/run2`, 새 tmux 이름 `maq_run2_20261128`, 새 PIN 버전을 쓴다.
- 실패한 run1의 출력, status, log, 그때의 PIN ea3aa743과 manifest f56fe667은 보존한다.
