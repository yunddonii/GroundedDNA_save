# MAQ 복구 패키지 v3 — addendum 1 (2026-11-28 22:14 KST, from the file mtime; 감독 "MAQ 복구 v3 조건부 1회 허가"의 보고 문구 정정)

원 패키지 `MAQ_RECOVERY_PACKAGE_20261128_v3.md`(c026e8fc)와 PIN된 source, AMEND2는 바꾸지 않는다. 실행 범위와 조건도 그대로다.

## 정정 1 — preflight가 읽는 파일
- `maq_extract.py`의 `--preflight` 도움말("reads no data")과 runner 주석("no data read")은 부정확하다.
- 정확한 표현: preflight는 **데이터셋 loader와 forward 전에 끝나는 검사**다. 이미지, cache 행, caption은 읽지 않는다.
- 실제로 읽는 파일 (source 기준):
  - `--sr_codes`로 받는 SR attempt-2 기준 npz와 그 sidecar json (149–150행). 이 npz는 이미 허가된 MAQ 입력이다.
  - 그 checkpoint `model_state_dict.pth` (163행)와 runtime sidecar (`apply_inference_epoch`, 166행).
  - endpoint의 `args.txt`, 그리고 helper가 선택하는 run root `config.pt` (`maq_config_bind`, `parse_args_txt`, 157–158행).
  - model 생성(162행)이 읽는 파일: slot별 whitening npz(`--text_whiten_npz`)와 pretrained CLIP snapshot.
  - 기록을 쓸 때 필요한 pin된 source(`postbio_score.py`, `slot_aware_projection.py`)의 hash.

## 정정 2 — 테스트 41개의 성격
- 41개가 모두 합성이거나 데이터 없는 테스트는 아니다. 세 종류로 나뉜다.
  - **가짜 child 또는 합성 fixture**(model load와 forward 없음): 규칙, packing, parts guard, preflight 규약, config 결합, 출력 상한, runner 환경.
  - **toy model**: 표·hook·assert 테스트. 실제 model은 아니다.
  - **실제 validation SR 기준 파일을 읽는 테스트**: 기존 K = 1 / score 회귀 테스트. 선언된 attempt-2 Flickr CPD s42 code·score와 SR 축을 읽기만 한다. 후보는 합성이다.
- 실제 checkpoint 위의 추출 gate R1–R5는 어느 테스트에서도 실행되지 않았다. 이번 실행에서 처음 확인된다.

## 결과 보고 범위 (감독 참고 사항 반영)
- `maq_preflight_check.py`는 런타임 map 9개를 따로 검사하지 않는다. pin된 producer의 `runtime_asserts`가 실패하면 기록을 쓰기 전에 raise하는 것에 기댄다.
- 그래서 결과 보고에는 데이터셋마다 다음을 명시한다: 런타임 map 9개가 모두 True인지, parts 5 / 4, config 결합 identity, state digest 전후.
