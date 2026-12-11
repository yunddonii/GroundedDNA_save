# TCX 채점 패키지 v1 (초안, 2026-11-28 22:1x KST) — SR 63 추출 + 짝 30 + D-a 72 job + 판정, CPU 1회

**상태.** 초안이다. cells가 끝난 뒤 다음을 채우고 정식으로 제출한다.
- manifest(`tcxsr_manifest.json`)와 그 sha
- PIN(`PINS_TCXSCORE.txt/json`)
- runner의 `@MAN_SHA@`
- 정적 검사 결과

**허가 범위.** 지금 허가된 것은 없다. TCX cells와 MAQ run2가 끝나고 감독 확인을 받은 뒤 1회 실행한다.

**근거.**
- `PREREGISTRATION_TCX.md` §4–5(3087b76d)
- `PREREGISTRATION_TCX_AMEND1.md`(bd7bea68)
- smoke 패키지 v2 §7

## 1. 범위 (사전 등록 그대로)

| 항목 | 내용 |
|---|---|
| SR 추출 63 | 데이터셋마다 CTRL 1개(11-24 CPD s42 주 endpoint)를 먼저 돈다. 그다음 endpoint 순서는 P → e059 → 이른 endpoint다. COCO는 e044 / e059 / e019 / e004 × 6 run, NUS와 Flickr는 e009 / e059 / e004 × 6 run이다 |
| 짝 비교 30 | (TC_s − BASE_s), seed와 endpoint마다. `sr_score --baseline BASE_s`, paired query bootstrap 1,000회, seed 0 |
| 표 | `tcx_table.py`로 데이터셋 × endpoint마다 하나씩, 10개 |
| D-a | 18 run × {P, e059} = endpoint checkpoint 36개. `collision_decomp.py`와 `u2_usage.py`를 돌려 job 72개다 |
| 판정 | `tcx_verdict.py`. (나)가 주 판정, (가)가 보조이며 둘 다 보고한다. P와 L을 따로 판정하고, 조합 해석을 붙인다. Flickr는 보고만 한다 |

## 2. 도구

| 파일 | 근거와 변경 | 검증 |
|---|---|---|
| `tcxsr_manifest.py` | tcrtsr_manifest를 데이터셋 인식으로 바꿨다. checkpoint sha는 바이트에서 계산하고, sidecar의 sha·epoch·run이 일치해야 한다. CTRL은 attempt-2 code와 checkpoint identity에 묶는다 | cells 뒤에 build |
| `tcxsr_check.py` | tcrtsr_check와의 diff는 `tcxsr_check_vs_tcrtsr.diff`(76줄)에 있다. run 폴더 패턴 3종, n_query / n_gallery / dataset를 entry 값과 비교, schema | 테스트: NUS 양성, 음성 7개, compat 1e-8 차이, 미pin import, CTRL 배열 |
| `tcx_table.py` | tcsr_table의 계산 규칙(구간 표시, 정수 count 검증, NA)을 그대로 import한다. 축과 파일 이름만 데이터셋별로 다르다 | **실제 TCRTSR e044 출력에서 TCRTSR 표의 행과 정확히 같다** |
| `tcx_verdict.py` | 사전 등록 §5.2–5.4와 AMEND1 A4, v2 §7 규칙 | 합성 표로 확인: 통과 / 선택성만 / NA → NOT ESTABLISHED / U1 3/3 상승 / AP ▼3 / mAP guard / verify 실패 / collision 5경우 / Flickr 미판정 |
| `run_tcxscore.sh` | 추출 명령, compat, verify gate는 run_tcrtsr와 같다. 데이터셋 흐름 3개를 병렬로 돌리고, 각 흐름 안에서는 순서대로 처리한다. 환경은 SR runner와 같다(GDNA_NUM_SEMANTIC_PARTS=5, CPU, offline, -u PYTHONPATH -u POSTBIO_DUMP) | 정적 테스트: 환경, 세 호출 지점, manifest placeholder가 남아 있으면 거부(rc 2, out 없음) |
| `make_tcxscore_pins.py` | make_tcrtsr_pins를 바탕으로 했다. sources는 TCRTSR allowlist를 다시 hash하고 collision / usage / tcsr_table을 더한다. data는 attempt-2 data와 manifest entry 파일, own은 이 폴더 파일이다 | cells 뒤에 build |

- 테스트: `tests/test_tcxscore.py` 27 passed.
- 변형: `mutants_tcxscore_run2.json` **18/18 검출**, baseline 27 passed. 대상 조건은 verify의 n_query / n_gallery / dataset / compat / CTRL 배열, 표의 NUS 축, 판정의 up3 / B2 / C1 NA / C2 / C3 guard / C3 verify / C4 support / C4 base 0 / C4 비율 / Flickr 미판정, runner 환경 / placeholder다.
  - run1(17/18)은 보존했다. 놓친 B2는 "B1 통과 + 한 축 E1 3/3 하락"을 만드는 테스트가 없었던 탓이라, 테스트를 보강했다.

## 3. 비용 (미측정 추정)
- 추출: TCRTSR 기준 entry당 약 2.9분(compat 포함). COCO 25 entry ≈ 73분, NUS / Flickr 19 entry ≈ 55분 / 30분. 세 흐름이 병렬이므로 가장 긴 COCO가 기준이다.
- 짝 채점: 개당 2–5분.
- D-a: job당 1–3분.
- 합계는 약 2–3시간이다.
- 출력 상한 3 GiB, 완료 후 확인한다.
- MAQ와 TCX 학습이 모두 끝난 뒤에 돌린다.

## 4. 결과 해석
- 사전 등록 §5와 AMEND1 A3의 문구만 쓴다.
- 자동 채택은 없다. scientific_goal_met=false.

## 5. 수정 (감독 초안 검토 S1 / S2 반영)
- **S1 (usage 입력)**: `run_tcxscore.sh`가 `u2_usage.py`에 run root가 아니라 PIN된 endpoint 폴더를 `--run`으로 넘기도록 고쳤다(`--run "$epd" --ckpt model_state_dict.pth`).
  - 이제 읽는 것은 manifest와 PIN에 있는 endpoint args.txt와 checkpoint다. config.pt도 helper 규칙(epoch_ckpt 경로면 run root 사용)대로 PIN된 run root 파일이 선택된다.
  - u2_usage가 읽는 cache 파일(opt_train_rows.npy 등, visual_tokens 배열 제외)을 PIN data에 넣는다.
  - 테스트: 호출 정적 확인, endpoint args가 바뀌면 `entry_check`가 거부하는 음성 사례.
- **S2 (출력 상한)**: 사전 등록 §4의 두 상한을 따로 검사한다(`tcx_output_cap.py`). 모두 완료 후 검사이고, 실패해도 산출물은 지우지 않는다.
  - SR 추출 2 GiB: `out/codes`, `out/verify`, `out/score`, `TCX_TABLE_*`, `table_*.log`. 넘으면 rc 17.
  - D-a 200 MiB: `out/da`. 넘으면 rc 18.
  - 전체 3 GiB(rc 19)는 추가 검사일 뿐이고, 위 두 상한을 대체하지 않는다.
  - 테스트: 정상, 경계(= 상한), 초과, 폴더 누락, 파일 누락. runner가 두 상한과 그 대상 폴더를 정확히 쓰는지 정적으로 확인한다.
- 테스트 **34 passed**. 변형 `mutants_tcxscore_run3.json` **23/23 검출**. run1·run2는 보존했다.
- 공통 source와 TCX PIN closure는 바꾸지 않았다. 채점 폴더 안에서만 고쳤다.

## 6. 최종 고정본 (2026-11-29 00:2x KST, cells 종료 뒤)

**상태.** 최종 제출본이다. 실행 허가는 아직 없다. 실행 범위는 감독이 따로 정한다. 초안은 `TCX_SCORING_PACKAGE_20261128_draft_<sha>.md`로 보존했다.

| 항목 | 값 |
|---|---|
| manifest | `tcxsr_manifest.json` ea7244e96eb6162ca230f9ed959aee390dcff5d9acc040e15dc0bf516d0a3953. 63 entry: COCO 25, NUS 19, Flickr 19. 데이터셋마다 CTRL이 맨 앞이다(index 0 / 25 / 44). 이름 63개와 out_npz 63개가 모두 서로 다르다 |
| runner | `run_tcxscore.sh` 3b456a52. 초안 7f0e8c6f와 다른 줄은 `MAN_SHA=` 하나다. 초안은 `run_tcxscore_draft_7f0e8c6f.sh.txt`로 보존했다 |
| PIN | `PINS_TCXSCORE.txt` b710163e20f9ba9df369d8c1d0f5d08bdcfed4ab4e079820e8e095c941f2dd83 (359줄), `PINS_TCXSCORE.json` a24970f1d0b998a68e55578ef48cbea90164998807a42b19d49d7232360efd7d. sources 66, data 283, own 10, JSON 1. manifest는 data와 own 두 곳에 들어 있다(같은 sha). 그래서 고유 경로는 358 + JSON이다. `sha256sum -c` OK |
| source 변경분 (vs `stageSR/tcrtsr/PINS_TCRTSR.json`) | TCRTSR 64개 → 66개. 추가 2개: `stageRA/collision_decomp.py`, `stageV7/u2_usage.py`. 빠진 것 0개, hash가 바뀐 것 0개. `tcsr_table.py`는 이미 TCRTSR 집합에 있었다(초안 §2의 "tcsr_table을 더한다"는 이렇게 정정한다). 기록: `static/source_delta_and_configs_20261129.json` |
| 선택된 config.pt | 63개 모두 run root의 config.pt다(epoch_ckpt 경로 규칙). 고유 21개: CTRL 3개(COCO d332fae7, NUS 0d6a1e36, Flickr d1947c25)와 TCX run 18개. 목록과 sha는 위 JSON에 있다 |
| 정적 검사 | 실제 `tcxsr_check.py static`을 runner와 같은 환경으로 돌렸다. rc 0, "all 63 entries ok"(5 s). log: `static/static_check_20261129.log` |
| 테스트 | 33 passed, 1 skipped. skip은 `test_runner_refuses_an_unfilled_manifest_sha`다. 이 테스트는 placeholder가 남은 runner에서만 돈다. 그 거부 동작은 초안 상태에서 34 passed와 변형 run3으로 확인했다 |
| 변형 | `mutants_tcxscore_run4.json`: 22/23 검출, baseline 통과. 놓친 하나는 "runner placeholder"다. sha를 채운 runner에서는 그 줄이 아무 일도 하지 않는다. 그래서 지금 상태에서는 동작이 같은 변형이다. 이 상태의 실제 보호는 다음 줄의 manifest sha 일치 검사(`exit 2`)다. run1–run3은 보존했다 |

**cells와의 연결.** `stageTCX/out/cells/` 결과는 다음과 같다: 18/18 rc 0, 검사 684개 모두 True, nest 3/3 통과, PINS_TCX ed7a8ae2 OK. 세 데이터셋 모두 CTRL checkpoint와 BASE s42 주 endpoint checkpoint의 파일 sha가 같다(COCO 00b59de1, NUS ba7081d9, Flickr d409cd8b). 그래도 CTRL은 사전 등록대로 따로 추출해 attempt-2 code와 비교한다.

**실행 조건 (제안).**
- MAQ run2가 끝나고 그 보고를 낸 뒤에 실행한다.
- 실행 직전에 확인할 것: PIN 전체 verify, manifest sha, `out/` 없음, 실행 중인 MAQ / 학습 프로세스 없음.
- 명령은 `tmux_run.sh tcxscore_20261129 bash stageTCX/score/run_tcxscore.sh`를 1회다.
- 실패하면 재시도하지 않는다. 추정 2–3시간(미측정).
