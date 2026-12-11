# T2CT 채점 패키지 — CTRL + G-reuse bridge + SR 추출 126 + 짝 채점·near 60 + 표 20 + D-a 144 + 판정 2 (2026-11-30 05:59:42 KST, 제출, 실행 전)

**요청.** 이 패키지에 대한 감독 검토와 **채점 1회**(CPU, 학습 없음)에 대한 소진형 허가를 요청한다.
- 실행 조건
  - CUR-T2 9와 CPD-T2 9가 모두 끝나 각 T2_OK가 9 PASS일 것
  - manifest·PIN이 그 뒤에 만들어져 이 문서의 값과 같을 것
- 범위 밖
  - 학습, 다른 seed·endpoint, 재추출 재시도
  - official·sealed test
  - 성능을 보고 고르는 것, 자동 채택
  - 두 family(CURRENT, CPD) 합산
- 이 패키지를 준비하며 실행한 것
  - 학습·추출은 하지 않았다.
  - 두 T2 run이 끝난 뒤(CUR-T2 T2_OK 66f61b83, CPD-T2 T2_OK 32771b08, 각 9 PASS) manifest를 한 번 만들었다(05:51:49–05:52:00, rc 0, CPU, checkpoint·sidecar·args·config를 bytes에서 hash). 이어서 runner에 MAN_SHA를 채우고 PIN을 만들었다(05:53:52–05:54:00, rc 0).
  - 이미 있는 TCX 채점 출력(코드, 점수, 표, 판정)은 읽기만 했다. 새 도구가 TCX 결과를 그대로 재현하는지 보는 회귀 시험과, near 도구의 양성 대조(NUS e009 seed 42–44 코드, 출력은 tmp)에만 썼다.
  - 그 near 값은 읽거나 보고하지 않았다.
  - TCX의 (나′) 판정은 만들지 않았다. 새 과학 결과가 되기 때문이다.

**근거**
- PREREGISTRATION_T2CT 74d5679a
  - §3 G-reuse: 재사용 기준군(TCX BASE)을 새 top1 추출기로 같은 모집단에서 다시 채점한다. TCX 고정 출력과 DNA가 같아야 하고, 실패하면 그 비교를 멈춘다. 새 baseline 학습은 없다.
  - §4 채점: SR attempt-2 모집단. CTRL(CURRENT s42·CPD s42의 P)은 attempt-2와 비트 동일해야 한다. 짝 비교는 CUR-T2 − CUR-B, CPD-T2 − CPD-B이고, 같은 seed·endpoint끼리다.
  - §5 판정: (나) / (가) / (나′). COCO·NUS는 판정, Flickr는 보고만 한다. P와 L은 따로 판정한다.
- AMEND1 05b334da
- TCX 채점 패키지와 그 도구: manifest ea7244e9, runner, check, table, verdict, cap

## 1. 무엇을 하는가 (manifest `t2sr_manifest.json` d6fd0d8872a6ff6bc190b46770f3763a889b59f9edaa098ad64c733d89dcced5, 126 entry)
| 묶음 | entry | 기준과 gate |
|---|---|---|
| CTRL | 데이터셋마다 CTRLCUR_s42_eP(옛 CURRENT s42 run = G-nest 기준), CTRLCPD_s42_eP(11-24 CPD s42) → 6개 | 배열이 attempt-2 code와 비트 동일, legacy mAP@R ≤ 1e-9 (gate) |
| CUR-B | 9 run × endpoint(COCO e044 / e059 / e019 / e004, NUS·Flickr e009 / e059 / e004) → 30개 | 새 run. args `codon_input_mix` = top1. P에서는 attempt-2 CURRENT s42–44 code와의 일치를 **보고만** 한다(G-nest가 eP tensor 비트 동일을 확인함; gate 아님) |
| CUR-T2 | 같은 30개 | 새 run. args `codon_input_mix` = top2_weighted. 추출기는 args의 flag로 혼합 forward를 만든다(gate 1 G-mech에서 확인) |
| CPD-B = TCX BASE | 30개 | **G-reuse bridge (gate):** 새 추출의 배열이 TCX 채점의 같은 run·endpoint code(G-reuse manifest 18f533c4에 sha 기록)와 비트 동일하고, legacy가 그 sidecar와 같아야 한다. 실패하면 그 stream이 멈추고 CPD 판정은 없다(아래 §3) |
| CPD-T2 | 30개 | 새 run. args `codon_input_mix` = top2_weighted |

- 모집단: SR attempt-2(COCO 1000/9000, NUS 1050/9450, Flickr 500/4500, Flickr provisional)
- endpoint: P = COCO e044 / NUS·Flickr e009, L = e059, 서술용 COCO e019·e004, NUS·Flickr e004. best epoch 선택은 없다.
- 짝 채점: endpoint마다 family별 3쌍(CURT2_s vs CURB_s, CPDT2_s vs CPDB_s) = 60쌍. `sr_score.py --baseline`은 TCX와 같은 명령이다.
- near: 쌍마다 `t2_near.py` = 60개(§2)
- 표: family × 데이터셋 × endpoint = 20개
- D-a: P와 e059에서 run 12개 × 2 도구(collision_decomp, u2_usage) × 3 데이터셋 = 144 job. C4 충돌 기준에 쓴다.
- 판정: `t2_verdict.py`를 family마다 한 번(CUR, CPD)
- 두 family는 채점·표·판정을 공유하지 않는다.

## 2. 도구 (`stageT2CT/score/`)
| 파일 | sha256(앞 8자) | 내용 |
|---|---|---|
| t2sr_manifest.py | 0d247925 | TCX manifest builder와 같은 entry 기록·identity 규칙. checkpoint sha는 파일 bytes에서 계산하고 runtime sidecar와 같아야 한다. entry마다 args의 `codon_input_mix` 기대값을 확인한다. CPDB code는 G-reuse manifest 기록 sha와 같아야 한다. **두 T2 run이 끝난 뒤에만** 만든다 |
| t2sr_check.py | 97abdfa0 | tcxsr_check.py 복사본에 변경 4개(diff `t2sr_check_vs_tcxsr.diff` 5fb57a0c, 92줄): schema 이름; stored_code_gate(CPDB)를 CTRL과 같은 방식으로 identity 검사·pin·gate; entry·static의 mix 규칙; CUR-B P의 보고 전용 비교 |
| t2_near.py | 3b356dc6 | 새 도구. own-slot 최종 BIOG 3-nt Hamming ≤ 1의 near 쌍 수를 T2C scorer의 `pair_counts`(그대로 import)와 SR 모집단·mask(sr_axes, sr_score 그대로)로 센다. **gate:** 두 arm·모든 own 축에서 다시 센 exact 수가 sr_score가 저장한 support와 같아야 한다(양성 대조), 입력 code 파일 = sr_score 기록(경로·sha), sr_score 모집단 검사 통과 |
| t2_table.py | 9b963ecb | tcx_table.py에서 arm 이름을 parameter로 바꿨다(diff 48dcf8ba, 177줄).<br>· 감독 68 T2S-TABLE-ARMS: CI 행·셀은 공용 tcsr_table.ci_row / ci_cell 대신 arm 이름을 읽는 복사본을 쓴다(같은 ci_mark 규칙, tcsr_table은 그대로). 표 머리글에도 실제 arm 이름을 쓴다.<br>· T2S-REPORT-FAMILY: verify 기록은 자기 family·데이터셋·endpoint·seed와 P의 자기 CTRL만 모은다. 기대한 기록이 없으면 거부한다.<br>· T2S-REPORT-OWNOTHER: own − other 행 O를 더했다(§2b).<br>· near 행 N도 있다 |
| t2_verdict.py | 8fe0900a | tcx_verdict.py에서 arm 이름·표 prefix를 parameter로 바꾸고 (나′) 항목 B1′/B2′/C1′을 더했다(diff 83ea99ad, 83줄). `--require_near`이면 N 행이 없을 때 거부한다 |
| run_t2score.sh | d3710799(MAN_SHA 채움) | §3. 표 호출에 `--ctrl CTRL<family> --own_other`를 쓴다. 채우기 전 fb693a57과의 차이는 31행 `MAN_SHA=` 한 줄뿐이다(mutant·test는 fb693a57에서 돌렸다) |
| make_t2score_pins.py | e7f1d6f8 | TCX 규칙 그대로(JSON 다음 TXT). 추출 import 허용 목록(PINS_TCRTSR sources)을 지금 다시 hash한다.<br>· 감독 68 T2S-APPLIED-SHA: POST_APPLY(bytes 고정 ad63f3eb)를 canonical 경로 → **승인 sha**로 읽는다. 바뀐 파일이 그 집합 밖이거나, 집합 안 파일의 현재 bytes가 승인 sha와 다르면 PIN을 발행하지 않는다.<br>· 실제 파일에서는 문제 0이다: 바뀐 것은 config.py, model_siglip2.py, train_siglip2.py뿐이고 셋 다 승인 sha와 같다 |
| tcx_output_cap.py | (stageTCX, 수정 없음) | 출력 cap |

## 2b. own − other 우위 (사전 등록 §4의 보고 항목; T2 결과를 보기 전에 정의 고정, 감독 68 T2S-REPORT-OWNOTHER)
- 출처: 짝 sr_score 실행이 이미 쓰는 `<score>_perquery.npz`다. key는 `<arm>_s<seed>::B/slot<k>/<axis>/ap`이고, sr_score.py:209(B층 per-query AP)와 :286–288(perquery 저장)이 만든다. 그 B층 slot code `q_slot`은 최종 BIOG `q_dna`를 다시 나눈 것과 같다(확인함).
- 정의: query마다 own = 그 축의 own slot B층 AP@R이다.
  - other = 나머지 local slot 셋의 AP 평균이다(slot 1–4에서 own 제외, global slot 0 제외).
  - 셋 중 하나라도 정의되지 않은 query는 뺀다.
  - 우위 = own − other이다. T2C scorer의 정의와 같다.
- 비교: T2 − base, paired query bootstrap(sr_metrics.paired_bootstrap, 1000회, seed 0, 보정 전)이다. 표의 ▲ / ○ / ▼ 규칙은 다른 CI 행과 같다.
- 위치: 표의 O 행이다. 서술용이고 판정 항목이 아니다(C2는 기존 own AP mark 그대로).

## 3. runner (`run_t2score.sh`)
- preflight: PIN 전체 → manifest sha → out 없음 → `t2sr_check.py static`(126 entry 전부, 하나라도 어긋나면 추출 0개, rc 5)
- stream 6개를 병렬로 돈다(데이터셋 × family). 각 stream 안에서는 순서대로 간다.
  1. endpoint마다 자기 CTRL(P에서만)과 자기 6 entry를 처리한다: identity 검사 → 추출 → compat → verify gate
  2. 짝 채점 3개 → near 3개 → 표 1개
  3. 끝나면 자기 run 6개의 D-a를 P와 e059에서 돈다.
- 추출·compat·verify·채점·D-a 명령은 TCX와 같은 줄이다(timeout, env, thread 8).
- **family별 판정.** 사전 등록 §3("bridge가 실패하면 그 비교를 멈춘다")을 따른다.
  - family의 판정은 그 family의 stream 3개가 모두 끝났을 때만 만든다.
  - 예: CPD stream 하나가 실패하면 CPD 판정은 없고 NOT ESTABLISHED다. CUR 판정은 그대로 만들어진다.
  - 실패한 stream이 하나라도 있으면 끝에 rc 20이다.
  - (TCX runner는 stream 하나가 실패하면 판정을 전부 만들지 않았다. 이번 변경 전 runner는 `run_t2score_pre_family_guard.sh.txt`로 보존했다.)
- 사후 처리: PIN 재검사, cap(TCX 값 그대로)
  - SR 2 GiB: codes / verify / score / near / 표
  - D-a 200 MiB
  - 전체 3 GiB
  - 실측: TCX 63 추출에서 246 MB, D-a 0.5 MB
- rc
  - 0 ok, 2 setup, 3 pins, 4 출력 존재, 5 identity
  - 10 추출, 11 compat, 12 verify·사후 PIN, 13 채점, 14 표, 15 D-a, 16 판정
  - 17 / 18 / 19 cap, 20 stream 실패, 21 near
- 환경: `CUDA_VISIBLE_DEVICES=` (CPU), `GDNA_NUM_SEMANTIC_PARTS=5`, HF offline, `-u PYTHONPATH -u POSTBIO_DUMP`
- 명령(제안): `GDNA_TMUX_STATE_DIR=…/stageV8/r7_checks/tmux bash …/stageT2CT/tmux_local_run.sh t2score_20261130 timeout --kill-after=120 21600 bash …/stageT2CT/score/run_t2score.sh`

## 4. 시간·공간 추정 (측정 아님)
- 근거: TCX 채점에서 stream 하나(데이터셋당 25 / 19 / 19 추출 + 채점 + D-a 24)가 COCO 95분, NUS 64분, Flickr 33분 걸렸다.
- T2의 stream 하나도 같은 규모다. COCO family stream은 CTRL 1 + 4 endpoint × 6 = 25 추출이다. near는 쌍마다 약 3 s다(NUS 실측).
- stream 6개를 동시에 돌리면 thread는 48개다(서버 128 core, 사용 가능 메모리 221 GB).
- 예상 wall은 약 1.6–1.8 h이고, 상한은 바깥 timeout 21600 s다.
- 출력 예상은 약 0.5 GB다.

## 5. 검증 (CPU, 실데이터 forward 없음)
| 검증 | 결과 | 기록 |
|---|---|---|
| test `tests/test_t2score.py` 2b2743f8 | **53 passed**(31 s, runner fb693a57). MAN_SHA를 채운 뒤 다시 돌려 **52 passed, 1 skipped**(21.5 s). skip은 '미기입 placeholder면 rc 2' test이고, 채운 뒤에는 설계대로 건너뛴다 | 수정 전 test 054dec07은 `pre_68_review/`에 있다 |
| ↳ 실제 TCX 회귀 | t2_table(TC/BASE, `--ctrl CTRL`)이 **TCX 표 10개의 rows·verify를 그대로 재현한다.** t2_verdict(TC/BASE, near 없음)가 **TCX_VERDICT의 항목·통과·축별 값·충돌·mAP·Flickr 보고·P/L 조합을 그대로 재현한다** | |
| ↳ near 실제 양성 대조 | NUS e009 s42 TC vs BASE: gate 8개 모두 true. near tp ≥ exact tp, share 수 같음. test 안에서 near·exact tp를 numpy로 따로 다시 세어 같음을 확인했고, Hamming ≤ 2와는 다르다 | |
| ↳ near 음성 | 저장 support를 1 바꾸면 그 항목 하나만 실패한다. 다른 seed의 점수 파일 → 입력 identity 실패 | |
| ↳ 표 near 행 | seed 3개 near 기록으로 N 행 2축 × 3. P 행은 TCX와 그대로다. near 기록 pass false나 다른 점수 sha → 표 거부 | |
| ↳ 판정 합성 | (나′) 통과와 문구; near만 통과("근접 공유 조건 충족, 정확 공유 개선 조건 미충족"); B2′ down3 / NA, C1′ up3 / NA, B1′의 절반 규칙; C3 실패 시 (나′) 실패; N 행이 없으면 지정 메시지로 거부; family 파일만 읽음 | |
| ↳ check 합성 | stored kind 2종의 gate(배열 같음·다름·없음, legacy 차이); 보고 전용 비교는 gate가 아님; mix 규칙(top2, top1, key 없음, 기대값 누락); stored·보고 code 변경 거부; 알 수 없는 kind 거부(보고 비교가 있어도); static에서 stored·보고 code pin 요구 | |
| ↳ manifest 합성 tree | 126 entry(50/38/38), 데이터셋마다 CTRL 둘이 먼저, arm별 기준 종류·mix 기대값, P의 보고 비교, 이름·출력 유일. 음성: T2 args top1, TCX code 변경, G-reuse sha 불일치 | |
| ↳ runner | env와 모델 호출 timeout, stream 6개와 family arm, 판정 2개(--require_near), cap 3개, MAN_SHA 미기입이면 rc 2, family별 판정 guard(runner의 실제 사후 블록을 stub으로 실행: CPD stream 실패 → CUR 판정만, src 20), 끝의 rc 20 줄 순서 | |
| ↳ 감독 68: 실제 family 이름으로 끝까지 | 실제 TCX NUS e009 점수·perquery·verify를 CURT2/CURB, CPDT2/CPDB로 이름만 바꾼 복사본을 썼다. 다른 family의 verify 파일을 같은 폴더에 섞어 넣었다.<br>· t2_near를 같은 이름으로 실행했다.<br>· t2_table을 `--ctrl --near_dir --own_other`로 실행했다.<br>결과: A·B·P 행이 TCX 행에서 이름만 바뀐 것과 같다. verify는 자기 family 7개뿐이다. N·O 행이 있다. 머리글에 실제 arm 이름이 있고 "TC / BASE"는 없다. 두 family 모두 확인했다 | |
| ↳ 감독 68: red | 수정 전 t2_table(7b067e41)의 build를 이름 바꾼 실제 tree에 직접 부르면 `KeyError 'bootstrap_vs_BASE_s42'`(지적 그대로)가 난다 | `pre_68_review/red_new_tests_on_t2_table_7b067e41_20261130.txt` ac65129f |
| ↳ 감독 68: own − other | 실제 perquery에서 test 안의 numpy로 다시 계산했다: n, 평균, 차이가 같다. 정의되지 않은 slot이 있는 query는 빠진다(합성) | |
| ↳ 감독 68: verify·승인 sha | 기대한 verify 기록이 없으면 표를 거부한다. 승인 sha: 실제 파일 양성(문제 0); 같은 허용 경로의 다른 bytes → "approved sha와 다름"; 승인 집합 밖의 변경 → "not in the applied set"; builder가 발행 전에 POST_APPLY bytes와 승인 sha를 확인한다(순서 정적 검사) | |
| ↳ 감독 68: 집중 mutant | 고친 세 경로만 대상으로 11/11(rc 0, 253 s). 표의 CI 행·renderer·머리글·verify 수집·CTRL 기대·누락 허용, own − other의 slot 0 포함·정의되지 않은 query 유지, 승인 sha 비교·미승인 변경·POST_APPLY bytes. 이 실행 전에 builder 목록을 마저 고치려고 처음 띄운 실행을 baseline에서 멈췄다(mutant 미실행, `pre_68_review/stopped_*`). 앞선 run 1(22/25), run 2(27/27)는 다시 돌리지 않았다 | `mutants_t2score_fix68_20261130.json` 03b4aeb9, `run_t2score_fix_mutants.py` 8c390b19 |
| 개발 중 발견·수정 | (1) 파생 check에서 보고 전용 블록이 원래 `elif`(알 수 없는 kind 거부)를 가로채, stored kind를 잘못 거부하고 알 수 없는 kind를 놓칠 수 있었다. test가 찾았고 고쳤으며 회귀 test를 더했다. (2) runner가 stream 하나만 실패해도 두 family 판정을 모두 막았다. family별 guard로 고쳤다 | `run_t2score_pre_family_guard.sh.txt` |
| mutation run 1 | **22/25.** 미검출 3개는 test 공백이었다: near 임계값을 고정하는 test 없음, (나′)의 C2–C4 의존 test 없음, require_near test가 다른 KeyError에도 통과. 기록은 보존했다 | `mutants_t2score_run1.json` 9421be2e, `run_t2score_mutants_run1.py.txt` |
| mutation run 2 | 위 공백을 test로 닫고 runner mutant 2개를 더해 **27/27**(rc 0, 527 s). 처음 띄운 run 2는 내가 baseline 도중 멈췄다(mutant는 돌지 않음; exit-20 정적 test를 먼저 넣으려고). 그 기록은 `stopped_*`로 보존했다 | `mutants_t2score_run2.json` cef50b65, tmux `t2score_mutants_run2_20261130` |
| manifest 구조(실제 파일) | 126 entry = COCO 50 / NUS 38 / Flickr 38. arm별 COCO 12, NUS·Flickr 9, CTRL 데이터셋당 2. 기준 종류: attempt2_code_gate 6, stored_code_gate 30(CPDB 전부), new_run 90. mix 기대값: CURB top1 30, CURT2·CPDT2 top2_weighted 각 30, CPDB·CTRL null 36(flag 이전 run이라 key 없음). 보고 전용 비교 9개(CURB, 데이터셋마다 P). 이름·출력 경로 126개 모두 유일, 출력은 아직 없다. checkpoint 126개 모두 있다(55.5 MiB). entry 8개는 checkpoint·runtime·args sha를 따로 다시 계산해 같았다 | |
| 정적 identity(실제 manifest) | **126/126 ok, rc 0**(`t2sr_check.py static`, MAN_SHA d6fd0d88, PINS_T2SCORE). 추출은 하지 않았다 | `static_t2sr_20261130.log` 94378cab |
| 의존 결속: 추출 | 추출이 읽은 파일은 entry마다 sidecar에 기록되고 verify gate가 PIN과 비교한다. 현재 tree의 실제 산출물로 미리 확인했다: gate 1 G-mech 추출 sidecar(적용 tree, top2_weighted)의 imported 31개가 모두 PIN sources에 같은 sha로 있다(미pin 0). 이 추출은 `evaluation_siglip2.py`·`regen_viz_routing.py`를 main tree에서 읽고, PIN도 그 파일을 갖고 있다 | `closure/CLOSURE_NOTE_20261130.md` 21acf52d |
| 의존 결속: 나머지 도구 | runner가 띄우는 도구 9개(t2sr_check, sr_score -I 유무 둘, t2_near, t2_table, t2_verdict, collision_decomp, u2_usage, cap)를 runner와 같은 flag·cwd·env로 module import만 했다(main 실행·모델 생성·데이터 읽기 없음). project 파일 38개가 모두 같은 sha로 pin돼 있다 → PASS. 음성 대조: PIN 사본에서 tcsr_table 한 줄을 빼면 그 파일에서만 실패한다(rc 1). 함수 안 import는 AST로 찾아 파일로 풀었다. 4개는 PIN 밖이지만 이번 채점 경로에서 닿지 않는다: clip_suffix_identity(`--clip_vision_suffix`에서만, 모든 run에서 False 또는 key 없음), p0_protocol·seal_phase3_inputs(학습 함수 안; collision_decomp는 TR.get_transform만 씀), heldout_codon_decoding(slot_role_probe.main 안; 호출하지 않음) | `closure/t2score_tool_closure.py` d5dfdb5d, `closure/T2SCORE_TOOL_CLOSURE_20261130.json` 279d0c16 |
| PIN | `PINS_T2SCORE.txt` 26da4a29c403b5a48fc9ecd4ff649ce3649bda669b390d97993c973675360661(666줄 = source 68 + data 566 + own 32 + JSON 1), `PINS_T2SCORE.json` f89d11c0326d75c05a6bd171f9046d9e71059de6ea402b3abc051c2ed89c38e9. 전체 verify rc 0. PINS_TCRTSR 뒤 바뀐 source는 config.py, model_siglip2.py, train_siglip2.py 셋뿐이고 셋 다 POST_APPLY 승인 sha와 같다. data에는 126 entry의 checkpoint·runtime·args·config, CTRL attempt-2 code·sidecar, CPDB의 TCX code·sidecar, 보고 비교 code, G-reuse manifest, D-a cache 파일, manifest가 들어 있다 | |
| 정리 | score/와 tests/의 `__pycache__`(03:40–03:42 개발 import와 05:56 결속 확인이 쓴 byte code, PIN 밖)를 지웠다. 지운 뒤 PIN verify rc 0 | |

## 6. 결과 해석 범위 (미리 고정)
- 판정은 사전 등록 §5 그대로다. family마다 P와 L을 따로 판정하고, COCO·NUS 둘 다 통과해야 통과다. Flickr는 보고만 한다.
- own − other 우위(§2b)는 표에만 싣는 서술 항목이다. 판정을 바꾸지 않는다.
- 문구: §5 A3/S3. (나′) 통과·(나) 실패이면 "근접 공유 조건 충족, 정확 공유 개선 조건 미충족"이고 실패한 조건을 함께 쓴다.
- 결과를 본 뒤 판정을 고르지 않는다. 자동 채택은 없고, 기본값 변경은 사용자가 정한다. scientific_goal_met=false
- CTRL이나 bridge가 실패하면 그 family는 NOT ESTABLISHED다. 재시도, 대체 baseline, 추가 학습은 없다.

## 7. 지금 읽어도 되는 준비 자료 / 실행이 필요한 것
- 읽기만(준비에 썼음)
  - G-reuse manifest, TCX 채점 출력, SR attempt-2 code·sidecar, 모집단 파일
  - 두 T2 run의 기술 기록(T2_OK, gate)
  - gate 1 G-mech 추출 sidecar(import 결속 확인에만)
- 실행이 필요한 것(이 허가 하나)
  - 추출 126(CTRL 6, bridge 30 포함), 채점 60, near 60, 표 20, D-a 144, 판정 2
