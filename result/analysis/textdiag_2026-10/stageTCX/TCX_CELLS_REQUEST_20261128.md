# TCX cells 요청 v1 (2026-11-28 21:0x KST, 텍스트 경로 owner) — 18 cell 1회 실행, 감독 기술 확인 요청

**요청 범위.** 학습 18 cell을 1회 돈다. 학습 뒤 check-cells와 nest gate 3개를 돌린다.
- SR / D-a 채점은 별도 패키지로 요청한다.
- MAQ는 따로 제출해 두었다(`stageMAQ/MAQ_PACKAGE_20261128.md`).

## 1. smoke 결과 (MODI 2026-11-28 "TCX smoke" 항목)

**실행.** tmux `tcx_smoke_20261128`, 20:45:30–20:53:12 KST(462 s).
- status rc 0, `[tcx] smoke ok`, `TMUX_RUN_RC=0`.
- 실행 전후 PIN 38e83d07이 같았다.

**결과.**
- 두 cell 모두 rc 0이다: tau 295 s(GPU 0), nest 423 s(GPU 1).
- run 검사 58/58 PASS.
- tau 증거 9/9: e004 CPU replay, optimizer step 전.
- nest gate 9/9: 11-24 CPD Flickr s42와 epoch 0–9가 비트 단위로 같다.
- guard 10,800 s.
- 11-24 이후 새로 생긴 key 6개(BB / D-b)는 모두 꺼진 기본값이다.

**증거 manifest.** `out/smoke_evidence_manifest.json` = **ab3b6fee**(33개 파일).
- 포함: smoke_ok / tau / nest 기록, harness record, 각 log, cells.txt, times, PINS_at_smoke와 그 sha, tmux log와 status, 두 smoke run의 args / log / 모든 checkpoint와 sidecar.

## 2. smoke 이후 변경 (v3) — launcher 집합과 새 파일만

| 파일 | 변경 | sha |
|---|---|---|
| `run_tcx.sh` | cells 분기에서 smoke gate 다음에 `smoke_evidence.py verify … --sha ab3b6fee…`를 추가했다(4줄). smoke 분기는 바꾸지 않았다. v1은 `run_tcx_v1_35a494b3.sh.txt`로 보존했다 | (아래 §6) |
| `smoke_evidence.py` | 새 파일: build / verify | cf189286 |
| `make_tcx_pins.sh` | own 목록에 smoke_evidence.py를 넣었다 | (§6) |
| `tests/test_tcx.py` | 증거 manifest의 build·verify 양성 1, 음성 3 | (§6) |
| `run_tcx_mutants.py` | 변형 2개 추가(manifest sha 검사, 파일 hash 검사) | (§6) |

- smoke 시점 PIN의 나머지 항목(source, data, 명령 20개, check / gate / nest / gen, 사전 등록과 AMEND1)은 바뀌지 않았다.
- PIN v3 = **1eb7533a**.
- 보존한 것:
  - smoke 시점 v2: `PINS_TCX_v2_38e83d07.txt`, 같은 내용이 `out/smoke/PINS_at_smoke.txt`에도 있다.
  - 쓰지 않은 중간본: `PINS_TCX_v3pre_25d8c484_unused.txt`(변형 스크립트 수정 전).

**실제 기록을 읽기만 하고 미리 검증한 것 (실행 전, 출력은 scratch에만).**
- `smoke_gate_tcx.py`를 실제 smoke 출력과 PIN v3로 돌렸다: G1–G4 **17/17 PASS**, rc 0.
- `smoke_evidence.py verify`: 33개 파일 OK.
- 테스트 46 passed(PIN v3 상태에서 실행). 이 중 runner 거부 테스트 5개는 `out/cells`를 만들지 않음을 확인한다.
- 변형 run 5는 §6에 적는다.

## 3. 실행 내용 (`run_tcx.sh cells "0 1 2 3 4 5"`, 1회)

**사전 확인.** 아래 중 하나라도 실패하면 cell은 하나도 시작하지 않는다.
- `out/cells`가 없어야 한다.
- PIN v3, 생성기 check, `/home` ≥ 20 GB.
- GPU index 6개가 실제 index이고 서로 다르다.
- smoke gate G1–G4를 다시 계산해 통과한다.
- 증거 manifest(ab3b6fee)가 같다.
- guard 10,800 s가 정상 범위 안이다.
- tag 18개의 run dir가 없다.
- GPU 6장이 비어 있다.

**학습.**
- queue 6개를 병렬로 돈다. queue i는 (arm, seed) 하나를 맡아 GPU i에서 COCO → NUS → Flickr 순서로 돈다.
- 배치는 GPU 0 = XB s42, 1 = XT s42, 2 = XB s43, 3 = XT s43, 4 = XB s44, 5 = XT s44.
- cell마다 timeout 10,800 s, kill-after 60 s다. queue는 첫 실패에서 멈춘다.

**학습 뒤.**
- `check_tcx.py cells`: 36개 run별 검사와 arm 쌍별 args 차이(flag 하나만 다름).
- nest gate 3개: 데이터셋별 base s42를 11-24 CPD s42와 주 endpoint(COCO e044, NUS·Flickr e009)까지 비교한다.
- 그다음 사후 PIN을 확인한다.
- nest gate가 하나라도 실패하면 rc 15로 끝나고, TC를 읽지 않는다.

**rc.** smoke 요청과 같다. 8 = smoke gate 또는 증거 불일치, 10 = cell 실패, 11 = 검사, 12 = 사후 pin, 15 = nest.

**명령.** `GDNA_TMUX_STATE_DIR=<stageV8/r7_checks/tmux> tmux_run.sh tcx_cells_20261128 bash <stageTCX>/run_tcx.sh cells "0 1 2 3 4 5"`
- 착수 직전에 `nvidia-smi`로 확인한다. 21:0x에 6장 모두 유휴였다.

**실패하면.** 보존하고 멈춘다. 재시도하지 않는다. 이미 병렬로 시작한 queue를 즉시 kill하는 구조는 아니다. 실패한 queue만 멈추고, 나머지 queue는 끝까지 돈다.

## 4. 비용 (미측정 추정)
- epoch당 시간: COCO 약 59 s(smoke 295 s / 5 epoch, 시작 비용 포함), Flickr 약 28 s(423 s / 15), NUS 약 57 s(11-24 기록).
- queue 하나: 60 × (59 + 57 + 28) s ≈ **2.4시간**. GPU-시간은 약 14.
- 저장: checkpoint 1개 58 MB × (epoch 12 + root + best) + 기타 ≈ run당 0.9 GB. 18 run이면 약 **16 GB**이고, 여유는 136 GB다.
- 예정 update 수(설정값, 실측 아님): e059까지 COCO 8,400 / NUS 8,820 / Flickr 4,200.

## 5. 아직 검증하지 않은 경로
- cells 분기의 queue 실행 자체: 이번이 첫 실제 실행이다. 학습 뒤 검사(check_tcx cells, nest gate)는 테스트됐다.
- NUS·COCO의 stop-59 nest: 학습 뒤 nest gate가 확인한다.

## 6. 최종 수치와 정정 (2026-11-28 21:2x, 감독 'cells v3 / MAQ v1 기술 검토' 반영)

**정정 — §2의 "PIN v3로 17/17 PASS"는 최종본 기록이 아니었다.**
- 그 재생은 변형 스크립트를 고치기 전 PIN(25d8c484)으로 돌린 것이다.
- 그 뒤 `run_tcx_mutants.py`를 고쳤다(21100cc1 → 03e1ff9b). 이 파일은 smoke 시점 PIN에 있고 launcher 예외 집합에는 없다. 그래서 PIN 1eb7533a에서는 G4가 반드시 실패한다. 감독 지적이 맞다.

**수정 (가장 좁은 방식).**
- `run_tcx_mutants.py`를 smoke 시점 바이트로 되돌렸다. 추가한 두 줄만 빼서 되돌렸고, sha가 smoke 시점 PIN의 값 **21100cc1…와 정확히 같음**을 확인했다.
- 새 driver는 `run_tcx_mutants_v3.py`(**03e1ff9b**)로 따로 보존하고, 새 PIN 항목으로 넣었다.
- smoke에 묶인 gate, core, 증거 파일은 바꾸지 않았다. PIN 항목을 지워서 통과시키지도 않았다.

**최종 PIN v3 = ed7a8ae2** (206항목, `sha256sum -c` OK).
- 보존한 중간본(쓰지 않음):
  - `PINS_TCX_v3pre_25d8c484_unused.txt`
  - `PINS_TCX_v3pre2_1eb7533a_unused_G4_would_fail.txt`

**최종 PIN으로 다시 확인한 것** (검증만 함, 학습 없음).
- `smoke_gate_tcx.py`를 실제 smoke 출력에 돌렸다: **17/17 PASS, rc 0**. 기록은 `static/cells_gate_replay_20261128_211544.json`(90355c6a)과 `.log`다.
- `smoke_evidence.py verify`: **33개 파일 OK**(`…_evidence.log`).
- 테스트 **46 passed**(최종 PIN 상태).
- 변형 `mutants_tcx_run5.json`(e7b79086): **28/28 검출**, baseline 41 passed / 5 deselected.
  - 이 묶음을 돌린 driver 바이트는 03e1ff9b로, 지금의 `run_tcx_mutants_v3.py`와 같다. smoke 증거용 변형 2개가 포함돼 있다.

**최종 파일 sha.**

| 파일 | sha |
|---|---|
| run_tcx.sh (v3, cells 분기에 증거 확인 추가) | f1f11276 |
| make_tcx_pins.sh | 1692e933 |
| smoke_evidence.py | cf189286 |
| tests/test_tcx.py | cfb90663 |
| run_tcx_mutants.py (smoke 시점으로 복원) | 21100cc1 |
| run_tcx_mutants_v3.py (새 driver) | 03e1ff9b |
| 증거 manifest out/smoke_evidence_manifest.json | ab3b6fee |

- cells 완료의 기준은 전체 rc 0과 nest gate 3개 통과다.
