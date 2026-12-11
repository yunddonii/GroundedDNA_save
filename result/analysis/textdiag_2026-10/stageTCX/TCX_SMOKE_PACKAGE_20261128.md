# TCX smoke 패키지 v1 (2026-11-28, 텍스트 경로 owner) — 감독 기술 확인 요청

**범위.** 사용자 지시는 11-28 19:2x KST다. 내용은 제안서 v2.1 1순위 TCX와 긴 길이 확인이다. 감독 v13 검토 aab2be64 / 0c761f6b를 반영했다.

**요청은 smoke 1회뿐이다.**
- cells 18개, SR / D-a 채점은 이번 요청에 들어 있지 않다.
- cells는 smoke 결과를 보고한 뒤 따로 요청한다.
- 채점은 학습이 끝난 뒤 별도 패키지로 요청한다.

**지금까지 실행한 것.**
- 학습, 추출, 채점은 하나도 실행하지 않았다.
- 실제 기록을 읽기만 한 검사(아래 §4)와 복사본 위의 테스트·변형 검사만 했다.

## 1. 고정본 (sha256 앞 8자리)

| 파일 | sha |
|---|---|
| `stageTCX/PREREGISTRATION_TCX.md` (판정·endpoint·채점 범위) | 3087b76d |
| `stageTCX/gen_tcx.py` (명령 생성기) | 7edb7251 |
| `stageTCX/check_tcx.py` (run 검사) | 6c59b5a2 |
| `stageTCX/nest_gate.py` (재현 / nest gate) | 75cc95f7 |
| `stageTCX/smoke_gate_tcx.py` (cells 시작 전 gate, G1–G5) | 49cc2d72 |
| `stageTCX/run_tcx.sh` (runner, smoke / cells) | 35a494b3 |
| `stageTCX/make_tcx_pins.sh` | abd32e13 |
| `stageTCX/run_tcx_mutants.py` | 6f171da6 |
| `stageTCX/tests/test_tcx.py` | dcf18558 |
| **`stageTCX/PINS_TCX.txt` (203항목, `sha256sum -c` OK)** | **98c4fa57** |

- 첫 PIN 초안 `PINS_TCX_draft1_438ee145.txt`는 보존했다. 테스트 파일을 고치기 전에 만든 것이라 폐기했다.
- PIN에 든 것:
  - 학습 source 80개: stageBB VTB2 추적 집합 76개를 11-28에 다시 확인했고 바뀌지 않았다. 여기에 harness, tau_evidence, stageV8 gen_step, gen_seeds를 더했다.
  - CURRENT seed 명령 9개, 11-24 CPD 명령 3개.
  - 11-24 CPD s42 기준 run 3개의 args.txt, log.csv, epoch checkpoint(주 endpoint까지)와 그 sidecar.
  - 세 cache(visual_tokens 배열 제외), CLIP snapshot.
  - TCX 자체 파일과 명령 20개.

## 2. 명령 (`gen_tcx.py --check` 62/62 PASS)

- BASE(ds, s) = CURRENT(ds, s) + `--routing_plan_detach_pool`, stop 59.
- TC = BASE + `--cibhash_dynamic_tau_space centered`.
- seed 42 구성을 11-24 tag·stop으로 다시 만들면 11-24 CPD 명령 파일과 **바이트 단위로 같다(3/3 데이터셋)**.
- seed 43/44는 stageV8 `gen_seeds.load`(digest 확인, s42와는 tag와 seed만 다름)를 그대로 쓴다.
- smoke 명령은 두 개다.
  - tau: `td1_coco_V6c1fK64apG0PSLT10W15CPDXTSMK_s42` = TC(coco, 42)에서 tag와 stop 4만 다르다.
  - nest: `td1_flickr_V6fK64apG0PSCPDXBNSMK_s42` = BASE(flickr, 42)에서 tag와 stop 14만 다르다.

## 3. smoke 실행 내용 (`run_tcx.sh smoke "G1 G2"`, 1회)

**사전 확인.**
- `out/smoke`가 없어야 한다. 그 뒤 PIN, 생성기 check, `/home` 여유 ≥ 20 GB를 확인한다.
- GPU 두 개가 실제 index이고 서로 다르며 비어 있어야 한다.
- 두 smoke tag의 run dir가 아직 없어야 한다.
- 시작할 때 `PINS_TCX.txt`를 `out/smoke/PINS_at_smoke.txt`로 복사하고 sha를 함께 기록한다.

**실행 순서.**
1. 두 cell을 병렬로 돈다. 각 cell은 timeout 3,600 s, kill-after 60 s다.
2. CPU에서 실제 trainer의 첫 학습 step을 재생한다(`stageWD/fidelity_harness.py`, tau run의 e004). timeout은 1,800 s다.
3. tau_evidence T1–T4를 확인한다.
4. nest gate를 돈다: nest run과 11-24 CPD Flickr s42를 epoch 0–9까지 비교한다.
5. `check_tcx.py smoke`를 돈다.
   - 두 run 각각: rc 0, run dir 1개(main result만), round-7 route, Traceback 없음.
   - args.txt를 11-24 CPD 줄과 key별로 비교한다. 다를 수 있는 것은 path·date·tag·stop·seed·flag뿐이다. 명시값 12개를 따로 확인한다.
   - log.csv 행이 끝까지 있고 모든 값이 유한하다.
   - checkpoint 바이트가 sidecar와 같고, root와 마지막 epoch checkpoint가 비트 단위로 같다.
   - wall time이 10–3,600 s 안이다.
   - tau / nest 기록이 이 폴더 안에 있다.
6. 사후 PIN을 확인한다.

**guard (cells에 쓸 값).** tau smoke의 wall로 정한다: max(7,200, ⌈3 × 60 × wall / 5 / 600⌉ × 600) s. COCO의 epoch당 시간으로 셈한 값이고, NUS도 비슷하다(11-24 기록 기준 epoch당 COCO 약 55 s, NUS 약 57 s, Flickr 약 28 s).

**rc.** 2 usage, 3 pins, 4 출력 있음, 5 구성, 6 디스크, 7 GPU, 10 cell, 11 검사, 12 사후 pin, 13 harness, 14 tau, 15 nest.

**실패하면** 보존하고 멈춘다. 같은 명령으로 재시도하지 않고, 원인과 수정안을 먼저 보고한다.

**실행 명령.**
`GDNA_TMUX_STATE_DIR=<stageV8/r7_checks/tmux> /data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh tcx_smoke_20261128 bash <stageTCX>/run_tcx.sh smoke "G1 G2"`
- GPU는 착수 직전 `nvidia-smi`로 고른다. 11-28 19:29에는 6장 모두 비어 있었다.

**smoke 비용 (미측정 추정).**
- wall은 약 7–10분이다(Flickr 15 epoch 약 7분, COCO 5 epoch 약 5분, harness 수 분).
- 저장은 약 0.4 GB다.

## 4. 검증 증거 (복사본 또는 읽기 전용)

**테스트.** `tests/test_tcx.py` 32 passed(45 s). 내용:
- 생성기: 양성 1, 음성 3(token 변경, 남는 파일, s42 구성 불일치), 모양 검사.
- check_run: 11-24 CPD Flickr run에서 양성 1, 음성 5(arm, stop, rc·route, 다른 줄, 빠진 key).
- nest gate: 실제 기록에서 양성 2, 음성 6(다른 arm, 다른 seed, log 한 칸, header, 기준 행 초과, sidecar 불일치), 거부 2.
- smoke gate: fixture에서 양성 1, 음성 5.
- runner 거부 5: 아무것도 시작하지 않고, `out/cells`가 생기지 않음을 확인한다.

**변형 묶음.** `run_tcx_mutants.py`로 조건 하나를 통째로 끈 복사본 18개를 만들었다. 결과는 **18/18 검출, baseline 통과**다(`mutants_tcx_run2.json`).
- run 1(`mutants_tcx_run1.json`)은 16/18이었다. 놓친 2개는 검사기 결함이 아니라 묶음의 `-k "not runner"`가 rc·route 테스트까지 제외한 탓이다. 이 실패 기록은 보존했다.

**nest gate의 실제 기록 대조 (읽기만 함).**
- B26 s42 vs 10-22 base s42(e044까지): PASS.
- TC26 s42(stop 44) vs TC26SMK(stop 4)(e004까지): PASS. 이 트리에서 stop만 바꿔도 경로가 같다는 실제 사례다.
- TC26 vs B26: FAIL. 10-22 s43 대비: FAIL.

**아직 검증하지 않은 것.**
- smoke 모드 runner 경로 자체. 이번 smoke가 그 첫 실제 실행이다.
- cells 모드의 queue 경로.
- NUS / COCO의 stop 59 nest. cells 뒤 nest gate가 확인한다.

## 5. smoke 뒤 순서 (요청하지 않음, 참고)

**cells (`run_tcx.sh cells "G0 .. G5"`).**
- 시작 조건: smoke gate G1–G5.
- GPU마다 (arm, seed) 하나를 COCO → NUS → Flickr 순서로 돈다. 18 cell이다.
- 예상 wall 약 2.3시간, 저장 약 14 GB(run당 13 checkpoint × 약 61 MB). 둘 다 미측정 추정이다.
- 끝난 뒤 check_tcx cells와 nest gate 3개를 돌린다. 하나라도 실패하면 rc 15로 끝나고 TC를 읽지 않는다.

**채점 범위 (사전 등록 §4).**
- SR 추출 63개 = 60 + CTRL 3. 짝 비교는 30개다.
- endpoint별 BIOG mAP@R compat(≤ 1e-9)을 쓰고, root로 대신하지 않는다.
- D-a collision과 usage는 epoch checkpoint 72개에 대해 돌린다.

**판정 (사전 등록 §5).**
- 주 목적은 (나)이고, (가)는 이름 붙인 보조 판정이다. 둘 다 보고하며, 자동으로 채택하지 않는다.
- 판정 데이터셋은 COCO와 NUS 둘 다다. Flickr는 보고만 한다.
- 주 endpoint와 e059를 따로 판정하고, 상충 조합의 해석은 미리 적어 두었다.
- 충돌 guard는 기존 규칙인 "≤ base"(합의 비 ≤ 1.00)를 쓴다. 초안의 1.1은 새 문턱이라 쓰지 않는다.
