# TCX smoke 패키지 v2 (2026-11-28 20:3x KST) — 감독 smoke v1 검토 반영본

**근거.**
- 감독 메시지(groundeddna-5c): "TCX smoke v1 및 student-router 메모 검토".
- 독립 검토 기록: `TCX_smoke_identity_review_20261128.json`(a101cdfc), `TCX_smoke_launcher_review_20261128.json`(dbf80705), `TCX_smoke_prereg_review_20261128.json`(e6ea994d).

**보존한 것.**
- v1 패키지 `TCX_SMOKE_PACKAGE_20261128.md`(6c21351a).
- v1 PIN `PINS_TCX_v1_98c4fa57.txt`.
- 쓰지 않은 중간 PIN 두 개: `PINS_TCX_draft1_438ee145.txt`, `PINS_TCX_v2pre_90118c0b_unused.txt`(smoke gate 수정 전에 만든 것).
- mutation 기록 run 1–3.

**실행한 것.** smoke, 학습, 추출, 채점은 하나도 실행하지 않았다.

**수용 여부.** 지적 1–5를 모두 수용했다. 실질 이견은 없다.

## 1. 단계별 변경

| ID | 필요한 단계 | 변경 | 파일 |
|---|---|---|---|
| TCXI1 | **smoke 전** | train_* 열이 11-24 기준 run의 train_* 열 집합(train_loss 포함)과 같아야 한다. 모든 epoch 행이 그 열마다 비어 있지 않은 유한값을 가져야 한다. eval 열은 기존처럼 마지막 epoch의 `eval_mAP_at_R`만 본다. | `check_tcx.py` |
| TCXI2 | **cells 전** (smoke 뒤 PIN을 다시 바꾸지 않도록 지금 반영) | smoke_ok.json을 정확한 실행에 묶는다(아래 §2). | `smoke_gate_tcx.py` (v2로 다시 씀) |
| P1–P4, τ 문구 | **cells / 결과 전** | `PREREGISTRATION_TCX_AMEND1.md` (아래 §3) | 새 파일 |

**smoke 실행 경로(`run_tcx.sh` smoke 분기)는 바꾸지 않았다.** sha는 35a494b3로 같다. 바뀐 것은 smoke가 부르는 `check_tcx.py`뿐이다.

## 2. TCXI2 — smoke gate v2의 결합 조건
- smoke_ok.json의 `tags`가 `gen_tcx.smoke_tags()`와 같아야 한다.
- tau / nest run dir가 서로 달라야 하고, 각각 자기 tag의 유일한 run dir(main result, worktree에는 없음)여야 한다.
- 기록된 check 집합은 지금 `check_tcx.check_run`을 두 run에 다시 돌려 얻은 key와 smoke 수준 key 4개를 합친 것과 정확히 같아야 한다. 값은 모두 True여야 하고, 다시 돌린 결과도 모두 True여야 한다.
- guard_s는 times.txt로 다시 계산한 값과 같아야 한다.
- tau: 기록 파일이 `out/smoke/harness_e004.pt`여야 한다. record의 cmd_file = tau 명령 파일, ckpt_dir = `<tau run>/epoch_ckpt/e004`, epoch = 4여야 한다. `tau_evidence.evaluate`를 지금 다시 돌려 모두 True이고 check 집합이 같아야 한다.
- nest: new_run = nest run, ref_run = 11-24 CPD Flickr s42, upto = 9여야 한다. `nest_gate.gate`를 지금 다시 돌려 모두 True이고 check 집합이 같아야 한다.
- cell log에 CMD= 줄 하나와 rc=0이 있어야 한다.
- PIN 조건(G4)은 v1과 같다.

## 3. AMEND1 (`PREREGISTRATION_TCX_AMEND1.md`)
- A1: D-a 규모는 18 run × {P, L} = endpoint checkpoint 36개이고, collision과 usage를 돌리면 job 72개다. SR 추출 63개 / 짝 30개와 따로 센다.
- A2: 충돌 guard ≤ 1.00과 3-seed 합 집계는 새로 정한 사전 선택이다. 기존 U2 / V8 harm 규칙(1.10, count ≥ 50, NOT ESTABLISHED)을 옮긴 것이 아니다. 과거 판정은 유지한다.
- A3: 판정 문구를 고정한다: "선택성 조건 충족, 공유 개선 조건 미충족" / "공유 개선 조건 충족(사전 등록 screen 기준)". C1과 B2는 3/3 악화만 막는 선별용 조건이다. 실제 E1·U1·precision의 seed별 방향과 support를 함께 보고한다.
- A4: 보호 조건(B2, C1–C4)에 필요한 값이 NA이거나 support가 없으면 NOT ESTABLISHED이고 불통과로 본다.
  - AP: 유효 query가 0이면 NA다.
  - collision: `unrelated_colliding_pairs` / `unrelated_pairs` count를 읽는다. 비율 필드는 분모가 0일 때 1로 바꿔 계산하므로 쓰지 않는다.
  - 새 수치 문턱은 두지 않는다.
- A5: τ 증거는 e004 CPU replay(optimizer step 전)이다. GPU 첫 batch의 실측이나 인과 증거로 쓰지 않는다.

## 4. 검증 (owner 실행, 실제 기록은 읽기만 함)

**테스트.** `tests/test_tcx.py` **45 passed**(67 s). v1의 32개에서 다음이 추가·교체됐다.
- TCXI1 fixture 6개(11-24 CPD Flickr run의 복사본: args와 log는 복사, checkpoint는 symlink):
  - 정상 기록 → 통과
  - train_loss 열 누락 → 실패
  - 보조 loss 열(`train_loss_plan_distill`) 누락 → 실패
  - 값이 비었거나 nan이거나 inf → 실패(3개)
- TCXI2 합성 smoke 출력 fixture:
  - 11-24 CPD COCO / Flickr run을 바탕으로 tau run(stop 4, centered)과 nest run(stop 14)을 만들었다. checkpoint는 symlink이고, sidecar는 고정 규칙으로 만들었다.
  - 실제 `tau_evidence.main`, `nest_gate.main`, `check_tcx.smoke`로 smoke 기록을 만들었다.
  - 양성: checker와 gate가 끝까지 통과한다(guard 10,800 s).
  - 음성 12개가 모두 거부된다:
    - rc=1과 성공 줄 누락
    - run dir 맞바꿈
    - 같은 run 재사용
    - check 하나 누락 / 외래 check 추가
    - 같은 tag의 run dir가 두 개
    - guard 변경
    - nest 기록의 기준이 다른 데이터셋
    - nest check를 다시 돌린 결과 불일치
    - tau record의 명령이 다름
    - tau 재평가 실패(space raw)
    - PIN 항목 변경
    - 다른 tag
- runner 거부 테스트 5개는 아무것도 시작하지 않고 `out/cells`도 만들지 않음을 확인한다.
- v1의 `{a: True}` / 같은 TC26SMK fixture는 삭제했다. v1 테스트 파일은 v1 PIN에 sha로 남아 있다.

**변형 묶음.** `mutants_tcx_run4.json` — 결과는 §6에 적는다.
- 새 조건 9개를 더했다: train 열, train 유한성, tag, run dir 결합, 서로 다른 run, 정확한 check 집합, guard 재계산, tau 결합, nest 결합.
- v1의 "G2 records" 변형은 해당 코드가 없어져 뺐다.

**PIN v2.** `PINS_TCX.txt` — sha는 §6에 적는다. AMEND1이 들어간다. `sha256sum -c` OK.

## 5. 요청
smoke 1회를 v1과 같은 명령으로 요청한다.
`GDNA_TMUX_STATE_DIR=<stageV8/r7_checks/tmux> /data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh tcx_smoke_20261128 bash <stageTCX>/run_tcx.sh smoke "G1 G2"`
- GPU는 착수 직전 `nvidia-smi`로 고른다.
- 범위와 실패 처리는 v1 §3과 같다: 재시도하지 않고, 보존하고, 보고한다.
- cells와 채점은 따로 요청한다.

## 6. 최종 수치 (2026-11-28 20:4x 기록 완료)
- **PINS_TCX v2: 38e83d07** (204항목, `sha256sum -c` OK).
  - 쓰지 않은 중간본도 보존했다: `PINS_TCX_v2pre_90118c0b_unused.txt`(smoke gate 수정 전), `PINS_TCX_v2pre2_eaa599d1_unused.txt`(AMEND1 판정 문구 추가 전).
- **테스트**: `tests/test_tcx.py` 45 passed(79 s, 최종 PIN 상태에서 실행). 같은 상태에서 `run_tcx.sh cells "0 1 2 3 4 4"`가 rc 2로 거부됐고 `out/`은 비어 있다.
- **변형**: `mutants_tcx_run4.json`(d47ec04e) 26/26 검출, baseline 40 passed / 5 deselected.
- **v1 → v2 파일 sha**

| 파일 | v1 | v2 |
|---|---|---|
| check_tcx.py | 6c59b5a2 | a4f90cce |
| smoke_gate_tcx.py | 49cc2d72 | b8eb2a22 |
| tests/test_tcx.py | dcf18558 | 15e98517 |
| run_tcx_mutants.py | 6f171da6 | 21100cc1 |
| make_tcx_pins.sh | abd32e13 | 714e570e |
| PREREGISTRATION_TCX_AMEND1.md | (없음) | bd7bea68 |

- **바뀌지 않은 파일**: run_tcx.sh 35a494b3, gen_tcx.py 7edb7251, nest_gate.py 75cc95f7, PREREGISTRATION_TCX.md 3087b76d, 명령 20개.
- **전체 PIN 검증**: `cd stageTCX && sha256sum -c --quiet PINS_TCX.txt` 결과 rc 0. 204항목 모두 일치했다(20:4x, 테스트 직전).

## 7. AMEND1 문구 정정 (감독 v2 검토; AMEND1 파일은 pin 상태라 고치지 않고 여기와 다음 scorer 문서에 반영)
- A2의 "기존 판정보다 엄격하다"는 비율 한계 1.00이 1.10보다 낮다는 뜻으로만 읽는다. 집계 방식(3-seed 합)과 support 정책은 기존 규칙과 다르다. 그래서 규칙 전체가 기존 규칙을 포함한다고 주장하지 않는다.
- A4에는 "support가 있고 BASE와 TC의 collision count가 모두 0이면 통과"라는 조항이 있다. 이것은 원문 §5.2의 "분모 0이면 NA, 판정은 불통과"를 대체하는 **새 사전 규칙**이다. 결과 전에 정한 선택이다.
