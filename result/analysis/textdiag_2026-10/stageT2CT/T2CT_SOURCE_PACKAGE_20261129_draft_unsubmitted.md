# T2CT 소스 패키지 — `--codon_input_mix` (격리 snapshot, 적용 전) (2026-11-29)

**요청 범위.** 이 패키지에 대한 감독 기술 확인이다. 실행 요청이 아니다.
- 다음 단계는 shared tree 적용 1회(`apply_t2ct.sh --apply`)와 회귀 확인이다. 적용 확인을 받으면 진행한다.
- 실데이터 gate(G-off, G-mech, G-nest, G-reuse)와 27 cell은 별도 실행 패키지로 낸다.
- 지금까지 shared tree와 실데이터에는 아무것도 하지 않았다. 확인: shared tree의 base 6개 파일이 `SNAPSHOT_BASE_SHA256.txt`와 같고, 새 테스트 파일이 없다.

**근거**
- 사용자 결정 "학습 arm 열기"(회신 12:52 / 12:57)
- 감독 groundeddna-c8의 접수 f3383d04, 설계 검토 b67220d8 / dbb3fa93(D1–D4, T1–T5, S1–S5)

## 1. 문서
| 파일 | sha256 (앞 16) | 비고 |
|---|---|---|
| `stageT2CT/PREREGISTRATION_T2CT.md` | 74d5679a6ced1551 | 고정 사전 등록(결과 전, 학습 전) |
| `stageT2CT/DESIGN_T2CT_DRAFT_20261129.md` | a4058ffcf029117a | 초안 보존(감독이 검토한 판) |
| `stageT2CT/PREREGISTRATION_T2CT_vs_DRAFT.diff` | 70c4b48bb5e8b95e | 초안 → 고정본 diff |

## 2. 변경 소스 (snapshot `/home/yschoi/gdna_bb_dev/t2ct_20261129/src`)
- base: snapshot을 만든 시점(11-29 12:5x)의 shared tree다. `SNAPSHOT_BASE_SHA256.txt`(6개 파일) = 현재 shared tree.
  - 이 base의 핵심 5개 파일(config, dataloaders, loss, model, train)은 TCX가 학습할 때 쓴 PINS_TCX의 값과 바이트 단위로 같다.
- diff: `T2CT_source_20261129_v2.diff`(628568ab). 3개 파일 수정, 테스트 1개 추가.

| 파일 | 변경 후 sha256 | 내용 |
|---|---|---|
| config.py | a4ca33ee4ffcfa2e… | `--codon_input_mix {top1, top2_weighted}`, 기본값 top1 |
| model_siglip2.py | 59972fbb7506bce4… | 아래 참조 |
| train_siglip2.py | a0f4fef71acd4005… | 아래 참조 |
| tests/test_codon_input_mix.py (신규) | de4fce568db26a9d… | 58개 테스트 |

**model_siglip2.py 변경**
- quantizer `_top2_codon_tokens`
  - stable sort, k1 = argmin 검사, 유한 후보가 2개 미만이면 거부(T1)
  - w1 = d2/(d1+d2), d1 = d2 = 0이면 w1 = 1, no_grad
  - EMA 전에 두 codeword와 혼합 tensor를 실제로 만든다(T5). `quantized_tokens_codon`
- `validate_codon_input_mix_args`(T3, D1 `--mm_ema`)
- 생성자: flag를 읽고 검사한 뒤 quantizer에 전달한다.
- 이미지 head_src와 text-DNA head 입력에 같은 규칙을 쓴다(D1). 다른 손실에는 top-1 token을 그대로 준다.
- `_codon_mix_diagnostics`(D4): flag on일 때만 동작한다. `decode_codeword`를 쓰고 hook·RNG·state를 쓰지 않는다.

**train_siglip2.py 변경**
- seed 전 validator 호출
- flag on일 때만 log 열 16개를 추가한다. 분모는 관측 행 수다(R7 방식, `_is_r7_diag`).
- log 열 값을 고르던 inline 조건을 `_log_column_value`로 옮겼다. 동작은 같고, 테스트하려고 옮겼다.

## 3. 검증 (모두 snapshot 또는 사본에서; shared tree는 건드리지 않음)

**집중 테스트 58 passed**(`tests/test_codon_input_mix.py`, CPU, GDNA_NUM_SEMANTIC_PARTS=5).

계약별로 덮는 테스트:
- (1) parser 기본값과 닫힌 choices
- (2) 기본값 top1의 동일성
  - attribute 없이 만든 model과 비교: state_dict, 그리고 forward 출력 tree 전체(train/eval × text 유/무, 각 20 leaf 이상)가 비트 동일
  - flag가 parameter·buffer를 추가하지 않음
- (3) quantizer
  - 독립 손계산 rule W와 일치
  - 학습 모드에서 EMA 전 codebook을 쓰고 EMA 후 codebook과는 다름(EMA가 실제로 bank를 바꾸는 fixture)
  - 배정, STE, EMA state가 top1과 같음
  - VJP: 같은 upstream a에 대해 dz = a(T2)
  - leaf codebook으로 gradient가 가지 않음
  - 유한 후보 < 2이면 거부
  - 비활성 codeword는 k2가 되지 않음
  - 동점이면 k1 = argmin, w1 = 1
- (4) model: 모든 codon head 호출이 그 quantizer 호출의 혼합 token을 읽음
  - 이미지와 text, train / eval / deploy를 모두 본다.
  - slot 0은 top-1이고, 혼합이 실제로 값을 바꾼다(비공허).
  - 음성 대조: top1 model은 모두 top-1 token을 읽는다.
- (5) validator
  - 거부 조건 30개 각각, top1은 절대 거부하지 않음, 알 수 없는 mode 거부
  - 실제 CURRENT·CPD 명령 9쌍 + flag가 통과(TCX cmds에서 읽음)
  - trainer가 seed 전에 validator를 부름
- (6) D4
  - 진단 key는 flag on일 때만 있음
  - 이미지 changed = forward base index로 다시 계산한 값
  - text changed = text codon으로 다시 계산한 값(고정 입력 4개를 합쳐 비공허)
  - trainer 열 16개, 관측 행 분모, 미관측이면 NaN
  - `_log_column_value` 선택 규칙, epoch 루프가 그 helper를 씀
- (7) T4 args round trip
  - flag가 없는 실제 과거 args.txt(CURRENT s42 COCO)를 추출 도구의 실제 parser(`scripts/slot_role_probe.parse_args_txt`, subprocess)로 읽으면 key가 없고, model은 top1이 됨
  - trainer의 실제 writer(`Config.print_info`)가 쓴 args.txt에서 top2_weighted / top1이 그대로 읽힘

**mutant**
- run1: 16/16(초기 코드)
- run3: **26/26**(최종 코드, `tools/run_t2ct_mutants_v2.py`, `mutants_t2ct_run3.json` f7e94d9c)
  - 조건 하나씩을 통째로 끈다. 사본에서 실행하고, 원본 파일 sha 복원을 확인한다.
  - 검출 기준: pytest rc ≠ 0, "N failed", collection error 없음
- run2 기록: 24/25. 놓친 1개는 trainer가 진단을 out에서 읽는 inline 조건이었다(테스트가 닿지 않음). 그 조건을 helper로 빼고 테스트를 더한 뒤 run3에서 검출했다.

**전체 suite**
- 1차(13:06, 동시 실행): snapshot과 원본 사본을 **동시에** 돌려 3개 테스트의 차이가 생겼다.
  - 원인은 host 전역 GPU-lease / flock 경로(`/tmp/groundeddna-ablation-campaign-leases-<uid>`) 충돌이었다. 실패 메시지에 상대 suite의 프로세스가 보유자로 찍혀 있었다.
  - 그 파일만 차례로 다시 돌리니 두 tree 모두 20/20이었다(`SUITE_ATTRIBUTION_20261129.txt` 732e71c9).
  - 교훈은 memory에 저장했다.
- 2차(코드 정정 뒤): {SUITE_V2}
- 실행 중 편집 1건: 2차 snapshot suite가 도는 동안 테스트 파일에 args round trip 테스트 2개를 더했다. `INCIDENT_edit_during_suite_20261129.txt`(46c4bd08)에 기록했다.
  - 핵심 소스는 그 전에 확정돼 있었다. 그래도 최종 파일로 snapshot suite를 단독으로 다시 돌렸다: {SUITE_V3}

**적용 스크립트** `apply_t2ct.sh`(3b5c6d00): D-b v2 구조를 그대로 쓰고 `--rollback`을 더했다.
- 가짜 tree 테스트 `tools/test_apply_t2ct_fake.py` 13 passed
  - dry-run, apply → 재적용 거부 → rollback
  - 적용 뒤 tree가 바뀌면 rollback 거부, 적용 전 rollback 거부
  - precondition 6종(nvidia-smi 실패, GPU 프로세스, base 불일치, 새 테스트 존재, snapshot 불일치, pre_apply 존재)
  - 적용 후 검사 실패 → 복원(exit 5)
  - 기록 실패 → 복원(exit 6)
  - 복원 실패 → exit 8
- 스크립트 mutant: base 검사 제거, restore가 0으로 끝남, 기록 gate 전체 끔 → 모두 검출(`MUTANTS_apply_t2ct_20261129.txt`).
  - 첫 기록 mutant는 세 겹 검사 중 두 개만 꺼서 약했다. 그렇게 기록해 두었다.
- 실제 shared tree와 snapshot에는 기록이 없다(pre_apply / APPLIED_AT 없음).

## 4. 적용 절차와 회귀 계획 (적용 확인을 받은 뒤 1회)
1. 사전 확인
   - shared tree를 import하는 실행이 없다(tmux, ps, cwd).
   - `nvidia-smi`가 0 process다.
   - `apply_t2ct.sh --dry-run`이 rc 0이다.
2. `apply_t2ct.sh --apply`를 1회 돌린다. 기대: rc 0, APPLIED_AT / POST_APPLY(4줄) 검증.
3. 회귀
   - shared tree 전체 suite를 같은 조건으로 단독 실행한다. 실패 집합을 원본 사본 suite(`suite_pristine_v2`)와 비교한다.
   - lock 테스트 파일은 차이가 나면 차례로 다시 돌려 판정한다.
   - 집중 테스트는 shared tree에서 다시 돌린다.
4. 실패하면 `--rollback`(같은 확인 뒤)을 돌리고 보고한다.
5. 적용 뒤에는 실데이터 실행 패키지로 간다: G-off → G-mech smoke → CUR-B 9 + G-nest → T2 cells → G-reuse·채점.
   - 각 단계는 따로 감독 확인을 받는다.

## 5. 범위 밖
- 실데이터 forward, 학습, 채점
- 공식·봉인 test
- concat, student router 5a
- 자동 채택
- 기존 T2C 허가의 재사용

scientific_goal_met=false.
