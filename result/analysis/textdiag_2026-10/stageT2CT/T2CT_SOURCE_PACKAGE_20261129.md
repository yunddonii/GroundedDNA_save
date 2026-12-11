# T2CT 소스 패키지 — `--codon_input_mix` (격리 snapshot, 적용 전) (2026-11-29 14:0x KST)

**요청.** 이 패키지를 감독이 기술 확인해 주기를 요청한다. 실행 요청이 아니다.
- 다음 단계는 shared tree 적용 1회(`apply_t2ct.sh --apply`)와 적용 후 회귀다. 그 범위는 감독이 정한다.
- 실데이터 gate(G-off, G-mech, G-nest, G-reuse)와 새 27 cell은 별도 실행 패키지로 낸다.

**지금까지 한 일의 범위**
- shared tree와 실데이터(checkpoint, cache, NPZ, 공식·봉인 test)에는 아무것도 하지 않았다.
- shared tree의 base 6개 파일은 `SNAPSHOT_BASE_SHA256.txt`와 같고, `tests/test_codon_input_mix.py`는 없다. 14:07에 확인했다.

**근거**
- 사용자 결정 "학습 arm 열기"(회신 12:52 / 12:57)
- 감독 groundeddna-c8의 접수(f3383d04)와 설계 검토(b67220d8 / dbb3fa93)
- 감독 groundeddna-a9의 조기 소스 검토(ff4c6162 / 9a4df934 / b123a859): 기능 blocker는 없었고, 좁은 보완 4개를 요청했다. 4개 모두 반영했다.

**PIN.** `/home/yschoi/gdna_bb_dev/t2ct_20261129/PINS_T2CT_SRC.txt`, sha256 **d8889ed700775fcd…**. 34줄이고, `sha256sum -c` rc 0이다.
- 들어 있는 것: 아래 문서·소스·diff·스크립트·fixture·mutant 기록·suite 기록 전부. 이 패키지 문서 자체는 넣지 않았다.

## 1. 사전 등록
| 파일 | sha256 (앞 16) |
|---|---|
| `stageT2CT/PREREGISTRATION_T2CT.md` (고정본, 보존) | 74d5679a6ced1551 |
| `stageT2CT/PREREGISTRATION_T2CT_AMEND1.md` (a9 FIX-W1 / FIX-SEED) | 05b334da35a16625 |
| `stageT2CT/DESIGN_T2CT_DRAFT_20261129.md` (감독이 검토한 초안, 보존) | a4058ffcf029117a |
| `stageT2CT/PREREGISTRATION_T2CT_vs_DRAFT.diff` | 70c4b48bb5e8b95e |

**AMEND1**
- F1: G-mech의 w1 범위를 [.5, 1]로 고친다. 혼합이 작동한다는 증거는 이와 따로 "changed > 0인 slot"으로 둔다.
- F2: G-nest의 args 허용 목록에서 seed를 뺀다. random_seed는 같은 데이터셋·seed 기준 run의 값과 같아야 하고, val_split_seed는 42로 고정한다.

## 2. 소스 (snapshot `/home/yschoi/gdna_bb_dev/t2ct_20261129/src`; 14:0x에 고정, `SNAPSHOT_FROZEN_AT.txt`)
- base는 shared tree다(`SNAPSHOT_BASE_SHA256.txt` 6b51b202, 6개 파일).
  - 이 base의 핵심 5개 파일은 PINS_TCX의 값과 바이트 단위로 같다. 즉 CPD-B(TCX BASE)를 학습한 source와 같다.
- 변경: `SNAPSHOT_CHANGED_SHA256.txt` ad63f3eb. 최종 4개 파일이다. 초기 placeholder 값(ef332a0b…)은 `_v1_placeholder_` 파일로 보존했다.
- diff: `T2CT_source_20261129_v3.diff` 18fdd3f6.

| 파일 | sha256 |
|---|---|
| config.py | a4ca33ee4ffcfa2e27356656cf54ebfd380c7ab09442f1a1fc6f2e70ce804189 |
| model_siglip2.py | 59972fbb7506bce4e08050122e74d3c2ec18f8925daa459e203fc99757ab2b2e |
| train_siglip2.py | a0f4fef71acd40055844bf7e7acf04d401a1607cb8d91b2fc186cb578d27579f |
| tests/test_codon_input_mix.py (신규) | cbb39f9d31d6bfa71ec39f1b7f9c355bae39832c6dca99b5b686cd5b87a447f9 |

**config.py**
- `--codon_input_mix {top1, top2_weighted}`, 기본값 top1

**model_siglip2.py**
- quantizer `_top2_codon_tokens`
  - stable 정렬, k1 = argmin 검사
  - 유한 활성 후보가 2개 미만이면 거부한다(T1).
  - w1 = d2/(d1+d2). d1 = d2 = 0이면 w1 = 1이다. no_grad.
  - EMA·revival 전에 두 codeword와 혼합 tensor를 실제로 만든다(T5). `quantized_tokens_codon`
- `validate_codon_input_mix_args`
  - T3: 공유 head만 허용한다. tree / per_position / 위치별 head / full linear / residual 변형 / interleave / BiHalf를 거부한다.
  - D1: `--mm_ema`를 거부한다.
  - 그 밖에 선형성·STE 가정이 깨지는 조합을 거부한다.
- 생성자: flag를 읽고 검사한 뒤 quantizer에 전달한다.
- 이미지 head_src와 text-DNA head 입력에 같은 규칙을 쓴다(D1). 다른 손실에는 top-1 `quantized_tokens`를 그대로 준다.
- `_codon_mix_diagnostics`(D4): flag on일 때만 동작한다. `decode_codeword`를 쓰고 hook·RNG·state를 쓰지 않는다. 이미지(`img`)와 text(`txt`)를 따로 낸다.

**train_siglip2.py**
- seed 전에 validator를 부른다.
- flag on일 때만 log 열 16개(`codon_mix_{img,txt}_{w1,changed}_s1..4`)를 추가한다. 분모는 관측 행 수다(R7 방식).
- log 열 값 선택을 `_log_column_value`로 옮겼다. 동작은 같고, 테스트하려고 옮겼다.

**default-off 증거의 범위**(a9 §2 반영)
- 증명하는 것: 새 class에서 flag가 없을 때와 명시적 top1이 서로 비트 동일하다(state_dict와 forward 출력 tree). flag가 parameter·buffer를 추가하지 않는다.
- 증명하지 않는 것: 과거 class와 새 class의 전체 학습이 동일하다는 것. 그것은 적용 뒤 실제 G-off(실데이터, 별도 허가)가 맡는다.

## 3. 검증

**집중 테스트 58 passed**(CPU, GDNA_NUM_SEMANTIC_PARTS=5, 최종 파일 cbb39f9d)
- (1) parser
- (2) 기본값 동일성(train/eval × text 유/무), parameter·buffer 추가 없음
- (3) quantizer
  - 독립 손계산 rule W와 일치
  - 학습 모드에서 EMA 전 codebook을 쓰고 EMA 후 codebook과는 다름
  - 배정·STE·EMA state가 top1과 같음
  - VJP: 같은 upstream a에 대해 dz = a
  - leaf codebook으로 gradient가 가지 않음
  - 유한 후보 < 2이면 거부, 비활성 codeword는 k2가 되지 않음, 동점이면 k1 = argmin
- (4) 모든 codon head 호출(이미지·text, train / eval / deploy)이 그 호출의 혼합 token을 읽음. slot 0은 top-1, 비공허, top1 음성 대조
- (5) validator
  - 거부 조건 30개, top1은 거부하지 않음, 알 수 없는 mode 거부
  - 실제 CURRENT·CPD 명령 9쌍 + flag 통과
  - trainer가 seed 전에 검사함
- (6) D4
  - 진단 key는 flag on일 때만 있음
  - 이미지·text changed가 forward / text codon으로 다시 계산한 값과 같음
  - trainer 열 16개, 관측 행 분모, 미관측이면 NaN
  - helper 선택 규칙과 epoch 루프의 사용
- (7) T4 args round trip
  - 실제 과거 args.txt를 추출 도구의 실제 parser(subprocess)로 읽으면 key가 없고 top1이 됨
  - trainer writer가 쓴 args.txt에서 top2_weighted / top1이 그대로 읽힘
- 마지막 정리: docstring과 손계산 기준 함수의 옛 문구("두 번째 후보가 없으면 w1 = 1")를 거부 규칙에 맞게 고쳤다. 테스트 전용 변경이다.

**mutant**(조건 하나씩을 통째로 끈다. 사본에서 실행하고 원본 sha 복원을 확인한다. 검출 = pytest rc ≠ 0, "N failed", collection error 없음)
- run1: 16/16(초기 코드)
- run2: 24/25. 놓친 1개는 trainer가 진단을 out에서 읽는 inline 조건이었다. helper로 빼고 테스트를 더했다.
- **run3: 26/26**(최종 production 코드, baseline 56 passed, f7e94d9c)
- 그 뒤 테스트 파일에 args round trip 2개와 문구·기준 함수 정리만 더했다(58 passed). production 코드는 run3 이후 바뀌지 않았다. a9 판단에 따라 mutant 전체는 다시 돌리지 않았다.

**전체 suite**(`--continue-on-collection-errors`, 같은 조건. wrapper rc 0은 pytest rc 1을 허용하므로 "전체 pass"가 아니다)

| 실행 | 결과 | 비교 |
|---|---|---|
| 1차 동시(13:06) snap / pristine | 실패 집합 3개 차이 | 내 동시 실행 때문에 host 전역 lock / lease 경로가 충돌했다. 해당 파일을 차례로 다시 돌리니 양쪽 20/20이었다. `SUITE_ATTRIBUTION_20261129.txt` 732e71c9 |
| 2차 순차(13:34) snap_v2 → pristine_v2 | snap 121 failed / 2031 passed / 4 errors, pristine 121 / 1975 / 4 | 실패 119줄, error 4줄이 **완전히 같다**. +56은 그때의 새 테스트 수다 |
| 실행 중 편집 | snap_v2가 도는 동안 테스트 파일에 2개를 더했다 | `INCIDENT_edit_during_suite_20261129.txt` 46c4bd08. 핵심 소스는 그 전에 확정돼 있었다 |
| **최종 v3 단독(13:56–14:06)** snap_v3, wrapper v2, `present:cbb39f9d…` | pytest rc 1, 121 failed / **2033 passed** / 55 skipped / 4 errors | pristine_v2와 실패 119줄·error 4줄이 **같다**. 새 실패 0, 사라진 실패 0. +58 = 새 테스트 수. source_unchanged_rc 0, testfile_unchanged_rc 0 |

- 결론: 이 변경 때문에 생긴 실패는 없다. 남은 실패 119개와 error 4개는 원본 사본에서도 같은 집합으로 실패한다. 개별 원인은 이번에 다시 귀속하지 않았다. 11-25 suite29b에서는 /data EIO로 귀속한 적이 있지만, 이번 집합에 대해서는 확인하지 않았다.
- 동시 실행 실패와 편집 incident 기록은 보존한다.

**적용 스크립트** `apply_t2ct.sh` **v2**(e86b0a19; v1 3b5c6d00은 `.sh.txt`로 보존)
- a9 T2CT-APPLY-BASE-BACKUP 반영: 백업한 3개 파일을 첫 shared write 전에 고정 base identity(`SNAPSHOT_BASE_SHA256.txt`의 그 3개 경로)와 대조한다. shared base 6개와 새 테스트 부재도 다시 확인한다. rollback의 첫 write 전에도 백업이 고정 base와 같은지 본다.
- 가짜 tree 테스트 `tools/test_apply_t2ct_fake.py` **15 passed**
  - dry-run, apply → 재적용 거부 → rollback
  - 적용 뒤 tree가 바뀌면 rollback 거부, 적용 전 rollback 거부
  - precondition 6종
  - 적용 후 검사 실패 → 복원(exit 5), 기록 실패 → 복원(exit 6), 복원 실패 → exit 8
  - 신규 1: 첫 검사 뒤 백업 전에 소스를 바꾸면 snapshot을 덮어쓰기 전에 exit 4로 거부하고, 바뀐 내용을 보존한다.
  - 신규 2: rollback이 자기 일관적이지만 base가 아닌 백업을 거부한다.
  - 두 신규 테스트는 v1에서 실패한다. 결함이 v1에 실제로 있었음을 확인했다.
- 스크립트 mutant(`MUTANTS_apply_t2ct_20261129.txt`)
  - base 검사 제거: 검출
  - restore가 0으로 끝남: 검출
  - 기록 gate 전체 끔: 검출
  - 첫 기록 mutant는 세 겹 검사 중 두 개만 꺼서 약했다. 그대로 기록해 두었다.
- 실제 shared tree와 snapshot에는 apply 기록이 없다.

**suite wrapper** `run_suite_t2ct_v2.sh`(67187a52; v1 c09d233e는 기존 기록에 쓴 판으로 바꾸지 않음)
- a9 T2CT-SUITE-TEST-IDENTITY 반영: 테스트 파일의 정확한 sha(snapshot) 또는 부재(원본 사본)를 실행 전후로 묶는다. 시작 상태가 기대와 다르면 exit 91로 아무것도 돌리지 않는다.
- 가짜 tree 테스트 `tools/test_run_suite_v2_fake.py` **5 passed**
  - 유지되면 rc 0
  - 실행 중 편집 → nonzero
  - 부재 유지 → rc 0
  - 실행 중 생성 → nonzero
  - 시작 상태 불일치 → 91

## 4. 적용 절차와 회귀 계획 (감독이 범위를 정한 뒤 1회)
1. 사전 확인
   - shared tree를 import하는 실행이 없다(tmux, ps, cwd).
   - `nvidia-smi`가 성공하고 0 process다.
   - `PINS_T2CT_SRC.txt` verify가 rc 0이다.
   - `apply_t2ct.sh --dry-run`이 rc 0이다.
2. `apply_t2ct.sh --apply`를 1회 돌린다. 기대: rc 0, APPLIED_AT / POST_APPLY(4줄) 검증.
3. 회귀(단독 실행, 동시 실행 없음)
   - shared tree 전체 suite: `run_suite_t2ct_v2.sh /home/yschoi/gdna_textdiag <새 출력> present:cbb39f9d…`
   - 기준은 `suite_pristine_v2`다. 실패 집합과 error 집합의 차이를 개별로 귀속한다. lock 테스트 파일은 차이가 나면 차례로 다시 돌린다.
   - 집중 테스트는 shared tree에서 다시 돌린다.
4. 실패하면 같은 사전 확인 뒤 `--rollback`을 돌리고 보고한다.
5. 적용 뒤에는 실행 패키지로 간다: G-off → G-mech smoke → CUR-B 9 + G-nest → T2 cells → G-reuse·채점. 단계마다 따로 감독 확인을 받는다.

## 5. 범위 밖
- 실데이터 forward, 학습, 채점
- 공식·봉인 test
- concat, student router 5a
- 자동 채택
- 기존 T2C smoke/main 허가의 재사용(소진됨)
- 27 cell은 사전 등록의 준비 목표다. 실행 허가가 아니다.

scientific_goal_met=false.
