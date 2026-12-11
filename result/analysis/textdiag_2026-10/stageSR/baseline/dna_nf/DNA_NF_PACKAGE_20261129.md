# NF 패키지 (2026-11-29 05:15 KST) — NUS-WIDE·Flickr25k baseline 검증 code 추출 + DNA 비교표, CPU 1회 실행 요청

**지시.** 사용자 지시 "NUS, Flickr baseline 검증 code 추출 → DNA 비교표 완성"(2026-11-29)이다. 감독 groundeddna-05의 구속 요건 8항(`v14_NF_DNA_owner_reported_authorization_20261129.json` 74762f61)을 모두 반영했다. SRB-DNA 검토 3건(source / results_reporting / identity_scope)에서 지적된 보완도 반영했다.

**상태.** 실제 추출·채점은 하지 않았다. 학습도 없다. 실행 허가는 아직 없다. 1회 실행을 요청한다.

**비교 규칙.** baseline은 4-base DNA로 바꿔 nucleotide Hamming으로 비교한다.
- `pack`: bit 두 개를 base 하나로 묶는다(2·b0 + b1).
- `packbio`: pack 뒤에 dp_base_hamming_v1 투영(GC .40–.60 = 15 nt 중 6–9, run ≤ 3)을 적용한다.
- `bits`(native 30-bit bit Hamming)는 대조 열로만 표시한다.
- 우리 쪽은 저장된 final BIOG(global-first)다. 제약은 맞췄지만, 최소 편집 해의 동점 규칙은 다르다.

## 1. 범위

| 항목 | 내용 |
|---|---|
| 모집단 | 고정 SR 모집단이다. train split에서 잘라 낸 validation query와 opt_train gallery다. NUS 1050 / 9450, Flickr 500 / 4500, COCO control 1000 / 9000. 공식 test는 선택·대조·gate 어디에도 쓰지 않는다 |
| baseline 행 | 9개 방법의 P0s1(opt_train만으로 학습한) seed 42, 30-bit checkpoint다. E*와 last-saved final 행이 있다. P0refit은 이름만 읽어 E* 교차 확인에 쓰고, 열지 않는다 |
| 우리 행 | CURRENT s42와 CPD s42(SR attempt-2 code), TC s42 e009(TCX code). **CURRENT와 CPD는 별개의 base다. 합치거나 평균하지 않는다.** TC는 그대로 보인다 |
| 특징 | 대체 특징(SR cache의 visual_global)을 쓴다. 원래 학습 cache(/data)의 특징 배열은 읽을 수 없다(아래 §5) |
| 표 | `out_20261129/NF_DNA_TABLE.md`. 전체 code label mAP@R은 legacy / tie-aware 두 지표로, A층 축별 AP(object / scene / ambiguous)와 함께 낸다. 투영 통계와 개별 순위도 넣는다. Flickr 축은 provisional이라 보고만 한다 |

## 2. 고정 manifest와 입력 identity (요건 1)

`manifest/NF_MANIFEST_s42.json` **9203455b056c640d4d10894ad92099a1e2aee0562c56ba45c158c6cc3df7433a**.
- 기록에서 만든 것이다. checkpoint 바이트를 hash하고, config는 torch.load로 읽기만 했다. forward는 없다.
- 모든 checkpoint, code, template, cache index 파일(특징, meta, image_ids, opt_train_rows, train_all_rows, train.txt)의 sha256을 고정했다.

| dataset | listed | E* 행 | final 행 | same_as_estar (추출·채점 안 함) | NA |
|---|---|---|---|---|---|
| NUS | 15 | 9 | cibhash 59, cimon 149, hhch 79, mls3rduh 149, oh 199, sdc 99 | bihalf 99, greedyhash 59 | crovca (epoch_004 하나) |
| Flickr | 14 | 9 | cibhash 59, cimon 149, hhch 79, oh 199, sdc 99 | bihalf 99, greedyhash 59, mls3rduh 149 | crovca |

- E*는 NUS가 bihalf 99, cibhash 4, cimon 144, crovca 4, greedyhash 59, hhch 74, mls3rduh 144, oh 139, sdc 54다. Flickr는 bihalf 99, cibhash 4, cimon 69, crovca 4, greedyhash 59, hhch 54, mls3rduh 149, oh 189, sdc 59다.
  - E*는 두 기록(provenance.json `estar`와 P0refit 디렉터리 이름 `_e<E*>`)이 모두 일치한다. 같은 D6 선택에서 나온 기록이라 독립 증명은 아니다.
- 행 규칙은 COCO SRB manifest와 같다. listed 행은 한 번만 추출·채점한다. same_as_estar와 NA 행은 만들지 않는다(G9가 강제한다).
- 모든 checkpoint config가 method / bit 30 / seed 42 / val .1 / val seed 42 / dataset(NUSWIDE, Flickr25k)과 일치한다.
- Bi-half NUS는 D6 검증 선택 matrix에 있어서 포함했다. author-fixed 공식 matrix에는 이 cell이 없다.

## 3. 실행 순서와 gate

runner `run_nf.sh`(1fb0599d)는 CPU 전용이다(CUDA_VISIBLE_DEVICES="", 8 thread, ulimit -v 32 GiB).

1. **실행 전 거부.** 다음 경우 아무 작업도 하지 않고 끝낸다.
   - manifest sha placeholder가 남아 있거나(2)
   - 출력 폴더가 이미 있거나(2)
   - manifest sha가 다르거나(2)
   - 빈 디스크가 2 GiB 미만이거나(2)
   - PIN verify가 실패하면(3)
2. **COCO control을 먼저 돈다(fail-closed, override 없음, 요건 3).**
   - SRB extract14의 CIBHash E*와 final을 새 extractor로 다시 추출한다. q_z, g_z, bits, rows, cache rows, labels, paths가 extract14와 **bitwise로 같아야** 한다.
   - CURRENT / CPD / TC COCO와 함께 새 scorer로 다시 채점한다. 그 값이 SRB_DNA_s42.json(307994c6)의 모든 AP, nDCG, label mAP@R(legacy, tie), unique, 투영 통계와 **정확히 같아야** 한다(bits·pack·packbio 모두). bits A층 AP는 SRB_s42.json(fc74f379)과 정확히 같아야 한다.
   - 하나라도 다르면 exit 4로 멈추고 NUS·Flickr 단계는 시작하지 않는다.
3. **NUS·Flickr 추출.** listed 29행을 추출한다. 각 행에서 입력 sha를 확인하고, train split 행 경계를 확인하고, **state digest가 실행 전후로 같은지** 확인한다(요건 2).
4. **NUS·Flickr 채점**(gate G1–G9, 요건 4):
   - G1: 우리 legacy mAP@R이 저장값(V4 / TCX verify)과 같다(≤ 1e-9).
   - G2: 모든 입력 sha가 예상값과 같고, sidecar의 checkpoint / feature / template sha와 state digest가 맞다.
   - G3: 전체 입력에 대해 `check_same_population`을 통과한다.
   - G4: **query와 gallery label이 모든 입력에서** annotation과 같다.
   - G5: packbio 결과가 100 % 유효하다.
   - G6: 최소 한 baseline에서 pack ≠ bits다.
   - G7: 모든 legacy mAP@R이 독립 구현과 같다(DNA는 evaluation_siglip2, bits는 base_model).
   - G8: 모집단 크기가 맞다.
   - G9: 채점한 baseline 행이 listed 행과 정확히 같다.
5. **표 작성.** 표는 두 AP 정의와 투영 정책 차이를 명시하고, base를 따로 적는다(요건 7). control 기록이 통과하지 않으면 표를 만들지 않는다(4).
6. **실행 후.** PIN을 다시 verify한다(3). 출력 상한 512 MiB를 넘으면 exit 17로 끝나고 출력은 보존한다.

**실패 정책(요건 6).**
- 첫 실패에서 멈추고, 그 단계의 status로 끝낸다. 재시도는 없다.
- 출력은 지우지 않는다. 출력 폴더를 다시 쓰지 않는다(이미 있으면 거부).
- 단계별 timeout은 추출 900 s, 채점 3,600 s, 표 300 s다(kill-after 60).
- 실패하면 원인과 수정안을 먼저 보고하고, 재실행은 별도로 확인받는다.

**PIN·import trace(요건 5).** `PINS_NF.txt`는 **119500e76373b91b242292b7a0870b12cf63b7f223d9068748ea1d4aa9d544f9**(160줄)이다. 실행 전후로 `sha256sum -c` 한다.
- source: dna_nf 도구 전부, srb_common / srb_extract / srb_score, sr_data / sr_score / sr_metrics / sr_axes / sr_text, worktree `dna_utils/*.py`(bio_constraints d523a9a2 포함), evaluation_siglip2, main tree `baseline/**/*.py`. 실제 import 집합보다 넓게 잡았다.
- data: checkpoint 31개(control 2 포함), 특징·meta·image_ids·rows·train.txt(3 데이터셋), template와 우리 code 및 sidecar, extract14 control 파일, SRB / SRB-DNA JSON.
- annotation: lexicon 2개, COCO captions_train2014 / captions_val2014, instances_val2014(범주 이름).
- **제외:** setting1 test.txt와 database.txt. pin된 sr_axes.build_axes가 train / official 분리 assert를 위해 이 ID 목록을 열 뿐이다. NF 도구는 열지 않고, SRB path guard도 이를 거부한다.
- extractor와 scorer는 각 프로세스의 import trace(로드된 모든 모듈 파일의 sha)를 출력에 기록한다.

## 4. 파일과 검증

| 파일 | sha256 앞 8자리 |
|---|---|
| nf_common.py | e0668260 |
| nf_manifest.py | c80be05d |
| nf_extract.py | 08e6539b |
| nf_score.py | e76b9909 |
| nf_table.py | a46ca68d |
| nf_static_check.py | 66932621 |
| run_nf.sh | 1fb0599d |
| make_nf_pins.py | a06c69bc |
| run_nf_mutants.py | 06ad5463 |
| tests/test_nf.py, test_runner.py, conftest.py | 23ef6d80, 11809788, 3c94e208 |
| manifest/NF_MANIFEST_s42.json | 9203455b |
| PINS_NF.txt | 119500e7 |
| static/static_check_20261129.json | 9be8a573 |

- **테스트: 56 passed.**
  - 합성 world 기반: G1–G9와 GC의 양성·음성, extractor plumbing(fake model, real 입력의 sha만 사용), state digest 변경 거부.
  - runner는 사본에 NF_DRY=1로 시험했다: 거부 6종, control fail-closed 2종, 출력 상한, dry 전 경로 35단계 순서(control 3단계가 먼저).
- **변형: observe 39/39 검출(baseline 통과)** → marker 선언(`mutants_nf_markers.json` a3cda800) → final **39/39 검출, 선언 marker 39/39 확인, baseline 통과** (`mutants_nf_final.json` afbed4d1).
  - 변형은 각 조건 전체를 끈다(gate G1–G9 / GC, guard, sha 확인, state digest, runner의 거부·control·상한 등).
  - 모두 scratchpad 사본에서 돌렸고, 실제 폴더는 바꾸지 않았다.
  - 구 코드 battery(25/25)는 기록만 했다.
- **정적 검사: 실제 manifest로 86개 check 모두 pass.** 확인 항목:
  - checkpoint 31개의 bytes sha
  - 특징 / meta / image ids / rows / train.txt / template / 우리 code / sidecar의 sha
  - population 매핑과 split membership
  - 우리 code 3개의 같은 집단과 양쪽 label
  - 행 규칙
  - control 입력과 기대값 JSON의 sha
  - 금지 경로 없음, 출력 폴더 없음

## 5. 관측과 한계
- **/data 원래 학습 cache(읽기 전용 probe, timeout).**
  - NUS `meta.json`은 EIO로 읽히지 않는다.
  - Flickr `meta.json`과 COCO `meta.json`은 읽힌다.
  - Flickr `visual_global.f16.npy`와 `image_ids.json`은 EIO다.
  - 그래서 원래 특징으로는 실행할 수 없고, 대체 특징을 쓴다. 이 패키지는 /data에 쓰지 않는다.
- **baseline 쪽 양성 대조.** NUS·Flickr의 D6 선택값 기록(eval_val_*.json, log.csv, p0_selection_only.json)은 /data에 있어 EIO로 읽히지 않는다. 그래서 COCO처럼 선택값을 재현하는 대조는 할 수 없다.
  - 대신 둘을 둔다: COCO control(같은 도구 경로를 감사된 결과와 bitwise / 정확값으로 대조)과 G7(독립 구현 대조).
  - 대체 특징 때문에 NUS·Flickr의 원래 선택값과 같을 것이라는 보장은 없다. 그렇게 보고한다.
- seed 42 하나, 구간 없음, 사후 탐색 점추정이다. 15 / 14행은 9개 방법의 checkpoint다. 전체 code 검색은 slot 의미 분리의 증거가 아니다. TCX 판정과 scientific_goal_met=false는 그대로다.

## 6. 예상 시간(측정 아님)
근거는 COCO SRB extract14(14 추출 약 80 s), SRB score 81 s, SRB-DNA 재채점 412 s(48 code)다.

| 단계 | 예상 |
|---|---|
| control: 추출 2 + 채점(code 9 + 독립 구현) | 약 3분 |
| NUS 추출 15 / Flickr 추출 14 | 약 2–3분 / 약 2분 |
| NUS 채점 48 code + 독립 구현 | 약 11분 |
| Flickr 채점 45 code + 독립 구현 | 약 3분 |
| **합계** | **약 20–25분** |

출력 예상은 약 60–80 MB다. 상한은 512 MiB, 빈 디스크는 119 GB다.

## 7. 실행 명령(1회, 확인 대기)
```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux \
  /data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh nf_dna_20261129 \
  bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline/dna_nf/run_nf.sh
```
- 출력은 `dna_nf/out_20261129/`다.
- 실행 직전에 확인할 것: PIN verify, manifest sha, 출력 폴더 없음, 다른 채점·학습 프로세스 없음.
- 끝나면 보고할 것: rc, 단계별 rc와 시간, control 결과, G1–G9, 표, 실행 후 PIN, 출력 크기. MODI에 기록한다.

## AMEND1 (2026-11-29 05:29:45 KST) — 감독 groundeddna-7b NF-L1 / NF-L2와 보고 정정 반영 (실행 없음)

**원본 보존.** 고치기 전 파일을 sha를 붙인 이름으로 남겼다.
- run_nf_v1_1fb0599d.sh.preserved
- nf_score_v1_e76b9909.py.preserved
- make_nf_pins_v1_a06c69bc.py.preserved
- PINS_NF_v1_119500e7.txt.preserved
- 이 문서 v1: DNA_NF_PACKAGE_20261129_v1_d8b33b41.md.preserved

manifest(9203455b), 과학 도구(nf_extract, nf_table, nf_common, nf_manifest), 입력은 바꾸지 않았다.

**NF-L1 — production 진입점.** `run_nf_prod.sh`(c5d67777b9fda05ef6b407e12501d6dad9761f16facfbfa032ca91b1d2cf9790)
- 인자를 받지 않는다. 출력은 out_20261129, PIN은 PINS_NF.txt로 고정이다.
- NF_로 시작하는 변수(NF_DRY, NF_DRY_FAIL, NF_PINS, NF_TEST_*, NF_SRC 등)나 SR_SRC가 설정돼 있으면, 값이 비어 있어도 아무것도 실행하기 전에 rc 2로 거부한다.
- run_nf.sh와 nf_size_check.sh의 sha256을 확인한다.
- run_nf.sh를 `env -i HOME PATH=/usr/bin:/bin LANG=C.UTF-8 TZ=Asia/Seoul`로 실행한다. 그래서 PYTHONPATH나 자원 변수 같은 상속 환경이 run에 닿지 않는다.
- 제거한 변수의 이름만 기록하고, 값은 기록하지 않는다.
- run_nf.sh의 dry/test 경로는 scratch 복사본에서만 쓴다.
- SR_SRC의 비정상 module 경로는 원래도 production_modules()가 계산 전에 거부했다. 이것을 과학적 우회가 성공한 사례로 주장하지 않는다.

**NF-L2 — 출력 크기 측정.** `nf_size_check.sh`(8da75c64410b5ee2993fceb5ef9c167e120442f8550f1d515f7b5c3b939b4d2f)
- du의 rc를 직접 검사하고, 값이 비어 있지 않은 음이 아닌 정수인지 확인한다.
- 측정 실패나 잘못된 cap 인자는 rc 18, cap 초과는 17이다. 어느 경우든 출력은 보존한다.
- 모든 경우에 `[nf] size_check du_rc=… bytes=… cap=… rc=…` 한 줄을 남긴다.
- run_nf.sh(75ef2bbb153459cace216dac542164898b1b5172b6f896fd15a2403e76f01762)는 마지막에 이 rc로 끝나며 `[nf] final rc=…`를 남긴다.

**회귀 검사**
- tests 80 passed(기존 56 + 새 tests/test_prod.py 24).
  - 실제 wrapper는 실행하지 않았다. 복사본에서 HERE/CORE/SIZE와 sha 줄만 stub으로 바꿔 시험했다.
  - 크기 검사 사례: du nonzero / 빈 값 / 숫자 아님 / 음수 / 공백 포함, cap 이내 / 초과, 잘못된 cap.
- 변형 검사 5/5 검출(`mutants_nf_l1l2.json` 0e9a50ed6117fe1f297317ffca8dd81ad685784cd5b46c55b7e6dd17a1af5760). 결함 없는 복사본은 24 passed였다.
  - M1 변수 거부 제거, M2 env -i 제거, M3 du rc 검사 제거, M4 숫자 검사 제거, M5 runner의 size rc 무시.

**새 PIN.** PINS_NF.txt 7b5ebe61790feb4f67ba534faf8c672b92248fa0515be2008a9d871bfa19c156
- 162개다(v1 160개 + run_nf_prod.sh, nf_size_check.sh).
- hash가 바뀐 기존 항목은 run_nf.sh, nf_score.py, make_nf_pins.py 3개뿐이다. `sha256sum -c` OK.

**보고 정정**
- nf_score.py의 결과 문자열을 'G1-G9'로 고쳤다.
- static 보고 표현을 고친다. "86개 모두 pass" 대신 "boolean gate 84개 true + 원래 cache probe 관측 2개"로 쓴다(static_check_20261129_v2.json, 현재 manifest로 다시 돌린 결과).
- state digest가 보장하는 것은 state_dict 항목뿐이다. 비영속 buffer까지 전부 검사했다는 포괄적 문장은 쓰지 않는다. 감독은 이번 고정 baseline source에서 persistent=False 등록을 발견하지 않았다.
- 공식 test의 접근 범위를 정확히 적는다.
  - 상속된 sr_axes.build_axes가 test.txt / database.txt의 ID를 split이 겹치지 않는지 확인하는 데 쓴다.
  - Flickr 대체 특징 파일은 전체를 읽지만, manifest에 적힌 train 행만 forward하고 채점한다.
  - 공식 test 지표, 선택, gate로는 쓰지 않는다.

**실행 명령 (1회, 확인 뒤).**
`GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux /data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh nf_dna_20261129 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline/dna_nf/run_nf_prod.sh`

계약은 그대로다.
- COCO 대조가 실패하면 NF는 시작하지 않는다.
- 첫 실패에서 멈추고, 출력은 보존하며, 자동 재시도는 없다.
- 실행 전후에 PIN을 확인하고, 출력 상한은 512 MiB다.
- 단계별 rc와 시간, 최종 표를 보고한다.
- T2C 실행과 겹치지 않게 돌린다.
