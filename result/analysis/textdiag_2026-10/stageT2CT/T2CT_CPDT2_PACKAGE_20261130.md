# T2CT CPD-T2 9 실행 패키지 (2026-11-30 02:11:13 KST, 제출, 실행 전; CUR-T2와 별도 단계)

**요청.** 이 패키지에 대한 감독 기술 확인과, **CPD-T2 9 cell 한 번**(사후 T2 검사 포함)에 대한 소진형 허가를 요청한다. CUR-T2 허가와는 따로다.
- 범위 밖
  - CUR-T2 9(별도 패키지 `T2CT_CURT2_PACKAGE_20261130.md`)
  - G-reuse / CTRL, 추출, 채점, e004·e019·e044·e059 값 읽기
  - 다른 seed·dataset·endpoint, 재시도, source 재적용
  - official·sealed test, concat, student router 5a, 자동 채택
- CURRENT base와 CPD base는 섞지 않는다. 이 arm의 base는 TCX BASE(XB) 9개뿐이다.
- 이 패키지를 준비하며 학습·추출·채점·실데이터 forward는 하지 않았다. scientific_goal_met=false.

**근거**
- PREREGISTRATION_T2CT.md 74d5679a
  - §2: CPD-T2 = CPD(ds, s) + flag, stop 59. CPD-B = TCX BASE N59 9개 재사용. "CPD-T2는 자기 gate(G-off, G-mech)를 통과하면 별도 단계로 진행할 수 있다."
  - §3 G-reuse
- AMEND1 05b334da F1
- gate 1 완료
  - GATE1_OK 77bfb059
  - G-off: CPD Flickr s42가 11-24 CPD를 재현했다.
  - G-mech: CPD Flickr s42 + flag가 harness 23/23을 통과했다.
- 감독 groundeddna-ff 준비 지시(11-29 23:20)
  - CPD 자기 base 명령에서 같은 flag만 바뀐다.
  - 공통 도구는 재사용할 수 있다.
  - 범위·출력·permit 소진은 분리한다.

**PIN.** `stageT2CT/PINS_T2CT_CPDT2.txt` **a5f57e1ed4c73994c0bace89d6db2c8ebc0c8db35b2e90bcaa4b03945977bde5**, 318줄. 내가 따로 `sha256sum -c`를 돌려 rc 0을 확인했다.
- builder: `make_t2ct_t2_pins.sh CPDT2`(fbc4a3ee, CUR-T2와 같은 builder, PINS_OK 02:10:2x)
- 들어 있는 것
  - gate-1 PIN의 .py 전체와 gate-1 증거 7개
  - 명령 21 + 29
  - base manifest가 나열한 base 파일 54개와 base 기록(GREUSE_MANIFEST)
  - cache와 CLIP snapshot
  - 도구·test, manifest 5개, CUR-T2와 같은 채택 검증 증거(battery run 1, 집중 검사, run 1 test 사본과 diff, builder mutant 기록, 취소된 run 2 기록)
  - 구성 확인: TCX BASE run 파일 54, CUR-B run 파일 0, `out/curb` 파일 0, GREUSE_MANIFEST 1
- CUR-B 증거는 넣지 않는다. 이 arm은 CUR-B에 의존하지 않는다.

## 1. cell과 결속
| 조합 | tag | 명령 sha256(앞 16자) | base = 자기 seed TCX BASE run (11-28) | P |
|---|---|---|---|---|
| COCO s42 | td1_coco_V6c1fK64apG0PSLT10W15CPDT2_N59_s42 | 07a52cd92b0c1520 | 261128+mscoco_…CPDXB_N59_s42 | e044 |
| COCO s43 | td1_coco_V6c1fK64apG0PSLT10W15CPDT2_N59_s43 | 0ff6921a571a6d50 | 261128+mscoco_…CPDXB_N59_s43 | e044 |
| COCO s44 | td1_coco_V6c1fK64apG0PSLT10W15CPDT2_N59_s44 | 0158d38d0ba14859 | 261128+mscoco_…CPDXB_N59_s44 | e044 |
| NUS s42 | td1_nus_V6fK64apG0PSCPDT2_N59_s42 | f71e4225dff92119 | 261128+nuswide_…CPDXB_N59_s42 | e009 |
| NUS s43 | td1_nus_V6fK64apG0PSCPDT2_N59_s43 | 2a5639ef324ffbe5 | 261128+nuswide_…CPDXB_N59_s43 | e009 |
| NUS s44 | td1_nus_V6fK64apG0PSCPDT2_N59_s44 | 598f112619d0075f | 261128+nuswide_…CPDXB_N59_s44 | e009 |
| Flickr s42 | td1_flickr_V6fK64apG0PSCPDT2_N59_s42 | f838bad2ce8bed4c | 261128+flickr25k_…CPDXB_N59_s42 | e009 |
| Flickr s43 | td1_flickr_V6fK64apG0PSCPDT2_N59_s43 | b617e9d9ba46db9e | 261128+flickr25k_…CPDXB_N59_s43 | e009 |
| Flickr s44 | td1_flickr_V6fK64apG0PSCPDT2_N59_s44 | ffc4969971366e88 | 261128+flickr25k_…CPDXB_N59_s44 | e009 |

- **명령은 TCX BASE(XB) 자기 seed 명령에 `--codon_input_mix top2_weighted`만 더한 것이다(tag 제외).**
  - `gen_t2ct.py --check` 116/116이 조합마다 "CPDT2 = TCX BASE (XB) + flag except the tag"를 검사한다.
  - 그대로인 것: `--routing_plan_detach_pool`, `--stop_after_epoch 59`, `--epoch 60`, `--lr_schedule_horizon 60`, Sinkhorn COCO 45 / NUS·Flickr 10(9개 파일에서 확인)
- endpoint: P = COCO e044 / NUS·Flickr e009, L = e059, 서술용 e004와 COCO e019. best epoch 선택은 없다. 값을 읽지 않는다.
- **base manifest** `manifests/T2_BASE_MANIFEST_CPDT2.json` **506f0013cdea00653cd0038484c37f56aa425e0921711860b1ae898fef1eaa69**
  - base = GREUSE_MANIFEST.json(18f533c4, complete)의 9개 TCX BASE run
  - base 파일은 entry마다 6개, 합계 54개다(args.txt, log.csv, e{P}·e059 checkpoint와 sidecar).
  - preflight는 그 sha가 G-reuse manifest에 기록된 sha와도 같은지 본다.
  - arm 규칙
    - 바뀌는 공유 key는 없다.
    - 새 key는 정확히 `codon_input_mix` = top2_weighted 하나다(XB args는 flag 적용 전 tree에서 만들어져 이 key가 없다).
    - base 값은 `routing_plan_detach_pool` True다.
    - base에 `codon_input_mix`가 없어야 한다.
- 실제 근거: gate-1 G-mech run(바로 CPD-T2 Flickr s42의 5 epoch 판)의 args를 TCX BASE Flickr s42 args와 비교했다. stop과 tag만 맞춘 복사본에서 이 규칙의 모든 항목이 통과한다(test `test_real_cpdt2_args_rule_on_the_gate1_mech_run`).

## 2. 실행 명령과 launcher
```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux \
  bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh t2ct_cpdt2_20261130 \
  timeout --kill-after=120 28800 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/run_t2ct_t2.sh CPDT2 "<G0> <G1> <G2> <G3> <G4> <G5>"
```
- launcher, GPU 선택, canonical 기록 방식은 CUR-T2 패키지 §2와 같다. 출력은 `out/cpdt2`, 기록은 `stageV8/r7_checks/tmux/t2ct_cpdt2_20261130.{cmd,log,status}`다.
- CUR-T2와 동시에 돌지 않는다. 둘 다 GPU 6개를 쓰고, runner가 실행 직전에 6개 모두 유휴인지 검사한다. 실행 순서는 감독이 정한다(제안: CUR-T2가 끝난 뒤).

## 3. 단계와 시간 상한 (runner `run_t2ct_t2.sh` b96f5af8, CUR-T2와 같은 파일)
- CUR-T2 패키지 §3 표와 같다. 다른 점은 셋이다.
  - CUR-B 증거 단계(preflight 3)를 건너뛴다. CUR-B 증거 파일이 없어도 CPD-T2는 진행되고, CUR-T2는 거부된다(test `test_runner_cpdt2_does_not_read_the_curb_evidence`).
  - T2 preflight는 `--arm CPDT2`로 돈다. base 기록 = GREUSE_MANIFEST(manifest sha와 같아야 함, complete, entry마다 run·tag가 같고 base 파일 sha가 기록과 같음).
  - T2 gate도 `--arm CPDT2`다.
- 실패 정책, rc 표, 한 번 실행은 CUR-T2와 같다.

## 4. 시간·공간 추정과 근거
- 근거: TCX BASE N59 9개를 11-28에 같은 6-cell 부하로 실측했다. COCO 3306–3548 s, NUS 3568–3614 s, Flickr 1730–1786 s.
- 같은 recipe + flag의 gate-1 비율은 top2 / top1 = 155 / 145 s다.
- 예상(환산, 측정 아님)
  - COCO ≈ 3.6–3.8 ks, NUS ≈ 3.8–3.9 ks + Flickr ≈ 1.9 ks
  - wall ≈ 5.8 ks ≈ 1.6 h, preflight·gate·PIN 포함 약 1.7 h
  - 최악 약 6.9 h, 바깥 상한 28800 s
- 디스크: 9 × 약 815 MB ≈ 7.3 GB, 하한 38432 MiB. CUR-T2가 먼저 끝나면 /home 여유는 지금보다 약 7.3 GB 줄어든 상태다(지금 103119 MiB, 02:09).

## 5. T2 사후 검사
- CUR-T2 패키지 §5와 같은 checker, 같은 36항목이다. args 항목만 arm 규칙을 따른다.
  - 새 key = 정확히 `codon_input_mix` 하나이고, 값은 top2_weighted다.
  - 공유 key는 save 경로 셋 / date / tag 말고 모두 같다. 바뀌는 key는 없다(`routing_plan_detach_pool` True 포함).
  - seed s / split 42 / stop 59가 두 파일 모두에서 성립한다.
- NOT ESTABLISHED이면 그 데이터셋·seed의 CPD-T2 − CPD-B 비교는 P와 L 모두 NOT ESTABLISHED다. 재실행, 대체, 임의 baseline 추가 학습은 없다.

## 6. 검증 결과
- CUR-T2 패키지 §6과 같은 검증 증거다(같은 runner b96f5af8 / checker 1eb95288 / test 367365de / builder fbc4a3ee).
  - battery run 1 77/80, 놓친 3개의 집중 검출 3/3, 최종 test 정상 baseline 187 passed
  - builder test 14 passed, builder mutant v4 7/7
  - 취소된 run 2는 근거로 쓰지 않는다.
  - test는 두 arm을 모두 돈다.
  - 합성 gate·preflight test는 `syn` fixture로 CURT2와 CPDT2를 각각 돈다.
  - runner 성공 경로, COCO cell 실패, CPD-T2 manifest 규칙 위반 → rc 9는 CPDT2로 시험했다.
- 실제 base manifest preflight(CPDT2): PASS
  - base 기록 binds 항목도 통과했다. base 파일 54개의 sha가 G-reuse manifest의 기록과 같다.
- import closure(정적, 이 PIN 기준)
  - 학습 경로: 28개, 미pin 0, 불일치 0(`IMPORT_CLOSURE_cpdt2_20261130.json` f611a21d)
  - T2 도구 경로: 10개, 미pin 0, 불일치 0(`T2_TOOL_CLOSURE_cpdt2_20261130.json` 3b2d855e)

## 7. 출력 목록
- `stageT2CT/out/cpdt2/` 아래: CUR-T2와 같은 파일 목록(T2_OK.json의 `curb_evidence_sha256`은 null)
- run dir 9개: `/home/yschoi/GroundedDNA/result/<date>+{mscoco,nuswide,flickr25k}_setting1_<CPDT2 tag>+bs+64+e+60+proj_lr+0.001`
- tmux 기록: `stageV8/r7_checks/tmux/t2ct_cpdt2_20261130.{cmd,log,status}`

## 8. 한계와 위험
- CUR-T2 패키지 §9와 같다(COCO `/data` 링크, top2 속도, tensor 비교 없음, val txt 미검사).
- TCX BASE run 9개는 base이자 G-reuse 기준이다. 채점이 끝날 때까지 바꾸거나 지우지 않는다.
- XB run은 11-28 tree(flag 적용 전)에서 학습했다.
  - 적용 전 shared tree(= T2CT snapshot base)의 핵심 5개 파일(config, dataloaders, loss, model, train)은 PINS_TCX와 바이트가 같다(사전 등록 §3 G-reuse, 11-29 확인).
  - 적용 tree와의 차이는 T2CT source diff뿐이다(flag 추가, 기본값 top1; G-off가 top1 경로의 재현을 Flickr s42 epoch 0–4에서 확인).
  - 재사용 기준군이 새 top1 추출기와 같은 code를 내는지는 G-reuse bridge(채점 패키지)가 따로 판정한다. 그 bridge가 실패하면 CPD 비교를 멈춘다.
