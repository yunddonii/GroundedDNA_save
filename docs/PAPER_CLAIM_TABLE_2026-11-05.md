# 논문 주장 표 (초안, 2026-11-05)

감독 지시(`decision_d1_completed_v1_conditional_20261105` §6)로 만든 작업 문서다. 새 실험 결과나 모델 채택이 아니다. 숫자는 승인된 요약 파일에서 옮겼고, 3 seed validation 값이다. 공식 test 값은 넣지 않았다. V1이나 공식 평가가 끝나면 고친다.

대상 설정: COCO T10W15 N44, NUS base N9, Flickr base N9. 모든 값은 최종 BIOG 기준이다.

**현재 상태 (2026-11-09 01:10 KST 확정; 감독 완료 결정 decision_official_r1_r2_completed_20261109 b2058c72, 확정 종합 official_evaluation_followup_20261109 d6e46c41):** R1+R2 공식 평가는 정상 완료됐다(실행 rc 0, 비교 완결). 사전 검색 floor 통과는 0 / 3이다. 고정 CURRENT 선택을 유지하며, 원래 contribution 전체는 미충족이다. 아래 11/5–11/7 문단의 "공식 평가 미승인·미실행"은 당시 상태 기록이다. 공식 값은 이 문단과 아래 갱신 표시에만 적는다.
- **승인과 실행:** 2026-11-08 사용자 결정(R1+R2)과 감독 범위 해제(decision_official_r1_r2_r3_20261108, 42dc2069)에 따라 r3를 한 번 실행했다(2026-11-08 22:27:37 KST 시작). 마감 뒤의 별도 후속 평가이며 11/7 마감 결론에 소급하지 않는다. CURRENT 선택은 그대로다.
- **R2 (NUS·Flickr, ON만): 완료, 둘 다 floor 미달.** 9 baseline × 3 seed 비교가 끝났다. mAP@5000은 NUS .8065 ± .0037 vs OH .8049 ± .0022(+.0016, floor .8149)이고, Flickr .8438 ± .0034 vs OH .8379 ± .0072(+.0059, floor .8479)다. 가장 높은 평균을 유의한 우위로 쓰지 않는다. 전체 pair 충돌은 OH의 1.31배(NUS)와 2.15배(Flickr)이고, U/N도 OH보다 낮다. 두 split 모두 개발 중 노출되어 독립 holdout이 아니다. OFF가 없어 공식 ON − OFF는 판단하지 않는다.
- **R1 (COCO) 완료 (2026-11-09 01:00:10 KST, runner rc 0, terminal_compare_coco.json c6184bb1): floor 미달.** CURRENT ON .7777 ± .0049는 10개 중 3위다. CROVCA .8148 ± .0180과 SDC-paper .8106 ± .0034보다 낮고, 최고 baseline과의 차이는 −.0371, floor는 .8248이다. pair 충돌은 .00155로 CROVCA(.00571)와 OH(.00297)보다 적지만 SDC-paper(.00076)와 CIBHash(.00012)보다 많다. U/N은 .199다. 길이 15, record status ok, GF 교차 확인 차이 0, 9 baseline × 3 seed를 모두 확인했다. 쓸 수 없는 말: COCO 공식 검색에서 baseline보다 낫다, 충돌을 해결했다.
- **COCO 충돌의 비교 대상별 차이:** COCO ON pair 충돌은 CROVCA의 .27배, OH의 .52배로 적지만, SDC-paper의 2.03배이고 CIBHash의 12.71배다. SDC-paper는 COCO에서 평균 검색·U/N·pair 세 지표 모두 ON보다 좋다. 비교 대상과 데이터셋에 따라 방향이 달라서, 충돌 우위나 전반 우위를 주장하지 않는다.
- **COCO ON / OFF (시스템 대조):** BIOG mAP@5000은 ON .7777 ± .0049, OFF .7079 ± .0184다. 표기는 "고정된 text-guided 최종 시스템 vs W-matched OFF 시스템: +.0699"로 한정한다(seed별 +.0962 / +.0569 / +.0565). pair 충돌은 OFF보다 약 71 % 낮다(.00155 vs .00538). OFF는 router·centering·distillation도 달라서 텍스트 단일 요인 효과가 아니다(clarification_official_coco_control_20261109). query·DB 제약 준수는 각 run 1.0이고 projection 실패는 0이다.
- **이제 쓸 수 있는 말:** 세 데이터셋에서 최종 동조건 비교(15nt, global-first, R 5000, 9 baseline × 3 seed)를 완료했다. **쓸 수 없는 말:** 최고 baseline보다 일관되게 우수하다, 충돌을 해결했다, 처음 정한 contribution을 모두 달성했다.
- **바뀌지 않는 것:** 공식 검색 결과는 refit 코돈의 의미 해독, 미관측 조합 일반화, label 미공유 조건부 충돌을 입증하지 않는다. 아래의 미측정·미입증 표기는 그대로 둔다. 11/7 final_report의 당시 미실행 기록도 그대로 둔다.

**현재 효력 (`decision_pcr_completed_selection_20261105`, `decision_validation_gaps_20261105`):** 이 설정을 제출용 recipe로 선택 동결했다. 현재 근거상 최선의 보유 recipe라는 뜻이고, 목표 달성이나 refit 산출물 검증 완료를 뜻하지 않는다. 공식 평가(COCO terminal encode·score, R2)는 승인되지 않았다 [2026-11-09 갱신: 이 문장은 당시 상태다. 공식 평가는 11/8에 승인되어 실행됐다. 위 "현재 상태" 문단 참조]. COCO refit 학습은 그 뒤 별도 승인을 받아 완료됐고(2026-11-05 23:16 KST) 학습 산출물일 뿐이다(2026-11-07 문구 정정). 명세는 `frozen_recipe_and_evidence_manifest_20261105.txt`에 있다.

**마감 범위 (`decision_deadline_scope_20261106`, 2026-11-06 18:57 KST 반영):** 공식 평가는 여전히 미승인이다. 승인 없이 11/7 00:00 KST에 도달하면 이 설정을 현재 검증 근거상 최선의 고정 recipe로 정리하고, 전체 목표를 완전히 만족한 후보는 확보하지 못했다고 결론 낸다. 공식 평가는 미실행·미검증으로 남으며, 미승인은 봉인 유지 선택과 다르다. 쓸 수 있는 강점: validation 검색 ON − OFF 개선, codon AP ON > OFF 12 / 12 축·36 / 36 seed-축, DB validity 9 / 9. 함께 적을 약점: 낮은 절대 요소 추론 신뢰도, NUS action 예외, 조합 일반화 불확정, augmentation·local false negative 미해결, refit 의미 근거와 공식 비교 미확인. S4 개선만으로 전체 목표 달성을 주장하지 않는다.

**PFK / FK 비교 (2026-11-06 21:55 KST 감독 판정 반영, validation, seed 42):** frozen routing 설정(raw caption anchor, routing 경로의 whitening·text adapter 우회, ε ×.15, teacher gradient 차단)을 CURRENT(FK)와 Pair BCE + Uncertainty(PFK)에 더한 screen은 둘 다 0 / 3, advance 0 / 3이다 (`SUMMARY_PFK.md` 792b5f4a, decision_pfk_completed_selection_20261106 (4fb940b7)). 이 설정은 공통 최종 후보에서 철회하고 CURRENT를 유지한다. 이 표의 어떤 주장도 바꾸지 않는다. 제한적 관찰로 보존: PFK는 CURRENT 대비 U/N +.195 / +.176 / +.186, 전체 pair 충돌 −68.8 / −68.1 / −72.4 %, P(충돌 | label 미공유) −49.4 / −71.5 / −42.8 %이고, PCM1 대비 AP와 own lift가 12/12축에서 올랐다. 미충족: 행동 AP −.0885 / −.0383 / −.0555, COCO 검색 −.0490, 그 외 own·near 손실. 작은 미달이나 목표 달성으로 쓰지 않는다. 주장 불가: 단일 dense key의 인과 효과, grounding 개선, 통계적 상호작용, PCME++ 전체의 성공이나 기각, augmentation과 local false negative의 해결. S4나 U/N 상승만으로 채택하거나 contribution 달성을 주장하지 않는다.

**마감 결론 (기준 시각 2026-11-07 00:00 KST, 2026-11-07 00:01 KST 반영):** 사용자의 공식 평가 답은 자정까지 오지 않았다. 답이 없는 것은 봉인 유지 선택도 실행 승인도 아니다. 근거: decision_deadline_scope_20261106 (d375dac4), decision_pdv_preparation_scope_20261106 (fdb678a4). 모델 선택: CURRENT(COCO V6c1fK64apG0PSLT10W15 N44/e044; NUS, Flickr V6fK64apG0PS N9/e009; seeds 42/43/44; global-first BIOG 15 nt)를 현재 검증 근거상 최선의 고정 recipe로 정리한다. 전체 목표를 완전히 만족한 후보는 확보하지 못했다. 충족: caption 없는 15-nt 생성(validity 1.0, opt_train DB 코드 9/9 범위), VLM caption을 쓴 label-free 학습. 제한: validation 검색 ON−OFF 개선은 있으나 최종 동조건 baseline 비교는 미완료; local codon AP ON>OFF 12/12 평균 축, 36/36 seed 축이지만 절대 요소 추론 신뢰도는 낮음; NUS 행동 축의 한 염기 차이 공유 lift는 1.36으로 무작위 1보다 높지만 OFF 1.53보다 개선되지 않음; COCO 행동 축은 caption 배치를 따라 이동하지 않음. 미충족: 코드 충돌 해결, augmentation과 local false negative 해결. 미입증: 미관측 조합 일반화. 미실행·미검증: 이번 COCO terminal encode·score와 R2 동조건 비교(NUS·Flickr 공식 split은 과거 개발 중 노출되어 독립 holdout으로 재해석할 수 없다). COCO refit은 학습 산출물 준비 완료일 뿐 validation 의미 성능을 승계하지 않는다. S4 개선만으로 목표 달성을 주장하지 않는다. 마감 시 진행 중: 사용자 지시로 추가 실행 중인 PDV/CDV(Dense Slot Values, seed 42)는 INCOMPLETE이며 성능 FAIL이 아니다. 이 결론에 쓰지 않았고, 끝나면 별도 후속 결과로 검토하며 마감 안의 달성으로 소급하지 않는다.

**최종 판단 (2026-11-07 00:15 KST 반영):** 최종 보고 final_report_20261107 (d760b8fb), 기준 시각 2026-11-07 00:00 KST: CURRENT를 마감 시점의 최종 고정 recipe로 선택하되 전체 contribution은 미충족이다. 원래 목표가 완성됐다는 뜻이 아니다. 신규 실험·seed·튜닝·조합·재학습은 시작하지 않는다. 범위 구분: COCO refit 학습은 승인받아 2026-11-05 23:16 KST에 완료된 학습 산출물이고 validation 의미 성능을 승계하지 않는다. APPROVAL_FILE에는 refit 줄만 있고 공식 접근 승인은 없다. 이번 COCO terminal encode·score와 R2는 미승인·미실행이다. NUS·Flickr 공식 split은 과거 개발 중 노출됐다. 사용자 무응답은 승인도 봉인 유지 선택도 아니다.

**PDV / CDV 비교 (2026-11-07 00:07 KST 반영, validation, seed 42, 별도 후속 판단):** Dense Slot Values(--routing_key_source packed_dense --patch_value_source dense, key = value = visual_adapter(dense))를 CURRENT(CDV)와 Pair BCE + Uncertainty(PDV)에 더한 seed 42 screen은 둘 다 0 / 3, advance 0 / 3이다 (SUMMARY_PDV 3fa4233dd7f4e17c). 마감 후 끝난 별도 후속 결과이고 마감 결론에 소급하지 않는다. CURRENT의 지위는 그대로이고 공식 평가는 계속 미승인이다. PDV vs CURRENT(COCO / NUS / Flickr): mAP −.0816 / −.0107 / +.0155, U/N +.0410 / +.1564 / +.0409, pair +8.5 / −53.7 / −47.2 %, P(collision given no shared label) +219.0 / −72.7 / −57.2 %, S4 −.2110 / −.0230 / +.0232, action AP −.1330 / −.0841 / −.0605. PFK와 비교하면 S4 이익은 어느 데이터셋에도 남지 않았고, NUS·Flickr에서 전체 충돌 감소는 더 작지만(−53.7 / −47.2 대 −68.1 / −72.4 %) label 미공유 충돌 감소는 같거나 더 크다(−72.7 / −57.2 대 −71.5 / −42.8 %). COCO는 둘 다 늘었다. 행동 해독과 COCO 검색은 회복되지 않았다. PDV − PFK는 두 전체 설정의 비교이며 adapter 단독 효과가 아니다. grounding, 증강 의미 보존, student 일치도는 재지 않았다. 감독 판정 decision_pdv_postdeadline_20261107 (4a4b4e71): retire. 시험한 CDV/PDV 설정을 공통 최종 후보에서 철회하고 CURRENT를 유지한다. 마감 보고서와 별도이고 소급하지 않으며, 그 보고서의 INCOMPLETE를 성능 FAIL로 바꾸지 않는다. 보존할 부분 이득: NUS·Flickr 충돌 감소, CDV의 NUS·Flickr S4 상승, PDV의 Flickr 검색 증가, PFK 대비 NUS·Flickr 조건부 충돌률 약 4.2 / 25.1 % 추가 감소와 Flickr 행동 own lift 약 17.6 % 증가. near-miss로 부르지 않는다.

**PDS 비교 (2026-11-07 15:37 KST 반영, validation, seed 42, 별도 후속 판단):** Plan Detach를 Pair BCE + Uncertainty에 더한 PPD와, CURRENT + Plan Detach에 soft NT-Xent를 더한 SVPD(visual 경로), STPD(text-DNA 경로), SBPD(둘 다)의 seed 42 screen은 모두 0 / 3, advance 0 / 3이다 (SUMMARY_PDS 3d5564d167c43676). 마감 후 새 사용자 지시로 끝난 별도 후속 결과이고 마감 결론에 소급하지 않는다. CURRENT의 지위는 그대로이고 공식 평가는 계속 미승인이다. PPD vs CURRENT COCO / NUS / Flickr: mAP −.0599 / −.0187 / +.0204, U/N +.0302 / +.1224 / +.0540, pair +14.0 / −42.9 / −57.8 %, P(collision given no shared label) +180.6 / +39.2 / −5.3 %, S4 −.1947 / +.1451 / −.0295. SVPD: mAP −.0383 / −.0200 / +.0018, U/N +.0480 / +.1539 / +.1191, pair −27.3 / −51.0 / −59.7 %, P(collision given no shared label) −24.6 / −58.0 / −67.5 %, S4 −.1011 / +.1961 / −.0628. STPD: mAP −.0190 / +.0008 / +.0020, U/N −.0428 / −.0535 / +.0111, pair +37.4 / +9.0 / +12.6 %, P(collision given no shared label) +25.1 / +54.9 / +42.0 %, S4 −.1103 / −.1821 / −.0269. SBPD: mAP −.0370 / −.0194 / −.0246, U/N +.0619 / +.1687 / +.1411, pair −24.7 / −75.1 / −58.5 %, P(collision given no shared label) −22.9 / −72.7 / −51.7 %, S4 −.1833 / +.0347 / −.1128. 쓸 수 있는 말: SVPD와 SBPD에서 이 seed의 충돌이 세 데이터셋 모두 줄었다. 쓸 수 없는 말: soft target이 충돌을 줄인다(local dynamic τ 제거와 Plan Detach가 함께 바뀌었고 분리되지 않았다), 충돌 문제가 해결됐다, Plan Detach가 Pair BCE를 구제한다. 의미 지표는 캡션 어휘에 의존한다.

**SVT 비교 (2026-11-07 22:02 KST 반영, validation, seed 42, 별도 후속 판단):** CURRENT에 soft visual target만 더한 SV(Plan Detach 없음)와 CURRENT에서 local dynamic temperature만 끈 NDT의 seed 42 screen은 둘 다 0 / 3, advance 0 / 3이다 (SUMMARY_SVT 95870adf370c776e). 마감 후 새 사용자 지시로 끝난 별도 후속 결과이고 마감 결론에 소급하지 않는다. CURRENT의 지위는 그대로이고 공식 평가는 계속 미승인이다. 논문 주장으로 쓰지 않는다. 두 설정은 모든 slot의 temperature가 같고 local target만 다르며, 사전 등록한 분리 읽기에서 충돌 감소의 큰 몫은 target 쪽이다 (SV의 감소 중 NDT 단독 몫: pair .24 / .01 / .17, P(collision given no shared label) .33 / −.29 / −.04, COCO / NUS / Flickr). 고정 temperature 단독은 mAP를 세 데이터셋 모두 낮췄고(−.0199 / −.0188 / −.0130), Plan Detach를 빼면 mAP와 S4가 세 데이터셋 모두 낮았다. seed 하나의 기술적 비교이고 검정이 아니다.

**SPT 비교 (2026-11-08 02:33 KST 반영, validation, seed 42, 별도 후속 판단):** soft visual target + Plan Detach에 local dynamic temperature를 유지한 SPT(고정된 loss overlay, 소스 트리 변경 없음)의 seed 42 screen은 0 / 3, advance 0 / 3이다 (stageSPT/SUMMARY_SPT.md 05460ba7e0537746). CURRENT 대비 COCO / NUS / Flickr: mAP −.0121 / −.0175 / −.0156, U/N +.0459 / +.1754 / +.1404, pair −6.6 / −57.1 / −59.7 %, 라벨 미공유 쌍 충돌 확률 −23.0 / −66.1 / −69.1 %, S4 −.1498 / +.1212 / −.0670. 고정 τ 대비 dynamic τ 유지의 mAP 변화는 +.0263 / +.0024 / −.0174로 데이터셋마다 다르다. 논문 주장에 쓰지 않으며 CURRENT는 그대로다. 한 seed이고 검정이 아니다.

**마감 후 결과 감독 검토 (2026-11-08 반영; decision_postdeadline_pds_svt_spt_20261108 34c57ed3d180f6fa):**
- **STPD·SBPD: invalid_implementation.** `_centred_axis_text`(loss_siglip2.py:1132-1142)가 validation-loss 계산 중에도 EMA를 갱신해 validation 캡션 평균이 학습 target에 들어갔다. opt_train만 쓰는 검증 규칙 위반이다. 두 설정의 6 cell은 protocol-contaminated exploratory 결과로 분류한다. 수치는 보존하지만 clean validation 실패나 사용자 가설 반증의 근거로 쓰지 않는다. 위 PDS 단락의 "쓸 수 있는 말"에서 SBPD를 뺀다. 이 seed의 세 데이터셋 충돌 감소를 깨끗한 근거로 말할 수 있는 설정은 SVPD뿐이다. 11-07 공개 노트의 "무시할 만하다"는 철회한다. 9월 stage9 codsoft·anccod도 같은 text 경로를 썼다. 그 run들의 validation 경로는 재검증하지 않았으므로 확정 오염이 아니라 잠재 영향으로 기록한다(이 표에서는 인용하지 않음).
- **PPD·SVPD·SV·NDT·SPT:** 각각 seed 42 screen 0 / 3, advance 0 / 3. 이 고정 설정들은 최종 후보에서 retire한다. 손실함수 계열 전체나 사용자 가설을 반증한 것은 아니다.
- **같은 조건 비교만 읽는다.** SV − NDT는 target 효과, SVPD − SV는 Plan Detach 효과, SPT − SVPD는 온도 효과다. 단일 변경의 효과를 더해 Flickr S4를 설명한 이전 해석은 철회한다(이 조합에서 Plan Detach를 더하면 Flickr S4가 +.0480 올랐다). 온도 복원이 공통 해법이라는 주장도 철회한다.
- **쓸 수 있는 말:** soft visual target 설정에서 이 seed의 라벨 미공유 쌍 충돌도 줄었다(SPT −23.0 / −66.1 / −69.1 %). 따라서 충돌 감소가 모두 유익한 이웃을 쪼갠 결과라고 볼 수는 없다.
- **쓸 수 없는 말:** 같은 요소 → 같은 코돈 정렬이나 코돈 → 요소 해독이 개선됐다(SPT의 action AP와 검색은 세 데이터셋 모두 하락). 총 충돌 하나로 무관한 충돌이 개선됐다(PPD NUS는 총 pair −42.9 %인데 라벨 미공유 쌍 충돌은 +39.2 %). augmentation의 의미 손상 문제를 해결했다(SV·SVPD·SPT는 두 view에 같은 자기 캡션을 써서 이 문제를 시험하지 않았다).
- **영향 범위:** CURRENT 9개와 COCO refit 6개는 두 target 모두 instance라서 이 경로를 쓰지 않는다. 진행 중인 공식 R1+R2 평가에는 영향이 없다.

이력: 11-05 15:16 동결 → 15:36 사용자 지시로 보류, 비교 기준으로 유지 → 위 결정으로 재개.

## 한눈에 보기

| # | 주장 | 상태 | 가장 큰 제한 |
|---|---|---|---|
| 1 | caption 없이 이미지만으로 15-nt 코드 생성 | 성립, opt_train DB 코드에서 실측 | CURRENT의 query, 공식, refit 코드는 미측정 |
| 2 | VLM caption을 쓴 label-free 학습 | 성립 | caption-free baseline과 입력 정보가 다름 |
| 3 | local slot별 의미 공유 | 뒷받침됨 | OFF는 시스템 대조, 단일 요인 효과가 아님 |
| 4 | local codon 하나로 자연어 요소 예측 | 뒷받침됨, 신뢰도 낮음 | 코돈 4개만, 학습 사전 필요 |
| 5 | 가까운 코돈이 같은 요소를 공유 | 부분 | NUS action은 OFF보다 개선되지 않음(무작위보다는 높음), 절대 비율 낮음 |
| 6 | slot 역할이 caption 배치를 따름 | 부분 | COCO action은 이동 안 함 |
| 7 | 전체 코드 검색 성능 | 부분 | 최종 동조건 비교 미완료 |
| 8 | 코드 충돌 해결 | **미해결** | U/N .459 / .546 / .560 |
| 9 | 미관측 조합 일반화 | **미입증** | 표본 부족 |
| 10 | NT-Xent 재설계가 두 목표를 해결 | **주장 불가** | 분리 실험 없음 |

## 항목별 내용

### 1. caption 없는 15-nt 배포
- **쓸 수 있는 문장:** 추론에는 이미지만 쓰고, 5 slot × 3 nt 제약을 만족하도록 투영한 DNA 코드를 만든다.
- **근거:** 알고리즘 제약. CURRENT 9개 run의 opt_train DB 코드에서 validity 1.0, 길이 15를 실측했고 기존 U/N과 pair가 정확히 재현됐다(`stageVG/SUMMARY_VG.md`).
- **공백:** CURRENT의 validation query 코드, 공식 코드, refit 코드는 재지 않았다. COCO T10W15 refit 코드는 아직 만들지 않았고, terminal 평가가 승인되어 실행될 때 확인할 항목이다(compliance 1.0은 결과가 아니라 확인할 목표). NUS·Flickr refit 코드는 기존 GF 채점 기록의 `proj_failed`가 세 seed 모두 [0, 0]이다. [2026-11-09 갱신: COCO refit 코드는 승인된 공식 encode로 만들어졌다. GF 채점에서 query·DB 제약 준수는 각 run 1.0이고 projection 실패는 0이다. terminal 비교(01:00:10 완료)에서 ON·OFF·baseline 33개 기록 모두 길이 15, status ok, canonical ID·label 검사 통과, GF 교차 확인 차이 0이다.]
- **정리됨:** `macro_status_20261101` C절의 "validity 1.0"은 CURRENT 실측 출처가 없어 "15 nt 설계, ON validity 실측 미확인"으로 고쳤다(11-05, 감독 결정). V1, PCT, PCR의 측정값(1.0 / 15)은 CURRENT에 소급하지 않는다.
- **쓰면 안 되는 말:** 모든 최종 출력의 validity 1.0 실측 (terminal 평가 전). opt_train DB 코드의 값을 query, 공식, refit 코드로 옮기는 것.

### 2. 감독 정보
- **쓸 수 있는 문장:** VLM이 생성한 caption으로 학습하며 라벨은 쓰지 않는다.
- **주의:** caption-free baseline과 정보가 같지 않음을 밝히고, OFF와 함께 읽는다.
- **쓰면 안 되는 말:** 완전 비지도 방법과 같은 조건의 비교.

### 3. slot별 의미 공유

| | COCO | NUS | Flickr |
|---|---|---|---|
| S4 | .563 (OFF-W15 −.009) | P1–P3 PASS | P1–P3 PASS, P4 fail |
| 근거 | `SUMMARY_CTLW.md` | `SUMMARY_P15B.md` | `SUMMARY_P15B.md` |

- **쓸 수 있는 문장:** 최종 DNA에서 위치별 의미 연관성이 text OFF 시스템 대조보다 강하게 관찰된다.
- **제한:** OFF에서는 caption으로 학습한 router 등도 함께 빠진다. COCO P1–P4는 3/3 통과했다. Flickr P4는 실패했다.
- **쓰면 안 되는 말:** 텍스트 한 변수의 독립 인과 효과, 특정 routing 기법의 효과, 유의성 검정.

### 4. codon만으로 하는 요소 예측

| AP (primary / slot 2 / action / scene) | COCO | NUS | Flickr |
|---|---|---|---|
| ON | .562 / .664 / .575 / .601 | .427 / .746 / .633 / .518 | .413 / .686 / .526 / .524 |
| ON − OFF | +.109 / +.086 / +.098 / +.135 | +.036 / +.107 / +.048 / +.058 | +.039 / +.062 / +.014 / +.030 |
| 섞은 코돈 대조 | .202 / .300 / .214 / .139 | .131 / .443 / .300 / .159 | .190 / .387 / .258 / .212 |

- **쓸 수 있는 문장:** 네 local codon에서 위치별 학습 사전으로 자연어 요소를 예측할 수 있고, 12개 축 모두 섞은 코돈 대조와 OFF보다 AP가 높다(OFF 비교는 hash 0에서 3 seed 평균 12/12, seed별 36/36).
- **근거:** `SUMMARY_CTLW.md`(COCO), `SUMMARY_DECODING_NEAR.md`(NUS, Flickr), hash 0 재확인은 `stageVG/SUMMARY_VG.md`.
- **제한:** global slot 0은 평가에서 빠진다. 모델별·위치별 사전이 필요하다. 단어 일치는 caption 어휘 기준이며 사람의 시각 판단이 아니다. AP 비교는 hash 고정이 필요하다(tie order 의존). 위 ON과 ON − OFF 값은 hash 0에서 재확인됐다. 가장 작은 차이는 Flickr action으로 평균 +.0143, seed별 최소 +.0051이다. 저장값과 hash 0의 차이는 CURRENT 최대 2.5e-6, OFF 최대 −.0014(Flickr seed 44 primary)다. 고정 hash는 재현성만 주고 AP의 tie 의존 자체를 없애지 않는다. OFF는 시스템 대조다.
- **쓰면 안 되는 말:** 모든 코돈의 자유로운 문장 해독, 높은 절대 의미 정확도.

### 5. 가까운 코돈과 의미

| lift at d = 1 (OFF) | primary | slot 2 | action | scene |
|---|---|---|---|---|
| COCO T10W15 | 1.88 (1.14) | 1.35 (1.30) | 1.88 (1.41) | 1.92 (1.17) |
| NUS | 2.10 (1.60) | 1.63 (1.11) | **1.36 (1.53)** | 2.02 (1.42) |
| Flickr | 2.12 (1.25) | 1.65 (1.21) | 1.74 (1.40) | 1.59 (1.31) |

- **쓸 수 있는 문장:** 12개 축 중 11개에서 한 염기 차이 코돈의 공유 비율이 OFF보다 높다. NUS action은 예외다(lift 1.36으로 무작위 1보다 높지만 OFF 1.53보다 낮다).
- **절대 비율:** P(share | d = 0) .066–.468, P(share | d = 1) .029–.232, P(d ≤ 1 | share) .350–.526.
- **제한:** 사전 등록 판정(단조 3/3 포함)은 COCO base에서 재었고, T10W15는 CTLW의 lift 비교다. P(d | share)와 P(share | d)는 Bayes 항등식으로 연결되므로 독립 실험 두 개로 세지 않는다.
- **쓰면 안 되는 말:** 코돈이 가까우면 대부분 같은 의미, 양방향이 따로 검증됨.

### 6. slot 역할과 caption 배치
- **쓸 수 있는 문장:** 선택 설정에서 텍스트 축 배치를 바꾸어 학습하면 주 객체와 두 번째 축의 위치 의미가 따라 움직인다 (세 데이터셋 3/3 seed).
- **근거:** `SUMMARY_P5W.md`, NUS는 `SUMMARY_P15B.md` 재사용. R[slot4, primary]: COCO 1.113 / .945 / .951, Flickr .704 / .676 / .881, NUS .772 / .441 / .787. NUS는 새 반복으로 세지 않는다.
- **제한:** 네 축을 함께 바꾼 개입이라 요소별 독립성은 분리하지 못했다. COCO action은 slot2 R −.005 / −.654 / −.266으로 이동 근거가 없다. 다른 축의 이동은 사전 판정이 아닌 기술적 관찰이다.
- **쓰면 안 되는 말:** 모든 축의 P5 성공.

### 7. 검색
- **Validation mAP@R:** COCO .6145, NUS .6930, Flickr .7382. COCO는 OFF-W15 .5180 대비 +.0965(seed별 +.1073 / +.0904 / +.0917).
- **NUS·Flickr BIOG OFF:** NUS OFF .6485 ± .0041, ON − OFF +.0444 ± .0035(seed별 +.0438 / +.0413 / +.0482). Flickr OFF .6993 ± .0059, ON − OFF +.0389 ± .0042(+.0431 / +.0347 / +.0389). 고정 validation query → opt_train DB, 최종 BIOG이고 `stageVG/SUMMARY_VG.md`에 있다. OFF는 시스템 대조라 텍스트 단일 요인 효과로 쓰지 않는다. 참고로 투영 전(RAW) 값은 NUS .702 vs OFF .660, Flickr .748 vs OFF .707이다(`MODI_PROJECT_LOG.md`). BIOG 값과 섞어 쓰지 않는다.
- **공식 test:** NUS·Flickr는 개발 중 이미 노출되어 독립 holdout이 아니고, 최고 30-bit baseline을 넘지만 내부 +.01 목표에는 못 미쳤다. COCO는 읽지 않았고, 허용되더라도 사용자 결정과 감독의 범위 승인 뒤 단회뿐이다. [2026-11-09 갱신: 승인 후 COCO를 한 번 읽었고 R1+R2가 모두 완료됐다. floor 통과는 0 / 3이다. COCO는 최고 baseline CROVCA보다 −.0371로 10개 중 3위이고, NUS와 Flickr는 OH보다 +.0016, +.0059 높지만 floor에는 못 미쳤다. 맨 위 "현재 상태" 문단 참조.]
- **쓰면 안 되는 말:** SOTA, 최종 동조건 비교 완료, OFF 대비 향상이 기존 방법 대비 우위라는 뜻.

### 8. 코드 충돌 (미해결)

| | COCO | NUS | Flickr |
|---|---|---|---|
| U/N (BIOG) | .459 | .546 | .560 |
| pair collision | 1.58e-3 | 1.13e-3 | 1.86e-3 |
| singleton 비율 | .348 | .432 | .451 |
| 잃은 코드 몫: tuple / codon / projection | .91 / .07 / .02 | .86 / .11 / .03 | .80 / .17 / .03 |

- **쓸 수 있는 문장:** 충돌은 남아 있고, 중복 행의 대부분은 이미 5-codeword tuple이 같으며 투영의 몫은 2–3 %다.
- **근거:** `SUMMARY_COLLISION.md`. 실패한 개선 시도는 `macro_status_20261101` D절에 있다.
- **제한:** validation DB에는 같은 조건의 baseline 비교가 없다. 공식 코드 위의 비교는 같은 이미지 확인이 통과할 때만 성립한다(공백 표 R1, R2). U/N은 N에 따라 달라지고 pair와 다른 지표다. 같은 코드에는 의도된 압축도 섞여 있다. 슬롯 의존성 배율과 H2 차이는 기술통계다.
- **쓰면 안 되는 말:** 충돌 해결, 모든 중복이 오류 또는 의미적 성공, "회수 가능한 bits".

### 9. 미관측 조합 (미입증)
- **근거:** `SUMMARY_COMP.md`. 미관측 이미지가 데이터셋별 8 / 7 / 8개로 최소 30에 못 미치고, 요소 일치 지원은 0으로 최소 10에 못 미친다. 판정은 INCONCLUSIVE. T10W15의 COMP는 없다.
- **조치:** 충분한 표본이 없으면 기여에서 빼고 미입증으로 쓴다. 기준을 낮추지 않는다.
- **쓰면 안 되는 말:** compositional generalization 달성. global codeword가 다른 쌍의 분석은 이 검증을 대신하지 못한다.

### 10. NT-Xent 재설계 (주장 불가)
- **현황:** FNE-LEO는 seed 42에서 NUS·Flickr S4를 올렸지만 3개 데이터셋 모두 screen을 통과하지 못했다. 고정 h 세 시도도 모두 실패했다. V1(첫 입력 clean)도 seed 42에서 0/3이다(`stageV1/SUMMARY_V1.md`). pair는 NUS −18.9 %, Flickr −11.8 %, COCO +10.0 %이고 U/N 이득은 모두 +.010 미만이다. 라벨을 공유하지 않는 쌍의 충돌률은 COCO −16.9 %, NUS +4.7 %, Flickr +10.2 %라서, NUS·Flickr의 전체 pair 감소를 무관한 충돌의 개선으로 쓰지 않는다. PCM0·PCM1(같은 입력에 caption 관계 기반 pair BCE)도 seed 42에서 0/3이다(`stagePCM/SUMMARY_PCM.md`). 의미 지표가 미달이다. 다만 codeword tuple U/N은 .51 / .62 / .63에서 .80–.95로 크게 올랐고, 그 이득의 상당 부분이 codeword → codon 단계에서 사라진다. 한 묶음의 변경이고 seed 하나라 원인을 특정하지 않는다. 새 손실의 힘을 첫 배치 기준으로 맞춘 PCS도 0/3이고 의미 지표가 회복되지 않았다(`stagePCS/SUMMARY_PCS.md`). 이것으로 힘 크기가 무관하다고 말할 수는 없다. 사후 분석에서 codeword 단계 AP도 CURRENT보다 낮았는데(`stagePCS/APPENDIX_CODEWORD_AP_POSTHOC.md`), 이는 코돈 단계보다 앞선 의미 약화를 뒷받침할 뿐 모든 코돈 mapping의 상한이나 유일한 원인은 아니다. text 경로만 바꾼 PCT도 0/3이지만 S4가 +.155 / +.162 / +.179로 올랐고 코돈 AP는 거의 유지됐다(`stagePCT/SUMMARY_PCT.md`). near는 세 데이터셋 모두 미달이고, COCO는 검색도 미달이다. 판정 규칙이 평가와 같은 어휘를 쓰므로 caption 기준의 향상이며, 시각적 사실의 독립 검증이 아니다. PCT를 seed 43·44로 반복한 PCR에서는 3-seed 평균 screen이 0/3, advance 0/3이고 통과한 seed도 없다(0/9, `stagePCR/SUMMARY_PCR.md`). 그래서 PCT/PCR은 공통 최종 모델 후보에서 뺐다. 정상 완료된 기준 미달이고 구현 오류가 아니다. 부분 효과로 S4가 9쌍 모두 올랐고(평균 +.095 / +.097 / +.176), NUS 검색이 3/3 올랐다. NUS의 라벨 미공유 쌍 충돌률은 3/3 줄었고(−26.5 / −19.3 / −4.0 %, 평균 −16.6 %), Flickr total pair도 3/3 줄었다. 세 데이터셋 공통의 충돌 개선은 없다. COCO와 Flickr의 조건부 충돌률은 seed마다 방향이 다르고, 평균 U/N 변화는 −.0055 / +.0034 / +.0035이다. 라벨 미공유는 의미적 무관함의 대리 기준이다. 손실로 COCO mAP가 3/3 떨어졌고(평균 −.0117) 코돈 AP도 네 축 모두 기준 아래다. seed 42의 'AP 거의 유지'는 COCO에서 반복되지 않았다. NUS action own은 3/3 줄었다(평균 −26.1 %).
- **쓸 수 있는 문장:** 논문에 넣는다면 시도와 한계로만 쓴다.
- **쓰면 안 되는 말:** 충돌의 원인이 NT-Xent라는 주장과 NT-Xent가 원인이 아니라는 주장 모두, augmentation 가설의 기각이나 입증, 두 문제의 해결, 제대로 풀어도 효과가 없다는 결론, PCME++ 전체의 실패(PCT/PCR에는 variance head와 VIB가 없다. PCM1과 PCS는 변형된 형태로 넣었지만 seed 42, V1 입력에서만 시험했고 완전 재현이 아니다), S4 상승이 모든 축의 보존이라는 해석. 정정은 `reports/대조학습 증강과 음성 정의 재설계.md` 맨 위에 있다.

## 선행 연구와의 경계 (감독 문서 인용, 이 표 작성 때 원문 재확인 안 함)
- **ConceptHash (CVPRW 2024):** concept별 sub-code와 language guidance, image-only 추론이 이미 있다. 감독 정보(class name vs caption)가 다르다.
- **Pattern Recognition 2026, semantic alignment:** 의미 bit 정렬이 이미 있다.
- **Nature Communications 2021, Stewart et al. 2018:** image-to-DNA와 실제 분자 검색이 이미 있다.
- **Polysemous Codes (ECCV 2016):** quantizer index의 Hamming 구조 배정이 이미 있다.
- **쓰면 안 되는 말:** DNA 이미지 검색 최초, 분자 수준 검증. 우리 근거는 계산상의 constrained DNA까지다.

## 최종 주장 확정 전에 닫아야 할 공백
recipe 동결과 별개다. 동결은 이미 재개됐고, 아래 항목은 그 recipe로 어떤 주장까지 쓸 수 있는지를 정한다. 실행 명령과 권한은 `frozen_recipe_and_evidence_manifest_20261105.txt` 6절에 있다.

**기존 validation 산출물로 확인할 수 있는 것**

| # | 공백 | 상태 |
|---|---|---|
| V0 | CURRENT codon AP의 hash-0 값 | **닫힘.** 9개 행 모두 있음. 저장값과 차이 최대 2.5e-6 |
| V1 | CURRENT ON validity와 길이 | **opt_train DB 코드에 한해 닫힘.** 9 / 9, validity 1.0, 길이 15, U/N·pair 저장값과 일치. query, 공식, refit 코드는 해당 없음 |
| V2 | NUS·Flickr BIOG OFF mAP | **validation에 한해 닫힘.** ON − OFF +.0444 ± .0035, +.0389 ± .0042. 시스템 대조 |
| V3 | OFF codon AP의 hash-0 값 (ON − OFF를 같은 hash로) | **validation에 한해 닫힘.** 12 / 12 축, 36 / 36 seed-축 쌍에서 ON > OFF. refit 코드는 해당 없음 |

**refit 또는 공식 평가가 필요한 것**

| # | 공백 | 상태 |
|---|---|---|
| R1 | COCO 공식 검색, floor, ON − OFF, validity, U/N, pair, 같은 이미지 조건의 baseline 비교 | refit 6 cell 완료(`stageT/route_r2/SUMMARY_REFIT.md`, 학습 완료 metadata만). 감독 완료 판정 있음(`decision_refit_completed_official_ready_20261106`). encode와 채점은 아직 안 함. 사용자 결정과 감독 승인 줄 필요. 약 2–3.5시간 [2026-11-09 갱신: 승인 후 실행·완료(01:00:10, rc 0). floor 미달(CROVCA 대비 −.0371, 10개 중 3위). ON − OFF +.0699는 시스템 대조] |
| R2 | NUS·Flickr 기존 refit 코드의 같은 이미지 확인, baseline과의 U/N·pair 비교 | 범위와 명령은 준비됨(ON만, 비교 두 건, CPU 약 30분; `official_evaluation_ready_commands_20261106.txt`). 권한은 없음. 사용자 결정과 감독의 범위 승인 필요. 없으면 not established. 하더라도 독립 holdout이 아니다 [2026-11-09 갱신: 승인·실행·완료(00:14:50, 2 of 2 rc 0). NUS·Flickr 모두 floor 미달] |

**지금 계획으로 측정되지 않는 것 (미입증으로 보고)**

| # | 공백 | 이유 |
|---|---|---|
| U1 | refit 코드의 의미 근거 (S4, own, AP, near) | 공식 이미지에 caption이 없음. validation 값은 승계되지 않음. 학습 행 사전은 in-sample |
| U2 | validation DB 위의 baseline 충돌 비교 | baseline에 해당 추출이 없음 |
| U3 | terminal 코드의 라벨 미공유 쌍 충돌률 | `terminal_compare.py`에 없음 |
| U4 | 미관측 조합 일반화 | 표본 부족 |

해결되지 않은 연구 문제도 그대로 적는다: augmentation 의미 보존, local false negative, 충돌, 약한 의미 축, 낮은 절대 요소 추론 신뢰도.
