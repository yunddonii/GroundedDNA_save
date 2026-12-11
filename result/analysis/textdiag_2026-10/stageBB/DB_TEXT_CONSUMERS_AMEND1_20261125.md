# DB_TEXT_CONSUMERS v3.1 — amendment 1 (2026-11-25)

- **적용 대상:** `DB_TEXT_CONSUMERS.md` v3.1 (sha d0bca2a7). 그 파일은 바꾸지 않는다. 이 amendment가 아래 문장들을 대신한다.
- **근거:** 감독 `audit_BB_textprefix_PC_results_full_clearance_20261125.txt` §3, `audit_BB_textprefix_full_results_Db_sourceprep_20261125.txt` §2 R2.

## A1. 텍스트 prefix 생성의 완료와 실패 (§2.3, §12.2의 "실패 처리" 문장을 대신함)

- **finalize 순서:** 원자적이지 않다. 배열을 하나씩 `.partial`에서 최종 이름으로 바꾸고, 원본 파일을 hard link로 연결한 뒤, `meta.json`을 직접 쓴다.
- **gate가 False인 정상 종료:** `.partial` 배열과 `FAILED_REPORT.json`만 남고 `meta.json`은 없다.
- **I/O 예외나 timeout:** 이름이 바뀐 배열, 일부 hard link, 잘린 `meta.json`이 남을 수 있다. "실패하면 항상 partial만 남는다"는 v3.1 문장은 철회한다.
- **완료 조건:** 아래를 모두 만족해야 한다. 폴더나 `meta.json`이 있다는 것만으로는 완료가 아니다.
  - rc 0
  - `meta.json`이 파싱된다
  - `text_positive_controls_pass` = true
  - 모든 gate, 행 수, 출력 정합성을 읽기 전용 검사(`verify_full.py`)로 확인했다
- **실패했을 때:** rc, log, 남은 파일을 그대로 둔다.
  - 삭제, 같은 폴더 재사용, 자동 재시도, 다음 데이터셋 진행은 하지 않는다.
  - 실패한 폴더는 어떤 consumer에도 넘기지 않는다.

## A2. 검사 범위 표현

- **inode / 크기 일치:** hard link 정합성을 뜻한다.
- **실행 전후 pin 통과:** pin에 포함된 파일의 내용이 같다는 뜻이다. 원본 cache의 파일 18개 전체 내용을 실행 전후로 hash했다는 뜻이 아니다.
- **원본을 쓰지 않는다는 근거:** builder 소스가 원본에 hard link만 만들고 쓰지 않는다는 성질이다. pin 검사의 범위와는 따로 적는다.
- **prefix의 |값| 최대 399.25:** 원인이 BOS 위치라는 설명은 위치를 재지 않았으므로 가설이다.
- **P0 / P1의 성격:** 생성하는 동안 계산한 정합성이다. 저장된 배열을 다시 읽어 모델 forward까지 대조한 결과가 아니다. 그 검증은 구현 단계와 E-T 단계에서 한다.
- **첫 batch에서만 한 검사:** P0c와 PC는 데이터셋마다 첫 batch(256 sequence)만 검사했다.

## A3. 본생성 시간과 크기 (보고 정정)

- **시간:** tmux wrapper는 12:05:01–12:06:33(92 s), 내부 runner는 12:05:05–12:06:33(88 s)다.
- **prefix 배열 본체 크기:** Flickr 312.5 MiB, NUS 656.25 MiB, COCO 625 MiB. NPY header는 별도로 조금 더 있다.
