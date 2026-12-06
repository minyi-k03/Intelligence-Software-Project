# 진행 현황 (progress)

> **기준 문서:** [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) — 작업 단위·기한·선행 조건은 이 문서를 따른다. 여기서는 상태만 기록한다.
> **전체 상태 기준:** 2026-12-06 (`main` @ `2223a64`). `main` 머지 이력(PR #1~#24, #27~#34)을 기준으로 전체 상태를 최신화했다.

## 갱신 규칙

- 상태는 **`main`에 머지된 것**을 기준으로 적는다. 브랜치에만 있는 작업은 `🔄 진행 중`.
- 작업을 지우거나 완료 조건을 바꾸지 않는다. 바꿀 일이 있으면 IMPLEMENTATION_PLAN을 먼저 고친다.
- 각자 자기 담당 행을 PR에서 같이 갱신한다. 근거 칸에는 파일이나 PR 번호를 적는다.
- 상태 표시: ✅ 완료 · 🔄 진행 중 · ⬜ 미착수 · ❓ 저장소로 확인 불가(담당자 확인 필요)

## 한눈에 보기

| 구간 | 기간 | 상태 |
|---|---|---|
| 1주차 | 11/11 ~ 11/17 | 완료. 동결·설정·토크나이저·BM25·계산기·압축·예산·루프 끊기·채점기 머지 |
| 2주차 | 11/18 ~ 11/24 | 완료. A-3(#14)·A-4(#18)·B-3(#13)·B-4(#21)·C-3(#20)·C-4(#23)·D-2(#15)·D-3(#22) 머지 |
| 3주차 | 11/25 ~ 11/27 | 완료. A-5a·A-5b(#24, M v2 동결)·C-4 후속(#27)·C-5(#28, 기각)·D-3·D-4·D-5(#29) 머지 완료. B-5 노트북·dev 리허설(`r9`) 완료(PR #30 머지) |
| 측정 | 11/28 ~ 12/03 | 완료. 본 비교 3라운드(PR #31)·절제 1라운드(PR #32)·결과표 `results/tables/` 머지 (측정은 12/02, `eeaa83a`) |
| 마무리 | 12/04 ~ 12/05 | 완료. 최종 보고서(33쪽)·발표자료(12장)·README 정리본 머지(PR #34, 12/05). 남은 것은 12/08 발표뿐 |

테스트: 전체 454개 통과 (2026-12-04, `pytest -q tests`, `YongMin` @ `260e741`, PR #33 리뷰·로컬 재실행으로 확인). 이전 기록은 408개(2026-11-27, Colab `verify.ipynb`, `HyunSeong` @ `11a151d`)

## 지금 막혀 있는 것

- 없음. 측정·결과표·보고서·발표자료까지 모두 끝났다. 남은 것은 12/08 발표(리허설 포함)와 아래 "확인 필요" 항목뿐이다.

본 비교 측정(3라운드)은 12/02에 끝났다(`main` @ `eeaa83a`).

TBD #4·#5는 팀 3인 동의로 확정되어 [INTERFACES.md](INTERFACES.md) §6과 [EVALUATION.md](EVALUATION.md) §3에 반영됐다.

### 확인 필요 (PR #34 리뷰어 요청, 머지 후 결론이 저장소에 없음)

- **호출 수 기준:** 보고서·README는 재시도를 포함한 실제 호출 수(M 1.86 · P1 1.97, ×0.94)로 통일했고, 위 본 비교 행의 예산 기준 값(M 1.84, ×0.93)은 보조로만 적었다. 팀이 이 기준에 합의했는지 확인한다. 되돌리려면 `docs/reports/build/build_report.py`의 `r_calls`와 README 결과표를 고친다.
- **TALE 참고문헌:** "Han et al. (2024)" 저자·연도를 원문으로 확인한다.
- **`docs/reports/README.md`:** 아직 "목차 (초안)" 상태 그대로다. 최종 보고서 구성과 맞춰 정리하거나 초안 표기를 걷는다.

## 착수 전 선결 사항 · TBD

| # | 항목 | 상태 | 근거 |
|---|---|---|---|
| 1 | 동결 규칙: SQuAD 문맥 분리, `doc_id` 형식, `data.seed` | ✅ | INTERFACES §1·§2, EVALUATION §1. 시드 20261113 |
| 2 | `configs/` 포맷·모델 태그·`keep_alive` | ✅ | `configs/default.yaml` (yaml, `qwen2.5:7b-instruct-q4_K_M`, `keep_alive: -1`) |
| 3 | 공용 토크나이저·불용어 규칙 | ✅ | INTERFACES §3, `src/tools/tokenizer.py` |
| 7 | 의존성 파일·Python 버전 | ✅ | `requirements.txt` 한 곳에서 관리, Python 3.10+, `pyproject.toml`은 pytest 설정만 |
| 4 | P0 기권 문구 | ✅ | P0에도 기권 문구를 넣는다. INTERFACES §6, EVALUATION §3.3 (`4ede049`) |
| 5 | 답 추출 접두어·GSM8K 숫자 규칙 | ✅ | `Final answer:` 접두어, 마지막 숫자 규칙. EVALUATION §3.1·§3.2 (`4ede049`) |
| 6 | 대표값 규칙 | ✅ | PR #15: 문항별 3라운드 다수결 (INTERFACES §7.4, EVALUATION §5, `f0114a6`) |
| - | 스켈레톤 커밋 | ✅ | `c9335bb` + `data/frozen/.gitkeep` |
| - | 브랜치 이름 규칙 | ✅ | 각자 영문 이름 (`YongMin`, `HyunSeong`, `HwanHo`) |
| - | `main` 보호 설정, 팀원 초대 | ❓ | GitHub 설정이라 저장소로 확인 불가 |
| - | 공통 타입 `CallRecord`·`PipelineResult` | ✅ | `src/common/types.py` |

## 역할별 작업

### A · 고용민

| 작업 | 기한 | 상태 | 근거 · 비고 |
|---|---|---|---|
| PR A-0 스켈레톤·의존성·규격 합의 | 11/11 | ✅ | PR #1·#2·#6. `main` 보호·팀원 초대는 ❓ |
| PR A-1 데이터·코퍼스 동결 | 11/13 | ✅ | PR #6, 동결 커밋 `d95beb4`. 교차 확인 완료([data/README.md](../data/README.md)) |
| PR A-2 채점기 | 11/17 | ✅ | `src/eval/scorer.py`, `tests/test_scorer.py` (PR #12, `24b8e0a`). EM/F1·수치·기권 채점, 공통 답 추출 |
| PR A-3 로거·VRAM·러너 | 11/19 | ✅ | `src/eval/{vram,logger,runner}.py`, `scripts/run_eval.py`, `tests/test_eval_io.py`·`tests/test_runner.py`·`tests/test_run_eval.py` (PR #14). Antigravity 교차 검증(11/20, CPU 전용 환경) 지적 반영 완료. 파이프라인 등록(`PIPELINE_FACTORIES`)은 `"모듈:함수"`(생성 함수)와 `"call:모듈:함수"`(B-3의 `run_p0(qid, question, *, settings)` 형태) 두 형식을 받는다. M은 A-5b가 채운다. 실환경 검증 완료(11/20, Colab T4 + Ollama `qwen2.5:7b-instruct-q4_K_M`): 테스트 262개 통과, `--verify`로 로그 필드·이어 돌기·`RUN_META.json` 확인, `data/frozen` 무변경 |
| PR A-4 라우터 | 11/20 | ✅ | `src/meba/router.py`, `tests/test_router.py`. `route_question(question, budget) -> RouterOutcome`. 첫 줄 `ROUTE: math\|search`, `ROUTE:` 줄이 없으면 계산기 호출 시 `math`·그 밖에는 `search`(직답 경로 없음). 계산기를 쓰면 마무리 호출(`cap.finalize`). 교차 리뷰 반영 완료. 실모델 검증(11/21, Colab T4, 개발 세트 60문항): 경로 59/60, 직답 경로 0/40, GSM8K 수학 경로 17/20, 잘림 0건([기록](experiments/2026-11-21-a-router-dev.md)). Ollama 반복 중단 오류 1건은 D에 공유 |
| PR A-5a 그래프 골격 | 11/23 | ✅ | `src/meba/graph.py`, `tests/test_graph.py`. `router`→`math`/`search`→`compress`→`judge`↔`requery` 그래프, `build_m(settings)`·`build_variant("m_minus_<부품>")`, 핵심 6개 on/off(`MComponents`)와 조건부 3개 자리(`ConditionalHooks`: `choose_m`·`ledger`·`concise`, 기본 꺼짐, 켜고 함수가 없으면 만들 때 실패). `run_eval.py`에 `m_minus_*` 6개 등록. 절제 스위치를 위해 `budget.py`(`enforce_caps`)·`router.py`(`use_loop_breaker`)에 옵션 추가(D·A 모듈, 기본값은 기존 동작). 가짜 모델 테스트 42건 추가, 실제 코퍼스·가짜 모델 스모크 확인. 실제 Ollama 실행과 판정 포맷 설정화는 A-5b |
| PR A-5b M 통합 | 11/25 | ✅ | **PR #24(`a57d1dd`)로 `main` 머지 완료 (선행 완료 → C-5·D-4·D-5·B-5 착수 가능).**  **11/26 실모델 dev 완주(`r2`): 60/60, 오류·시간 초과·예산 소진·잘림·파싱 실패 0.** 정확도 0.483(P1 0.35), 호출 2.32(P1 1.75, 가설 틀림), 시간 5.81s(P1 9.02s, P1 시간 초과 4건 영향), 과잉 기권 0.38. 원인은 근거 판정(답 있는 검색 문항 30개 중 24개는 1차 근거에 정답이 있는데 정답 5개) → 판정 지시문 v2(C 모듈 `judge.py`, `r3`): 정답 31/60, 과잉 기권 0.18, 호출 1.90이지만 SQuAD 답할 수 없음 7→4로 채택 기준 미달 → v3(`r4`): 정답 29, 호출 1.78, 답할 수 없음 4로 역시 미달·기각. 지시문은 기권 임계값만 옮기고 판별력은 늘리지 못함 → 튜닝 중단, **팀 결정으로 v2 동결**(`judge.py`를 `9d8f0a4` 지시문으로 복원). **동결 M(v2)과 P1을 같은 세션에서 돌린 `r6`(최종 dev 수치):** M 정답 31 vs P1 22, 정확도 Δ +0.150 [+0.017, +0.283](McNemar p = 0.049), 호출 ×1.07 [×0.94, ×1.22] 판단 불가, 시간은 평균 ×0.55 [×0.29, ×1.37]·중앙값 ×1.34로 지지되지 않음(P1 시간 초과 4건을 빼면 M이 평균 ×1.98 느림, 정확도 Δ도 +0.125 p = 0.118로 약해짐). 이득은 GSM8K(17 vs 10, p = 0.016)에서만 확인되고 검색 문항 40개만 보면 M과 P1은 구분되지 않음(14 vs 12, p = 0.754). M v2의 r6 답은 r3와 60/60 같아 재현 확인. `r5`의 M은 `git pull` 실패로 v3로 돌아 분석에서 제외, P1은 유효. B1 진단(로컬): 답 있는 검색 문항 30개 중 압축에서 정답이 잘린 것은 1개, 검색 누락 4개는 두 번째 정답 문서가 10~19위라 `k` 확대는 비현실적이고 그중 3개는 재검색 없이 바로 기권 → 압축 확대는 접고 `ledger`(C-5)가 시험할 근거. **절제 `r7`(dev, 같은 세션):** 라우터를 빼면 GSM8K 17 → 2, 정답 30 → 16(Δ +0.233 [+0.117, +0.350], p = 0.001)으로 정확도 이득의 원인은 수학 경로. 재검색·ABSTAIN·압축은 정확도 기여를 입증하지 못했고 비용 쪽 효과(ABSTAIN 호출 −18%·시간 −20%, 압축 입력 토큰 −20%). 같은 코드의 M이 r7에서 r3·r6와 2문항 달라 결정성이 "대부분 같고 드물게 다름"으로 정정(M v2 dev 정답 30~31). 로그 `results/runs/dev/r2~r7` 커밋. [기록](experiments/2026-11-26-a-m-dev-judge-prompt.md). 코드·가짜 모델 검증 완료. A-5a 시점에 `graph.py`가 이미 실제 `compress`·`judge`·`requery`를 쓰고 있어 교체할 stub은 없었다. 이번 PR: ① 설정 `judge.format`(`json` 기본, `tag` 대조군, 그 밖은 `ValueError`) 추가 → `INTERFACES §2·§5`, `configs/default.yaml`, `src/config/settings.py`(`JudgeConfig`, B 모듈), `graph.py`가 판정 호출에 전달. ② `tests/test_m_dev_smoke.py`: 실제 코퍼스·dev 60문항·러너·해시 검증으로 M을 가짜 모델에 돌려 로그 필드·호출 예산·경로·이어 돌기·"모델에 유형/qid 안 감"을 확인. ③ `notebooks/verify_a5b.ipynb`: Colab에서 `--verify 3` → dev 60문항(`r2`) → 요약·P1 비교. **주의:** 설정 스냅샷에 `judge`가 생겨 B-4의 `results/runs/dev/r1`(P1)에는 이어 돌 수 없다 → M은 `r2`로 돈다. 남은 일: 조건부 부품(`ledger` 등) 시험 여부 결정. **후속 주의:** (1) 본 측정·dev 리허설은 4개 파이프라인이 같은 설정 스냅샷으로 한 라운드를 돌아야 하므로, `judge` 섹션 이전 설정으로 쌓인 `dev/r1`의 P1 로그는 비교용 참고로만 쓰고 리허설에서 P0·P0-raw·P1을 새 라운드로 다시 돈다(B-5). (2) 계획의 "11/25까지 A-5b가 dev 완주 못 하면 조건부 부품 실험 건너뛰기" 규칙을 적용할지는 Colab 완주 결과를 보고 팀이 정한다(C-5·D-5 실험이 A-5b에 의존). |

### B · 이현성

| 작업 | 기한 | 상태 | 근거 · 비고 |
|---|---|---|---|
| PR B-1 설정·ChatOllama·콜백 | 11/13 | ✅ | `configs/default.yaml`, `src/config/{settings,llm,callbacks}.py`, `tests/test_config.py` (PR #3) |
| PR B-2a 공용 토크나이저 | 11/13 | ✅ | `src/tools/tokenizer.py`, `tests/test_tools.py` (PR #5) |
| PR B-2b BM25 검색·계산기 | 11/16 | ✅ | `src/tools/{bm25_search,calculator,__init__}.py`, `tests/test_tools.py` (PR #9) |
| PR B-3 P0·P0-raw·P1 | 11/18 | ✅ | `src/baselines/{prompts,p0,p1_react,__init__}.py`, `tests/test_baselines.py` (PR #13) |
| 실험 B-4 `k` 확정·P1 dev 로그 | 11/20 | ✅ | [기록](experiments/2026-11-21-b-retrieval-k.md), `scripts/measure_retrieval_k.py`, `configs/default.yaml` (`k=5, m=7`), `results/runs/dev/r1/p1.jsonl` (`3acd6fb`) |
| PR B-5 Colab 노트북 (A에서 이관) | 11/26 | ✅ | PR #30 머지(`eeaa83a`). `notebooks/run_all.ipynb`·`notebooks/verify.ipynb`, [dev 리허설 기록](experiments/2026-11-30-b-dev-rehearsal.md), `results/runs/dev/r9/`. `--verify 3`(408 passed, 차이 0건) + 4개 파이프라인 `dev/r9` 완주(약 22.5분, 세션 중단 후 이어 돌기 실증) |

### C · 조환호

| 작업 | 기한 | 상태 | 근거 · 비고 |
|---|---|---|---|
| PR C-1 문장 창 압축 | 11/17 | ✅ | `src/meba/compress.py`, `tests/test_compress.py` (PR #4) |
| 실험 C-2 `k`×`m` 측정 | 11/19 | ✅ | [기록](experiments/2026-11-15-c-compress-m.md), `scripts/measure_compress_m.py`. 권장 m: k=3 → 6, k=5 → 7, k=8 → 10 |
| PR C-3 근거 판정·재검색 | 11/23 | ✅ | `src/meba/judge.py`, `src/meba/requery.py`, `tests/test_judge.py`, `tests/test_requery.py`. 가짜 모델로 검증, 실제 Ollama 확인은 통합(A-5b)·C-4에서 |
| 실험 C-4 JSON vs 태그 | 11/25 | ✅ | [기록](experiments/2026-11-23-c-judge-format.md), `scripts/compare_judge_format.py`. JSON 유지 (잘림·파싱 실패 모두 0%, 정확도 30% 동일). 후속 판정 프롬프트 수정안 시험 후 기각·v2 유지([기록](experiments/2026-11-24-c-judge-prompt.md), PR #27 머지) |
| PR C-5 조건부 `ledger`·`dynamic_m` | 11/27 | ✅ | **둘 다 기각, M은 동결 v2 그대로.** dev `r8`(같은 세션, `m`·`m_ledger`·`m_dynamic_m`). `ledger`: 정답 31 → 29, HotpotQA 5 → 4·SQuAD 답 있음 5 → 2로 공통 조건 위반, HotpotQA 호출 ×1.44(첫 판정 RETRIEVE 6 → 25, 재검색 뒤 기권 증가). `dynamic_m`: 정오 60/60 동일, 입력 토큰 ×0.953으로 기준 ×0.9 미달. 코드는 기본 꺼짐으로 남김: `src/meba/conditional/`, `judge.py`의 `ledger` 옵션(끄면 v2와 같음), `graph.py` 한 줄(A 모듈), `run_eval.py` 등록(A 모듈). [기록](experiments/2026-11-26-c-conditional.md) |

### D · 심동섭

| 작업 | 기한 | 상태 | 근거 · 비고 |
|---|---|---|---|
| PR D-1 출력 상한·예산·루프 끊기 | 11/17 | ✅ | `src/meba/{budget,loop_breaker}.py`, `tests/test_budget.py`·`tests/test_loop_breaker.py` (PR #10) |
| PR D-2 결과표·McNemar | 11/20 | ✅ | `src/eval/{tables,stats}.py`, `scripts/build_tables.py` (PR #15 머지, `f0114a6`; 이슈 #17 2건 후속 확인) |
| 분석 D-3 P1 로그 분석 | 11/23 | ✅ | [B-4 개발 로그 60문항 분석](experiments/2026-11-23-d-p1-log-audit.md) (PR #22·#29 머지). 11/28 별도 재측정(`results/audits/p1_d3/r1/`, `scripts/audit_p1_dev.py`)으로 출력 비중 4.650%·최종 형식 오류 19/57(33.3%)·반복 도구 요청 9/57(15.8%) 확정 |
| 실험 D-4 `cap.judge` 민감도 | 11/27 | ✅ | [기록](experiments/2026-11-27-d-cap-sensitivity.md) (PR #29 머지, `results/runs/dev/r20~r22/`). 96/160/256 비교: 정답 31/60 동일, 160·256 잘림 0건(96은 4건), 160 권장 후보(`configs/default.yaml`은 256 유지) |
| PR D-5 조건부 `concise` | 11/27 | ✅ | **채택 기각, 기본 M 유지** ([기록](experiments/2026-11-27-d-concise.md), PR #29 머지, `results/runs/dev/r23/`). 출력 토큰 18.75% 감소했으나 SQuAD 순정답 −1(9→8) 및 수학 중간 계산 누락으로 기각. `src/meba/conditional/concise.py`, `m_concise` 선택 파이프라인으로 보존 |

## 본 측정 및 마무리

| 단계 | 기간 | 담당 | 상태 | 근거 · 비고 |
|---|---|---|---|---|
| M 구성 동결 | 11/27 | 전원 | ✅ | 판정 지시문 v2 동결(PR #24), 조건부 부품 `ledger`·`dynamic_m`·`concise` 모두 기각(PR #28·#29), `cap.judge=256` 유지(D-4, 160은 후보로만 기록). 동결을 선언한 단일 커밋은 없어 팀 확인 필요. 본 비교가 `main` @ `eeaa83a`로 실행됐으므로 이 커밋을 M 동결 기준 SHA로 제안 |
| 본 비교 측정 (3라운드) | 11/28 ~ 11/30 | A 주도 · B | ✅ | **기준 SHA `main` @ `eeaa83a`** (3라운드 모두 `git_dirty=false`, 설정·모델·동결 해시 동일). 12/02 Colab T4 실행. 로그 `results/runs/main/r{1,2,3}/`(`4f65035`·`a94bffd`·`58ea924`, PR #31). [기록](experiments/2026-12-03-a-main-comparison.md). 3라운드의 문항별 답이 120/120 같다. 정확도 M 80 · P1 61 · P0-raw 31 · P0 22 (/120). M 대 P1 McNemar p = 0.0009(M만 정답 25, P1만 정답 6). 호출 M 1.84 · P1 1.97(×0.93, 충족). **시간 M 4.74s · P1 2.87s(×1.65)로 "시간 ≤ P1" 목표 미달.** 원인은 GSM8K 수학 경로(출력 토큰 ×3.2, 시간 ×2.82)이고 검색 문항은 ×1.08이다. P1은 `gsm8k-0033`에서 Ollama 반복 중단 오류가 3라운드 모두 재현됐다(오답 처리). 최대 VRAM 5,065 MiB |
| 절제 측정 (1라운드) | 12/01 ~ 12/02 | A 주도 · C · D | ✅ | **PR #32 머지(`75f4e33`, 커밋 `e515c6d`·`fe10be9`).** 로그 `results/runs/ablation/r1/`(M + 변형 6개 × 120문항, 오류 0, 시간 초과는 `m_minus_cap` 2건뿐, 동결 해시·`git_dirty=false` 확인), 12/02 Colab T4, 측정 기준 `main` @ `eeaa83a`. [기록](experiments/2026-12-03-a-ablation-r1.md). **정확도에서 유의한 부품은 라우터뿐**(80 → 47, GSM8K 31 → 0, p = 2.3e-10). 재검색 79 · 근거 판정 75 · 압축 81 · 출력 상한 78 · 루프 끊기 78은 p ≥ 0.27(1라운드 한계). 비용·부작용 쪽 기여: 근거 판정을 빼면 호출 ×1.14·시간 ×1.16, 재검색을 빼면 과잉 기권 0.08 → 0.16, 압축을 빼면 입력 토큰 +20%. 출력 상한의 시간 ×1.34는 120초 시간 초과 2건 때문이고 그 2건을 빼면 ×1.01. 절제 묶음의 M은 본 비교 M과 정답 수가 같고(80) 118/120문항의 답·경로가 같다. 1라운드만 돌렸으므로 라운드 간 변동은 확인하지 못했다(보고서 9절 한계에 반영 예정) |
| 결과표·통계 | 12/03 | D | ✅ | PR #32 머지로 `main`에 반영. `python scripts/build_tables.py`로 `results/tables/{main,ablation,side_effects,mcnemar}.{csv,md}` 생성. `main`·`mcnemar` 수치는 본 비교 기록과 일치(M 0.6667 · P1 0.5083, McNemar p = 0.00088). VRAM은 `max_vram_mib`·`bundle_max_vram_mib` 두 열, 워밍업 문항은 정확도에는 포함하고 호출·토큰·시간 평균에서는 제외(이슈 #17 항목 표에서 확인) |
| 보고서·발표 자료 | 11/28 ~ 12/04 | 전원 | ✅ | **PR #34 머지(`2223a64`, 12/05, 커밋 `52f1fab`·`a79034d`).** 최종 보고서 `docs/reports/3조_지능형소프트웨어_최종보고서.{docx,pdf}`(33쪽), 발표자료 `3조_지능형소프트웨어_발표자료.{pptx,pdf}`(PR #34 시점 12장, PR #35에서 슬라이드 시안 `draft.html` 기준 15장 최신본으로 교체), 그림 `docs/reports/figures/fig1~6`, 빌드 스크립트 `docs/reports/build/`(`build_report.py`·`make_figures.py`·`export_pdf.ps1`), 루트 `README.md`·`.env.example` 정리. 조환호·이현성·심동섭 님의 검토 의견을 로그·결과표·git 기록과 대조해 반영: 호출 수 표기 통일(1.86/×0.94), 동결일 11/12 → 11/14(`d95beb4`), VRAM 5,065 MiB, 재검색·라우터·시간·유형별 결과 해석 정정, P1 도구 안내 문구 명시. 보고서는 `python docs/reports/build/build_report.py`로 다시 만들 수 있다(숫자 assert 포함). 남은 확인은 위 "확인 필요" 참고 |
| 버퍼 | 12/05 ~ 12/07 | 전원 | 🔄 | 진행 중(12/06 기준). 발표 리허설·최종 점검 |
| 발표 | 12/08 | 전원 | ⬜ | |

## 알려진 임시값

| 항목 | 현재 값 | 확정 예정 |
|---|---|---|
| `retrieval.k` | 5 (`configs/default.yaml` 확정) | 실험 B-4 완료 (1차 검색 any_gold 40/40, SQuAD2 20/20) |
| `compress.m` | 7 (`configs/default.yaml` 확정) | 실험 C-2 · B-4 완료 (k=5 대응 권장값, 보존율 92%, 글자 수 47% 감소) |
| 의존성 `langchain>=1.0.0` | P1 `create_agent` 지원 위해 `requirements.txt` 상향 완료 | PR B-3에서 반영 |

## 기타

- 프로젝트 스킬(`.agents/skills/`, `.claude/skills/`, `skills-lock.json`)은 설치만 되어 있고 아직 커밋하지 않았다.
