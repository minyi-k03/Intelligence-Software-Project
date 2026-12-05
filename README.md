# M(EBA): Qwen2.5-7B 질의응답 에이전트

ReAct 에이전트와 똑같이 Qwen2.5-7B를 쓰는데, 정확도는 15.8%p 더 나오고 모델 호출은 6% 덜 씁니다.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![LangChain](https://img.shields.io/badge/LangChain-ChatOllama-1C3C3C)
![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-000000)
![Model](https://img.shields.io/badge/Qwen2.5--7B-4--bit-6B46C1)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/minyi-k03/Intelligence-Software-Project/blob/main/notebooks/run_all.ipynb)


## 결과

비교한 파이프라인은 전부 같은 모델(Qwen2.5-7B-Instruct 4-bit)로 Colab T4에서 돌렸습니다. 문제는 HotpotQA · SQuAD 2.0 · GSM8K에서 40개씩 모은 120개이고, 3라운드를 반복했습니다.

| | M(EBA) | ReAct (P1) | 비교 | 목표 → 결과 |
|---|---|---|---|---|
| 정확도 | **66.7 %** (80/120) | 50.8 % (61/120) | **+15.8 %p** · McNemar p = 0.0009 | P1보다 높게 → **달성** |
| 호출 수 | 1.86회/문항 | 1.97회/문항 | ×0.94 | P1 이하 → **달성** |
| 추론 시간 | 4.74초/문항 | 2.87초/문항 | ×1.65 | P1 이하 → **미달** |
| 최대 VRAM | 5,065 MiB (≈ 4.95 GiB) | 5,065 MiB | 같음 | 보고만 함 |

목표 3개 중 정확도와 호출 수는 달성했고 시간은 못 맞췄습니다. 호출 수는 출력이 잘려 다시 부른 재시도까지 넣은 실제 호출 수입니다. 호출 예산(문항당 4회)으로 센 값은 1.84회입니다.

측정한 코드는 `main` @ `eeaa83a`입니다. 3라운드 모두 커밋되지 않은 변경 없이(`git_dirty=false`) 같은 설정·모델·동결 해시로 돌렸습니다([측정 기록](docs/experiments/2026-12-03-a-main-comparison.md)).

![파이프라인별 정확도](docs/reports/figures/fig2_accuracy.png)

유형별로는 SQuAD 2.0과 GSM8K가 똑같이 +20 %p 올랐고, 통계적으로 확실한 건 GSM8K입니다(p = 0.021). SQuAD는 p = 0.057이라 유의 기준에 살짝 못 미치고, HotpotQA는 p = 0.45라 차이가 있다고 말하기 어렵습니다.

아쉬운 건 시간입니다. 목표는 P1 이하였는데 못 맞췄습니다. 수학 문제에서 풀이를 길게 쓰는 경로 때문이고(GSM8K 시간 ×2.82), 중앙값으로 보면 ×1.16입니다.

절제 실험(1라운드)에서 유의하게 떨어진 건 라우터를 뺐을 때뿐이었습니다. 정확도가 27.5 %p 내려갔습니다(p = 2.3e-10).

전체 표는 [results/tables/main.md](results/tables/main.md), 해석과 한계는 [최종 보고서](docs/reports/3조_지능형소프트웨어_최종보고서.pdf)에 있습니다.

## 아이디어

모델이 Qwen2.5-7B로 고정되어 있어서 바꿀 수 있는 건 에이전트 코드뿐이었습니다. 그래서 기준인 ReAct 에이전트(P1)부터 뜯어봤습니다.

개발 세트 60문항의 로그를 읽어 보니 토큰의 95% 이상이 입력이었고, 같은 검색을 똑같이 되풀이한 문항이 57개 중 9개였습니다. HotpotQA는 틀린 15문항 가운데 10문항이 정답 문단을 이미 검색해 놓고도 답을 못 냈습니다.

그래서 검색 결과는 관련 있는 문장만 남기고, 그 문장으로 답이 되는지 먼저 확인해서 모자랄 때만 다시 검색하게 했습니다. 호출 횟수와 출력 길이에도 상한을 뒀습니다.

평가 문항 120개는 11/14에 고정했습니다. 프롬프트 수정과 부품 선택은 전부 개발 세트에서만 했습니다.

## 동작 방식

![M(EBA) 흐름도](docs/reports/figures/fig1_flow.png)

이름의 EBA는 근거(Evidence)와 예산(Budget)을 따진다는 뜻입니다.

질문이 들어오면 라우터가 질문 문장만 보고 계산 문제인지, 문서를 찾아야 하는 문제인지 가릅니다. 문제가 HotpotQA에서 왔는지 GSM8K에서 왔는지는 에이전트가 모릅니다.

계산 문제는 계산기로 풀고 답만 정리합니다. 문서를 찾는 문제는 BM25로 문단 5개를 가져와 관련 문장 7개만 남기고, 모델이 그 문장을 보고 셋 중 하나를 고릅니다.

- `ANSWER`: 이 정도면 답할 수 있다
- `RETRIEVE`: 정보가 모자라니 더 찾는다
- `ABSTAIN`: 문서에 답이 없다

`RETRIEVE`를 고르면 모자란 내용으로 검색어를 새로 만들어 다시 찾는데, 최대 2번까지입니다. 한 문제에서 모델 호출은 4번이 한계이고, 같은 검색을 되풀이하면 중간에 끊습니다.

## 팀원

4명이 나눠서 만들었습니다.

- 고용민: 데이터 고정, 채점기, 측정 러너, 라우터, 전체 통합
- 이현성: Ollama 설정, BM25 검색과 계산기, P0 · P0-raw · P1
- 조환호: 근거 판정 프롬프트, 재검색, 압축
- 심동섭: 출력 상한과 잘림 처리, 루프 끊기, 결과표와 McNemar 검정

고용민은 실험과 통합을 맡았습니다. 평가 문항과 검색 문서는 11/14에 고정하고 파일 해시를 남겼습니다(`scripts/freeze_data.py`). 실행할 때마다 해시부터 비교해서 데이터가 달라졌으면 시작하지 않습니다. 채점기, 로그 기록기, GPU 메모리 측정기, 실험 실행기도 여기서 나왔고, 문항마다 바로 저장하기 때문에 Colab이 끊겨도 이어서 돌릴 수 있습니다.

라우터를 만들고 LangGraph로 부품들을 이었습니다. 부품마다 켜고 끌 수 있게 해 둬서 하나씩 빼 보는 절제 실험이 가능했습니다. 개발 세트에서 먼저 돌려 보니 정확도를 올린 건 라우터였습니다([실험 기록](docs/experiments/)). 본 비교 3라운드와 절제 1라운드는 이 실행기로 돌렸습니다.

## 직접 돌려보기

**결과표만 다시 만들어 보기.** 측정 로그가 레포에 있어서 GPU 없이도 됩니다.

```bash
git clone https://github.com/minyi-k03/Intelligence-Software-Project.git
cd Intelligence-Software-Project
pip install -r requirements.txt          # Python 3.10 이상
python -m scripts.build_tables           # results/tables/에 결과표가 다시 만들어집니다
```

**모델까지 돌려 보기.** Ollama를 설치하고 서버를 띄워 둬야 합니다.

```bash
ollama pull qwen2.5:7b-instruct-q4_K_M   # 모델 태그는 configs/default.yaml에 있습니다
python -m scripts.run_eval --verify 3    # 앞 3문항만 4개 파이프라인으로 돌려 봅니다
pytest -q tests                          # 단위 테스트, GPU 없이 돌아갑니다
```

**Colab에서 돌리기.** 위의 `Open In Colab` 배지로 노트북을 열고 셀을 위에서부터 실행하면 끝입니다. 레포 받기부터 의존성, Ollama, 모델, 고정 데이터 해시 확인까지 노트북이 해 줍니다.

외부 API 키는 필요 없습니다. 환경변수는 선택이고 설명은 [.env.example](.env.example)에 있습니다.

## 더 보기

| 무엇이 궁금하면 | 어디를 보면 되나 |
|---|---|
| 전체 과정과 해석, 한계 | [최종 보고서 (PDF)](docs/reports/3조_지능형소프트웨어_최종보고서.pdf) |
| 숫자의 근거 | [results/tables/](results/tables/) · 문항별 로그는 [results/runs/](results/runs/) |
| 왜 이렇게 설계했나 | [설계 결정 기록 (ADR)](docs/adr/) · [개발 세트 실험 기록](docs/experiments/) |
| 구현 명세와 모듈 규격 | [docs/SPEC.md](docs/SPEC.md) · [docs/INTERFACES.md](docs/INTERFACES.md) |

---

<details>
<summary><b>고정 조건</b> (모든 파이프라인 공통)</summary>

| 항목 | 값 |
|---|---|
| 모델 | Qwen2.5-7B-Instruct 4-bit (교수님 지정, 모든 파이프라인 동일) |
| 서빙 | Ollama, temperature 0, num_ctx 8192 |
| 호출 방식 | 모든 호출을 LangChain `ChatOllama`로. 모델 태그는 설정 한 곳에서만 정의 |
| 평가 | HotpotQA · SQuAD 2.0 · GSM8K 각 40문항 = 120문항 (11/14 동결) |
| 비교 대상 | P0(최소 지시문) · P0-raw(질문만) · P1(LangChain ReAct) · M(EBA) |
| 실행 환경 | Google Colab 무료 (T4) |
| 금지 | 평가 세트 사후 변경 · 외부 API · 파이프라인별 다른 모델 (감점 3종) |

</details>

<details>
<summary><b>환경 설정과 재현 방법</b></summary>

- 필요한 것: Python 3.10+, [Ollama](https://ollama.com), GPU 1장(측정은 T4, 최대 VRAM 5,065 MiB).
- `.env.example`을 `.env`로 복사하면 됩니다(`cp .env.example .env`, Windows는 `copy`). 안에는 `OLLAMA_HOST`(선택)만 있습니다.
- 모델 태그, temperature, num_ctx, 호출 예산, 출력 상한은 환경변수가 아니라 [configs/default.yaml](configs/default.yaml)에서만 읽습니다.
- 정식 측정 로그는 커밋되어 있어서 `python -m scripts.build_tables`만 돌리면 보고서의 숫자가 다시 계산됩니다.
- 측정을 처음부터 다시 하려면 `python -m scripts.run_eval --bundle main --round r1`을 라운드마다 실행합니다. 끊기면 같은 명령으로 이어 돕니다. Colab 무료 버전은 세션 시간 한도가 있어 한 세션에 한 묶음씩 돌렸습니다([ADR-0005](docs/adr/0005-round-based-measurement.md)).
- 평가 세트(`data/frozen/`)는 수정하지 않습니다. 해시가 [data/README.md](data/README.md)에 기록되어 있고 러너가 시작할 때 확인합니다.

</details>

<details>
<summary><b>레포 구조</b></summary>

```
.
├── README.md            ← 지금 보는 문서
├── .env.example         ← 환경변수 템플릿 (API 키 없음)
├── requirements.txt     ← 의존성
├── AGENTS.md            ← AI 에이전트 공통 규칙 (CLAUDE.md는 이 파일을 불러옴)
├── GLOSSARY.md          ← 팀 용어집
├── CONTRIBUTING.md      ← 협업 규칙
├── configs/             ← 실행 설정 (모델 태그·상한·예산 등 단일 관리)
├── data/
│   ├── raw/             ← 원본 데이터 (git 제외)
│   └── frozen/          ← 동결된 평가·개발 세트·공용 코퍼스 (수정 금지)
├── src/
│   ├── config/          ← 설정 로더·ChatOllama 생성
│   ├── tools/           ← BM25 검색·계산기
│   ├── baselines/       ← P0 · P0-raw · P1
│   ├── meba/            ← M(EBA) 부품과 그래프
│   │   └── conditional/ ← 조건부 부품 3개 (개발 세트에서 모두 기각)
│   └── eval/            ← 채점기·로거·러너·통계
├── scripts/             ← 데이터 동결, 일괄 실행, 결과표 생성 CLI
├── notebooks/           ← Colab 원클릭 노트북, 검증 모드
├── results/
│   ├── runs/            ← 문항별 .jsonl 로그 (main · ablation · dev)
│   └── tables/          ← 결과표·절제표·McNemar
├── docs/
│   ├── SPEC.md · INTERFACES.md · EVALUATION.md   ← 명세·규격·측정 규칙
│   ├── adr/             ← 설계 결정 기록
│   ├── experiments/     ← 개발 세트 실험 기록
│   ├── reports/         ← 최종 보고서(PDF·DOCX), 그림, 빌드 스크립트
│   └── progress.md · SCHEDULE.md                 ← 진행 현황·일정
└── tests/
```

모듈별 담당은 [src/README.md](src/README.md)에 있습니다.

</details>

<details>
<summary><b>팀 역할 상세</b></summary>

| 역할 | 담당 | 범위 |
|---|---|---|
| A. 측정·채점·재현성 + 통합 | 고용민 | 세트·코퍼스 동결, 채점기, 측정 로거, 라운드 실행, 라우터, M 전체 통합 |
| B. 기반·기준선 | 이현성 | Ollama 설정, BM25 검색·계산기, P0 · P0-raw · P1, 검색 결과 수 k 측정, Colab 원클릭 노트북 |
| C. 근거 쪽 (전략 ③) | 조환호 | 근거 판정 + 답 호출(프롬프트 최종 책임), 다중 홉 재검색, 압축(m 측정), 조건부: 근거 장부·동적 압축량 |
| D. 예산 쪽 (전략 ①) | 심동섭 | 출력 상한·잘림 처리, 루프 끊기, 민감도 실험, 조건부: 간결 출력, 결과표·절제표·McNemar |

</details>

<details>
<summary><b>문서 읽는 순서 (팀원·기여자용)</b></summary>

| 순서 | 문서 | 내용 |
|---|---|---|
| 1 | [docs/SPEC.md](docs/SPEC.md) | 구현 명세. 무엇을 만드는지 |
| 2 | [GLOSSARY.md](GLOSSARY.md) | 팀 공통 용어 |
| 3 | [docs/INTERFACES.md](docs/INTERFACES.md) | 모듈 사이 규격: 데이터 형식, 로그 필드, 설정 키 |
| 4 | [docs/EVALUATION.md](docs/EVALUATION.md) | 채점·측정·통계 규칙 |
| 5 | [docs/SCHEDULE.md](docs/SCHEDULE.md) · [docs/progress.md](docs/progress.md) | 일정과 진행 현황 |
| 6 | [CONTRIBUTING.md](CONTRIBUTING.md) | 브랜치·커밋·PR 규칙 |
| - | [AGENTS.md](AGENTS.md) | AI 코딩 에이전트(Claude Code · Codex · Antigravity)용 작업 규칙 |

</details>

<details>
<summary><b>일정 이력</b></summary>

| 날짜 | 마일스톤 |
|---|---|
| 11/13 | 핵심 부품 개발 시작 (P1과 병행) |
| 11/14 | 평가·개발 세트와 공용 코퍼스 동결, 해시 기록 |
| 11/24 | M 핵심 부품 통합 |
| 11/27 | 조건부 부품 채택 확정 (3개 모두 기각) |
| 12/02 | 본 비교 3라운드 측정 완료 |
| 12/03 | 절제 1라운드 측정과 결과표 생성 |
| 12/08 | 발표 |

</details>
