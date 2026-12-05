"""보고서용 그림 6개를 만든다.

- 수치는 results/tables/*.csv 와 results/runs/**/*.jsonl 에서 직접 읽는다 (손으로 옮겨 적지 않는다).
- 출력: docs/reports/figures/fig{1..6}_*.png (200 dpi)
- 실행(레포 루트에서): python docs/reports/build/make_figures.py
- 필요한 패키지: matplotlib (requirements.txt 에는 없다. 그림을 다시 만들 때만
  `pip install matplotlib` 로 따로 설치한다)

색 규칙: 파이프라인마다 색을 고정한다. M 파랑, P1 주황, P0/P0-raw 회색 (기준선은 중립색).
같은 이름이 여러 그림에 나와도 색이 바뀌지 않는다.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[3]
TABLES = ROOT / "results" / "tables"
RUNS = ROOT / "results" / "runs"
OUT = ROOT / "docs" / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---- 글꼴·색 -------------------------------------------------------------
for fp in ("C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"):
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
plt.rcParams.update({
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "font.size": 8.5,
    "axes.edgecolor": "#cfcfcf",
    "axes.linewidth": 0.8,
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "text.color": "#191919",
    "axes.labelcolor": "#444444",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"m": "#257de0", "p1": "#f47230", "p0": "#6b6b6b", "p0_raw": "#b3b3b3"}
LABEL = {"m": "M (우리 에이전트)", "p1": "P1 (표준 ReAct)", "p0": "P0 (최소 지시문)", "p0_raw": "P0-raw (질문만)"}
ORDER = ["p0_raw", "p0", "p1", "m"]


def read_csv(name: str) -> list[dict]:
    with open(TABLES / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def style_axes(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


# =========================================================================
# 그림 1. M 처리 흐름도
# =========================================================================
def fig1_flow():
    S1, S2, S3 = "#6a4ce2", "#00b894", "#f2a600"  # 전략 ① ② ③
    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    ax.set_xlim(0, 121)
    ax.set_ylim(0, 77)
    ax.axis("off")

    def box(cx, cy, w, h, text, color="#8a8a8a", model=True, tint=0.14, bold=False, fs=7.4):
        face = matplotlib.colors.to_rgba(color, tint)
        p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                           boxstyle="round,pad=0.25,rounding_size=1.2",
                           fc=face, ec=color, lw=1.5 if model else 1.1,
                           ls="-" if model else (0, (3, 2)))
        ax.add_patch(p)
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
                color=INK, fontweight="bold" if bold else "normal", linespacing=1.35)

    def arrow(p, q, rad=0.0, color=INK2):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=1.0,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

    # 범례 (맨 위 두 줄)
    for i, (col, name) in enumerate([(S1, "전략 ① ReAct 추론 성능 향상"),
                                     (S2, "전략 ② 도구 사용 적절성 향상"),
                                     (S3, "전략 ③ 지식 검색 효율화")]):
        x0 = 2 + i * 40
        ax.add_patch(FancyBboxPatch((x0, 72.4), 3.2, 2.6, boxstyle="round,pad=0.1,rounding_size=0.6",
                                    fc=matplotlib.colors.to_rgba(col, 0.25), ec=col, lw=1.3))
        ax.text(x0 + 4.6, 73.7, name, fontsize=7.0, va="center", color=INK)
    ax.add_patch(plt.Rectangle((2, 67.8), 3.2, 2.4, fc="none", ec="#8a8a8a", lw=1.1, ls=(0, (3, 2))))
    ax.text(6.6, 69.0, "점선 테두리 = 모델을 부르지 않는 단계 (실선 = 모델 호출)", fontsize=7.0,
            va="center", color=INK)

    # 입력과 라우터
    box(7, 38, 11, 9, "질문", model=False, bold=True)
    box(28, 38, 22, 13, "라우터\n첫 호출 · 상한 512\n수학? 검색?", S2)
    arrow((12.8, 38), (16.7, 38))

    # 수학 경로 (위)
    box(60, 57, 22, 11, "수학 경로\n그 자리에서 풀이\n(같은 호출)", S2)
    box(88, 57, 22, 11, "마무리 호출\n계산기를 쓴 경우만\n(상한 128)", S2)
    box(113, 57, 11, 8, "답", model=False, bold=True)
    arrow((34, 44.8), (48.6, 54.2), rad=-0.15)
    arrow((71.3, 57), (76.6, 57))
    arrow((99.3, 57), (107.3, 57))
    ax.text(38, 52.6, "수학", fontsize=7.4, color=S2, fontweight="bold", ha="center")

    # 검색 경로 (아래)
    box(52, 38, 14, 9, "검색\nBM25, 상위 k\n(모델 호출 없음)", S3, model=False, fs=6.9)
    box(76, 38, 21, 9, "압축\n문장 창 BM25, 상위 m\n(모델 호출 없음)", S3, model=False, fs=6.9)
    box(104, 38, 26, 12, "근거 판정 + 답 (상한 256)\nANSWER · RETRIEVE · ABSTAIN", S3, fs=6.9)
    arrow((39.3, 38), (44.6, 38))
    arrow((59.3, 38), (65.3, 38))
    arrow((86.8, 38), (90.6, 38))
    ax.text(42, 41.4, "검색", fontsize=7.4, color=S3, fontweight="bold", ha="center")

    # 판정 결과
    box(76, 19, 22, 10, "재검색 (최대 2회)\n빠진 정보로 후속 검색어", S3, fs=6.9)
    box(98, 19, 11, 8, "답", model=False, bold=True)
    box(113, 19, 15, 8, "UNANSWERABLE\n(기권)", model=False, fs=6.0)
    arrow((96, 31.8), (86.6, 24.2))             # RETRIEVE
    arrow((76, 24.2), (76, 33.3), color=S3)     # 재검색 -> 압축으로 돌아감
    arrow((103, 31.8), (98.5, 23.2))            # ANSWER
    arrow((110, 31.8), (112.5, 23.2))           # ABSTAIN
    ax.text(88.5, 29.6, "RETRIEVE", fontsize=6.4, color=INK2, ha="right")
    ax.text(100.3, 27.6, "ANSWER", fontsize=6.4, color=INK2, ha="left")
    ax.text(113.6, 27.6, "ABSTAIN", fontsize=6.4, color=INK2, ha="left")
    ax.text(74.6, 28.6, "다시 압축", fontsize=6.4, color=S3, ha="right")

    # 공통 규칙
    ax.add_patch(FancyBboxPatch((2, 1.5), 117, 7.5, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=matplotlib.colors.to_rgba(S1, 0.12), ec=S1, lw=1.5))
    ax.text(60.5, 5.3, "모든 모델 호출에 적용:  출력 상한  ·  루프 끊기  ·  호출 예산 문항당 4회 이하",
            ha="center", va="center", fontsize=7.8, color=INK)
    save(fig, "fig1_flow.png")


# =========================================================================
# 그림 2. 유형별 정확도
# =========================================================================
def fig2_accuracy():
    rows = {r["pipeline"]: r for r in read_csv("main.csv")}
    groups = [("전체", "accuracy"), ("HotpotQA", "hotpotqa"), ("SQuAD 2.0", "squad2"), ("GSM8K", "gsm8k")]
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    n = len(ORDER)
    bw, gap = 0.17, 0.02
    for gi, (gname, key) in enumerate(groups):
        for pi, p in enumerate(ORDER):
            x = gi + (pi - (n - 1) / 2) * (bw + gap)
            v = float(rows[p][key]) * 100
            ax.bar(x, v, width=bw, color=C[p], edgecolor="white", linewidth=1.2,
                   label=LABEL[p] if gi == 0 else None, zorder=3)
            if v == 0:  # 0% 막대는 보이지 않으므로 숫자로 표시
                ax.text(x, 1.3, "0", ha="center", va="bottom", fontsize=7.4, color=INK2)
            if p in ("m", "p1"):  # 비교 대상인 둘만 값 표시
                ax.text(x, v + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4,
                        color=INK, fontweight="bold" if p == "m" else "normal")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("정확도 (%)")
    style_axes(ax)
    ax.tick_params(axis="x", length=0)
    leg = ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=False,
                    fontsize=8.5, handlelength=1.2, columnspacing=1.6)
    save(fig, "fig2_accuracy.png")


# =========================================================================
# 그림 3. 정확도 - 시간 산점도
# =========================================================================
def fig3_scatter():
    rows = {r["pipeline"]: r for r in read_csv("main.csv")}
    mk = {"m": "o", "p1": "s", "p0": "D", "p0_raw": "^"}
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    p1t, p1a = float(rows["p1"]["mean_latency_s"]), float(rows["p1"]["accuracy"]) * 100
    # 목표 영역: P1보다 정확하고 P1 이하 시간
    ax.add_patch(plt.Rectangle((0, p1a), p1t, 100 - p1a, fc="#257de0", alpha=0.07, ec="none", zorder=1))
    ax.plot([p1t, p1t], [0, 100], color="#bdbdbd", lw=0.9, ls=(0, (4, 3)), zorder=2)
    ax.plot([0, 10], [p1a, p1a], color="#bdbdbd", lw=0.9, ls=(0, (4, 3)), zorder=2)
    ax.text(0.2, 96.5, "목표 영역 (P1보다 정확하고 P1 이하 시간)", fontsize=7.6, color="#257de0", va="top")
    for p in ORDER:
        t, a = float(rows[p]["mean_latency_s"]), float(rows[p]["accuracy"]) * 100
        ax.scatter(t, a, s=95, color=C[p], marker=mk[p], edgecolor="white", linewidth=1.5, zorder=4)
    off = {"m": (0.22, 3.2, "left"), "p1": (0.22, -5.5, "left"),
           "p0": (0.22, -5.2, "left"), "p0_raw": (-0.22, 4.2, "right")}
    for p in ORDER:
        t, a = float(rows[p]["mean_latency_s"]), float(rows[p]["accuracy"]) * 100
        dx, dy, ha = off[p]
        ax.text(t + dx, a + dy, f"{LABEL[p]}  {a:.1f}% · {t:.2f}초", fontsize=8, ha=ha, va="bottom",
                color=INK, fontweight="bold" if p == "m" else "normal")
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 100)
    ax.set_xlabel("문항당 평균 시간 (초, 낮을수록 좋음)")
    ax.set_ylabel("정확도 (%, 높을수록 좋음)")
    style_axes(ax, "both")
    save(fig, "fig3_pareto.png")


# =========================================================================
# 그림 4. 시간 분해 (로그에서 계산)
# =========================================================================
def fig4_time_breakdown():
    stat = defaultdict(lambda: {"lat": [], "out": []})
    for r in ("r1", "r2", "r3"):
        for p in ("p1", "m"):
            for row in read_jsonl(RUNS / "main" / r / f"{p}.jsonl"):
                if row.get("is_warmup"):
                    continue
                key = (p, row["type"])
                stat[key]["lat"].append(row["latency_s"])
                stat[key]["out"].append(sum(c["output_tokens"] for c in row.get("calls") or []))
    mean = lambda xs: sum(xs) / len(xs)
    groups = [("HotpotQA", "hotpotqa"), ("SQuAD 2.0", "squad2"), ("GSM8K", "gsm8k")]
    lat = {(p, t): mean(stat[(p, t)]["lat"]) for p in ("p1", "m") for _, t in groups}
    out = {(p, t): mean(stat[(p, t)]["out"]) for p in ("p1", "m") for _, t in groups}
    for _, t in groups:
        print(f"  [fig4] {t}: P1 {lat[('p1', t)]:.2f}s / M {lat[('m', t)]:.2f}s (x{lat[('m', t)] / lat[('p1', t)]:.2f}), "
              f"out P1 {out[('p1', t)]:.1f} / M {out[('m', t)]:.1f}")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    for ax, data, title, unit in ((axes[0], lat, "문항당 평균 시간 (초)", "{:.2f}"),
                                  (axes[1], out, "문항당 출력 토큰", "{:.0f}")):
        bw = 0.3
        for gi, (_, t) in enumerate(groups):
            for pi, p in enumerate(("p1", "m")):
                x = gi + (pi - 0.5) * (bw + 0.03)
                v = data[(p, t)]
                ax.bar(x, v, width=bw, color=C[p], edgecolor="white", linewidth=1.2, zorder=3,
                       label=LABEL[p] if gi == 0 else None)
                ax.text(x, v * 1.02 + 0.01 * max(data.values()), unit.format(v), ha="center", va="bottom",
                        fontsize=7.4, color=INK, fontweight="bold" if p == "m" else "normal")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups])
        ax.set_title(title, fontsize=9, color=INK, loc="left", pad=8)
        ax.set_ylim(0, max(data.values()) * 1.18)
        style_axes(ax)
        ax.tick_params(axis="x", length=0)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8.5, handlelength=1.2)
    ratio_g = lat[("m", "gsm8k")] / lat[("p1", "gsm8k")]
    ratio_s = (mean(stat[("m", "hotpotqa")]["lat"] + stat[("m", "squad2")]["lat"]) /
               mean(stat[("p1", "hotpotqa")]["lat"] + stat[("p1", "squad2")]["lat"]))
    fig.text(0.01, -0.03, f"검색 문항(HotpotQA+SQuAD 2.0) 시간 비율 ×{ratio_s:.2f}, GSM8K ×{ratio_g:.2f}. "
             "본 비교 3라운드, 워밍업 제외 357회 실행 평균.", fontsize=7.4, color=INK2)
    fig.tight_layout()
    save(fig, "fig4_time_breakdown.png")


# =========================================================================
# 그림 5. 절제: M 대비 변화 (작은 다중 패널, 한 축에 한 지표)
# =========================================================================
def fig5_ablation():
    rows = {r["pipeline"]: r for r in read_csv("ablation.csv")}
    variants = [("m_minus_router", "라우터 ②"), ("m_minus_requery", "재검색 ③"),
                ("m_minus_judge", "근거 판정 ③"), ("m_minus_compress", "압축 ③"),
                ("m_minus_cap", "출력 상한 ①"), ("m_minus_loop_breaker", "루프 끊기 ①")]
    acc = [float(rows[k]["accuracy_delta"]) * 100 for k, _ in variants]
    calls = [(float(rows[k]["total_calls_ratio"]) - 1) * 100 for k, _ in variants]
    time_ = [(float(rows[k]["time_ratio"]) - 1) * 100 for k, _ in variants]
    panels = [(acc, "정확도 변화 (%p)", "{:+.1f}"), (calls, "호출 수 변화 (%)", "{:+.0f}"),
              (time_, "시간 변화 (%)", "{:+.0f}")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1), sharey=True)
    ys = list(range(len(variants)))[::-1]
    for ax, (vals, title, fmt) in zip(axes, panels):
        ax.barh(ys, vals, height=0.52, color=C["m"], edgecolor="white", linewidth=1.0, zorder=3)
        ax.axvline(0, color="#9a9a9a", lw=0.9, zorder=4)
        lo, hi = min(vals + [0]), max(vals + [0])
        pad = (hi - lo) * 0.28 + 1e-9
        ax.set_xlim(lo - pad, hi + pad)
        for y, v in zip(ys, vals):
            ha = "left" if v >= 0 else "right"
            txt = fmt.format(v)
            if float(txt) == 0:  # '-0', '+0' 대신 0
                txt = "0"
            ax.text(v + (pad * 0.07 if v >= 0 else -pad * 0.07), y, txt, va="center", ha=ha,
                    fontsize=7.4, color=INK)
        ax.set_title(title, fontsize=8.8, color=INK, loc="left", pad=7)
        style_axes(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([n for _, n in variants], fontsize=8.6)
    # 주석: 유의한 것과 시간 초과의 영향
    axes[0].annotate("p = 2.3e-10\n(유일하게 유의)", xy=(acc[0], ys[0]), xytext=(acc[0] * 0.55, ys[0] - 1.25),
                     fontsize=7, color=INK2, ha="center",
                     arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.7))
    axes[2].text(time_[4] - 4, ys[4] - 0.62, "시간 초과 2건 영향", fontsize=6.9, color=INK2, ha="right")
    fig.text(0.01, -0.03, "각 변형은 같은 묶음의 M과 비교한 값. 절제는 1라운드 측정.", fontsize=7.4, color=INK2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig5_ablation.png")


# =========================================================================
# 그림 6. 검색 경로 판정 분포 (로그에서 계산)
# =========================================================================
def fig6_decisions():
    per_round = []
    for r in ("r1", "r2", "r3"):
        rows = [x for x in read_jsonl(RUNS / "main" / r / "m.jsonl") if x["route"] == "search"]
        per_round.append({x["qid"]: tuple(x["decisions"]) for x in rows})
    assert per_round[0] == per_round[1] == per_round[2], "라운드마다 판정이 다릅니다"
    rows = [x for x in read_jsonl(RUNS / "main" / "r1" / "m.jsonl") if x["route"] == "search"]
    print("  [fig6] (type, subtype):", Counter((x["type"], x.get("subtype")) for x in rows))

    def group(x):
        if x["type"] == "hotpotqa":
            return "HotpotQA"
        # SQuAD: 정답이 UNANSWERABLE 인지로 나눈다
        gold = [g.lower() for g in x["gold"]] if x.get("gold") else []
        unans = (x.get("subtype") in ("unanswerable", "impossible")) or not gold
        return "SQuAD 답할 수 없음" if unans else "SQuAD 답 있음"

    def cat(d):
        d = tuple(d)
        if d == ("ANSWER",):
            return "바로 ANSWER"
        if d == ("ABSTAIN",):
            return "바로 ABSTAIN"
        return "재검색 뒤 ANSWER" if d[-1] == "ANSWER" else "재검색 뒤 ABSTAIN"

    cats = ["바로 ANSWER", "재검색 뒤 ANSWER", "바로 ABSTAIN", "재검색 뒤 ABSTAIN"]
    cols = ["#00b894", "#6a4ce2", "#f2a600", "#ec4647"]
    gnames = ["HotpotQA", "SQuAD 답 있음", "SQuAD 답할 수 없음"]
    cnt = {g: Counter() for g in gnames}
    for x in rows:
        cnt[group(x)][cat(x["decisions"])] += 1
    for g in gnames:
        print("  [fig6]", g, dict(cnt[g]), "합", sum(cnt[g].values()))

    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    ys = list(range(len(gnames)))[::-1]
    for y, g in zip(ys, gnames):
        left = 0
        total = sum(cnt[g].values())
        for c, col in zip(cats, cols):
            v = cnt[g][c]
            if v == 0:
                continue
            ax.barh(y, v, left=left, height=0.52, color=col, edgecolor="white", linewidth=2.0, zorder=3,
                    label=c if y == ys[0] else None)
            if v >= 2:
                tc = "white" if col in ("#6a4ce2", "#ec4647") else INK
                ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=8, color=tc,
                        fontweight="bold", zorder=5)
            left += v
        ax.text(total + 0.5, y, f"{total}문항", va="center", fontsize=7.6, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels(gnames, fontsize=8.8)
    ax.set_xlim(0, 46)
    ax.set_xlabel("문항 수 (3라운드 모두 같은 분포)")
    style_axes(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.0), frameon=False, fontsize=7.8,
              handlelength=1.1, columnspacing=1.2)
    fig.tight_layout()
    save(fig, "fig6_decisions.png")


if __name__ == "__main__":
    fig1_flow()
    fig2_accuracy()
    fig3_scatter()
    fig4_time_breakdown()
    fig5_ablation()
    fig6_decisions()
