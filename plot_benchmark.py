"""
FILE PURPOSE:
Generates 4 explanatory visualizations from benchmark_results.json:
1. chart1_pareto_tradeoff.png    : Win Rate & Score vs. Decision Time (Pareto Frontier)
2. chart2_h2h_breakdown.png      : Stacked Win/Tie/Loss Split + Paired Score Margins
3. chart3_score_distributions.png: Game Score Consistency (Boxplot + Jittered Games)
4. chart4_turn_progression.png   : Cumulative Score Trajectory (Early vs. Endgame Surge)
"""

import json
import os
import random
import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "Random": "#94a3b8",
    "Greedy": "#3b82f6",
    "Heuristic": "#10b981",
    "Beam": "#8b5cf6",
}


def load_data(path="benchmark_results.json"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"'{path}' not found. Run benchmark.py first.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_pareto_tradeoff(data, out="chart1_pareto_tradeoff.png"):
    agents = list(data["agents"].keys())
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=200)
    fig.patch.set_facecolor("white")

    xs, ys = [], []
    for name in agents:
        info = data["agents"][name]
        x = max(info["avg_ms"], 0.05)
        y = info["win_rate"]
        score = info["avg_score"]
        xs.append(x)
        ys.append(y)

        ax.scatter(
            x,
            y,
            s=score * 1.4,
            color=COLORS.get(name, "#64748b"),
            edgecolors="#0f172a",
            linewidth=1.5,
            zorder=4,
        )
        offset_x = -165 if name == "Beam" else 14
        offset_y = -18 if name == "Beam" else 14
        ax.annotate(
            f"{name}\nWin: {y:.1f}% | Avg: {score:.1f} pts\n({info['avg_ms']:.2f} ms/turn)",
            xy=(x, y),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec=COLORS.get(name, "#94a3b8"), lw=1.2),
        )

    order = np.argsort(xs)
    ax.plot([xs[i] for i in order], [ys[i] for i in order], linestyle="--", color="#64748b", alpha=0.7, zorder=2)

    ax.axvspan(0.03, 50, color="#ecfdf5", alpha=0.55, label="Real-Time UI Zone (< 50 ms)")
    ax.axvspan(50, 5000, color="#f5f3ff", alpha=0.55, label="Deep Search Zone (Lookahead + Endgame)")

    ax.set_xscale("log")
    ax.set_xlim(0.1, 6000)
    ax.set_ylim(25, 70)
    ax.set_xlabel("Average Decision Latency per Turn (ms, Log Scale)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Tournament Win Rate (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("Speed vs. Strength Pareto Trade-Off (Bubble Size = Avg Score)", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


def plot_h2h_breakdown(data, out="chart2_h2h_breakdown.png"):
    h2h = data.get("h2h", [])
    if not h2h:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, max(4.2, len(h2h) * 1.4)), dpi=200)
    fig.patch.set_facecolor("white")

    labels = [f"{r['a']} (A)\nvs\n{r['b']} (B)" for r in h2h]
    y = np.arange(len(h2h))

    a_pcts, t_pcts, b_pcts = [], [], []
    for r in h2h:
        total = max(1, r["a_wins"] + r["b_wins"] + r["ties"])
        a_pcts.append(r["a_wins"] / total * 100.0)
        t_pcts.append(r["ties"] / total * 100.0)
        b_pcts.append(r["b_wins"] / total * 100.0)

    axes[0].barh(y, a_pcts, color="#3b82f6", height=0.5, label="Player A Wins")
    axes[0].barh(y, t_pcts, left=a_pcts, color="#cbd5e1", height=0.5, label="Ties")
    left_b = [a + t for a, t in zip(a_pcts, t_pcts)]
    axes[0].barh(y, b_pcts, left=left_b, color="#8b5cf6", height=0.5, label="Player B Wins")
    axes[0].axvline(50, color="#ef4444", linestyle="--", linewidth=1.3)

    for idx, r in enumerate(h2h):
        axes[0].text(a_pcts[idx] / 2, idx, f"{r['a']}:\n{r['a_wins']}W ({a_pcts[idx]:.0f}%)", va="center", ha="center", color="white", fontweight="bold", fontsize=9)
        axes[0].text(left_b[idx] + b_pcts[idx] / 2, idx, f"{r['b']}:\n{r['b_wins']}W ({b_pcts[idx]:.0f}%)", va="center", ha="center", color="white", fontweight="bold", fontsize=9)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 100)
    axes[0].set_xlabel("Share of Games (%)")
    axes[0].set_title("Head-to-Head Match Outcomes", fontsize=12, fontweight="bold")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False)

    b_adv = [-r["mean_diff"] for r in h2h]
    errs = [r["diff_margin"] for r in h2h]
    axes[1].barh(y, b_adv, xerr=errs, color="#8b5cf6", alpha=0.88, capsize=5, height=0.45)
    axes[1].axvline(0, color="#0f172a", linestyle="--", linewidth=1.2)

    for idx, (val, err) in enumerate(zip(b_adv, errs)):
        axes[1].text(val + (err + 2 if val >= 0 else -err - 2), idx, f"{val:+.1f} pts\n(±{err:.1f})", va="center", ha="left" if val >= 0 else "right", fontweight="bold", fontsize=9.5)

    axes[1].set_yticks(y)
    axes[1].set_yticklabels([r["matchup"] for r in h2h], fontweight="bold")
    axes[1].invert_yaxis()
    axes[1].set_xlim(-20, 55)
    axes[1].set_xlabel("Player B Point Advantage per Game (B − A ± 95% CI)")
    axes[1].set_title("Paired Score Advantage Over Opponent", fontsize=12, fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


def plot_score_distributions(data, out="chart3_score_distributions.png"):
    agents = [a for a in data["agents"] if data["agents"][a].get("scores")]
    if not agents:
        return

    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
    fig.patch.set_facecolor("white")

    score_lists = [data["agents"][a]["scores"] for a in agents]
    bp = ax.boxplot(
        score_lists,
        tick_labels=agents,
        patch_artist=True,
        widths=0.42,
        showmeans=True,
        meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="gold", markersize=7),
    )

    rng = random.Random(42)
    for idx, (name, scores) in enumerate(zip(agents, score_lists), start=1):
        bp["boxes"][idx - 1].set_facecolor(COLORS.get(name, "#94a3b8"))
        bp["boxes"][idx - 1].set_alpha(0.55)
        jitter = [idx + rng.uniform(-0.12, 0.12) for _ in scores]
        ax.scatter(jitter, scores, color=COLORS.get(name, "#334155"), alpha=0.8, s=26, zorder=3)
        ax.text(idx, max(scores) + 12, f"Mean: {np.mean(scores):.1f}\nSD: {np.std(scores):.1f}", ha="center", fontsize=9, fontweight="bold")

    ax.set_ylabel("Final Game Score (Points)", fontsize=10.5, fontweight="bold")
    ax.set_title("Score Consistency & Variance Across Games (Gold Diamond = Mean)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


def plot_turn_progression(data, out="chart4_turn_progression.png"):
    agents = [a for a in data["agents"] if data["agents"][a].get("trajectories")]
    if not agents:
        return

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=200)
    fig.patch.set_facecolor("white")

    for name in agents:
        trajs = data["agents"][name]["trajectories"]
        max_len = max(len(t) for t in trajs)
        padded = np.array([t + [t[-1]] * (max_len - len(t)) for t in trajs], dtype=float)
        mean_curve = padded.mean(axis=0)
        sem_curve = padded.std(axis=0) / np.sqrt(len(trajs))
        turns = np.arange(max_len)

        color = COLORS.get(name, "#475569")
        ax.plot(turns, mean_curve, label=f"{name} (Final: {mean_curve[-1]:.1f})", color=color, linewidth=2.4)
        ax.fill_between(turns, mean_curve - sem_curve, mean_curve + sem_curve, color=color, alpha=0.16)

    ax.set_xlabel("Agent Turn Number", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Cumulative Score (± 1 SE)", fontsize=10.5, fontweight="bold")
    ax.set_title("Cumulative Score Trajectory: Early Rush vs. Midgame & Endgame Overtake", fontsize=12, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    results = load_data()
    plot_pareto_tradeoff(results)
    plot_h2h_breakdown(results)
    plot_score_distributions(results)
    plot_turn_progression(results)