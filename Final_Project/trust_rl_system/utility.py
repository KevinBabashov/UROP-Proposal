# utility.py (REPLACE ENTIRE FILE)
import math
from typing import Dict, Tuple

import numpy as np
import matplotlib.pyplot as plt


def plot_scores(scores, title="Agent Scores"):
    agents = list(scores.keys())
    totals = [scores[a] for a in agents]
    plt.figure()
    plt.bar(agents, totals)
    plt.title(title)
    plt.ylabel("Score")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_scores_over_time(scores_over_time, title="Scores Over Time"):
    plt.figure()
    for agent, scores in scores_over_time.items():
        plt.plot(scores, label=agent)
    plt.title(title)
    plt.xlabel("Round")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.show()


def welch_ttest(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """
    Welch's two-sample t-test (unequal variances), returns (t, p_two_sided, dof).

    If scipy is installed, replace the p-value portion with scipy.stats.t.sf for a true t CDF.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]

    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return float("nan"), float("nan"), float("nan")

    mx, my = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))

    denom = math.sqrt(vx / nx + vy / ny)
    if denom == 0:
        return float("nan"), float("nan"), float("nan")

    t = (mx - my) / denom

    num = (vx / nx + vy / ny) ** 2
    den = (vx * vx) / (nx * nx * (nx - 1)) + (vy * vy) / (ny * ny * (ny - 1))
    dof = num / den if den > 0 else float("nan")

    if not math.isfinite(dof) or dof <= 0:
        p = float("nan")
    else:
        z = abs(t)
        p = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))))
        p = float(min(max(p, 0.0), 1.0))

    return float(t), float(p), float(dof)


def holm_bonferroni(pvals: Dict[str, float], alpha: float = 0.05) -> Dict[str, float]:
    """
    Holm–Bonferroni adjusted p-values.
    """
    items = [(k, float(v)) for k, v in pvals.items()]
    items = [(k, (v if math.isfinite(v) else 1.0)) for k, v in items]
    items.sort(key=lambda kv: kv[1])

    m = len(items)
    adjusted: Dict[str, float] = {}

    prev_adj = 0.0
    for i, (k, p) in enumerate(items):
        adj = (m - i) * p
        adj = max(adj, prev_adj)
        adj = min(adj, 1.0)
        adjusted[k] = adj
        prev_adj = adj

    return adjusted


