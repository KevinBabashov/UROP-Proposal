import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
from collections import defaultdict

import os
import sys
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from GameSetup import Agent, COOPERATE, DEFECT, ABSTAIN
from utility import welch_ttest, holm_bonferroni

import itertools
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
STRAT_DIR = os.path.join(ROOT, "strategies")

for p in (ROOT, STRAT_DIR):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

try:
    import deterministic_strategies
    import stochastic_strategies
    import probing_strategies
    import deceptive_strategies
    import evolutionary_strategies
    import group_aware_strategies
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Could not import one or more *_strategies.py modules.\n"
        f"Looked in:\n  - {ROOT}\n  - {STRAT_DIR}\n"
        "Fix: put the strategy files next to tournament_runner.py or in ./strategies/.\n"
        f"Original error: {e}"
    )


@dataclass
class StrategyOpponent:
    name: str
    func: Callable
    group: str

    def __post_init__(self):
        self.history: Dict[str, List[str]] = {}
        self.opponent_history: Dict[str, List[str]] = {}

    def reset_vs(self, opp_name: str):
        self.history[opp_name] = []
        self.opponent_history[opp_name] = []

    def decide_action(self, opponent, shared_trust=None):
        my_hist = self.history.get(opponent.name, [])
        opp_hist = self.opponent_history.get(opponent.name, [])
        return self.func(my_hist, opp_hist)


def payoff(a: str, b: str) -> Tuple[int, int]:
    if a == ABSTAIN or b == ABSTAIN:
        return 0, 0
    if a == COOPERATE and b == COOPERATE:
        return 3, 3
    if a == DEFECT and b == DEFECT:
        return -1, -1
    if a == DEFECT and b == COOPERATE:
        return 5, 0
    if a == COOPERATE and b == DEFECT:
        return 0, 5
    return 0, 0


def _extract_strategies(mod) -> List[Tuple[str, Callable]]:
    """
    Returns list of (name, fn) from a module.
    Supports:
      - strategies = [(name, fn), ...]
      - all_strategies = [fn, fn, ...] (names inferred from fn.__name__)
    """
    for attr in ("strategies", "STRATEGIES"):
        if hasattr(mod, attr):
            out = getattr(mod, attr)
            if isinstance(out, list) and out:
                norm = []
                for item in out:
                    if isinstance(item, tuple) and len(item) == 2:
                        norm.append((str(item[0]), item[1]))
                    elif callable(item):
                        norm.append((item.__name__, item))
                return norm

    for attr in ("all_strategies", "ALL_STRATEGIES"):
        if hasattr(mod, attr):
            out = getattr(mod, attr)
            if isinstance(out, list) and out:
                return [(fn.__name__, fn) for fn in out if callable(fn)]

    return []


def get_opponents() -> List[StrategyOpponent]:
    opps: List[StrategyOpponent] = []
    modules = [
        (deterministic_strategies, "Deterministic"),
        (stochastic_strategies, "Stochastic"),
        (probing_strategies, "Probing"),
        (deceptive_strategies, "Deceptive"),
        (evolutionary_strategies, "Evolutionary/group"),
        (group_aware_strategies, "Evolutionary/group"),
    ]

    for mod, group in modules:
        for name, fn in _extract_strategies(mod):
            opps.append(StrategyOpponent(name=str(name), func=fn, group=group))

    seen = set()
    uniq = []
    for o in opps:
        if o.name not in seen:
            seen.add(o.name)
            uniq.append(o)
    return uniq


def build_trust_agents(max_rounds: int = 25) -> List[Agent]:
    return [
        Agent(name="PersonalTrust", trust_model=1, max_rounds=max_rounds),
        Agent(name="TRAVOSLike", trust_model=2, max_rounds=max_rounds),
        Agent(name="Hearsay", trust_model=3, max_rounds=max_rounds),
        Agent(name="BayesianType", trust_model=4, max_rounds=max_rounds),
        Agent(name="Adversarial", trust_model=5, max_rounds=max_rounds),
    ]


def _ensure_agent_compat(agent: Agent):
    if not hasattr(agent, "strategy") and hasattr(agent, "strategy_fn"):
        agent.strategy = agent.strategy_fn

    if not hasattr(agent, "trust") or not isinstance(getattr(agent, "trust"), dict):
        agent.trust = {}

    if not hasattr(agent, "history") or not isinstance(getattr(agent, "history"), list):
        agent.history = []
    if not hasattr(agent, "opponent_history") or not isinstance(getattr(agent, "opponent_history"), list):
        agent.opponent_history = []

    if not hasattr(agent, "evidence") or not isinstance(getattr(agent, "evidence"), dict):
        agent.evidence = {}
    if not hasattr(agent, "beliefs") or not isinstance(getattr(agent, "beliefs"), dict):
        agent.beliefs = {}


def run_pair(agent: Agent, opp: StrategyOpponent, rounds: int, seed: int) -> int:
    random.seed(seed)
    np.random.seed(seed)

    agent.reset()
    _ensure_agent_compat(agent)

    # Do not carry trust/evidence across pairings.
    agent.trust.clear()
    agent.evidence.clear()
    agent.beliefs.clear()
    agent.history.clear()
    agent.opponent_history.clear()

    opp.reset_vs(agent.name)

    score_agent = 0
    for _ in range(rounds):
        a = agent.decide_action(opp, shared_trust={})
        b = opp.decide_action(agent, shared_trust={})

        pa, _ = payoff(a, b)
        score_agent += pa

        agent.history.append(a)
        agent.opponent_history.append(b)
        opp.history[agent.name].append(b)
        opp.opponent_history[agent.name].append(a)

        agent.update_trust(opp.name, b, my_action=a)

    return score_agent


def run_benchmark(agents: List[Agent], opponents: List[StrategyOpponent], rounds: int = 25, seeds: int = 5):
    scores: Dict[str, Dict[str, List[int]]] = {a.name: {} for a in agents}
    for a in agents:
        for opp in opponents:
            scores[a.name][opp.name] = []
            for s in range(seeds):
                scores[a.name][opp.name].append(run_pair(a, opp, rounds=rounds, seed=1000 * s + 17))
    return scores


def compute_metrics(
    scores: Dict[str, Dict[str, List[int]]],
    opponents: List[StrategyOpponent],
    *,
    rng_seed: int = 123,
    n_scalability_samples: int = 10,
    scalability_sample_sizes: Tuple[int, int, int] = (10, 20, 30),
) -> pd.DataFrame:
    rng = random.Random(rng_seed)

    opp_names = [o.name for o in opponents]
    group_map = {o.name: o.group for o in opponents}
    deceptive_set = {n for n, g in group_map.items() if "decept" in g.lower()}
    probing_set = {n for n, g in group_map.items() if "prob" in g.lower()}

    def as_float(v) -> float:
        if isinstance(v, (list, tuple, np.ndarray)):
            return float(np.mean(v)) if len(v) else float("nan")
        return float(v)

    def safe_mean(vals: List[float]) -> float:
        return float(np.mean(vals)) if len(vals) else float("nan")

    def safe_var(vals: List[float]) -> float:
        return float(np.var(vals)) if len(vals) >= 2 else float("nan")

    rows = []
    for agent_name, vs_dict in scores.items():
        available = [o for o in opp_names if o in vs_dict]
        all_vals = [as_float(vs_dict[o]) for o in available]

        cumulative_wealth = safe_mean(all_vals)
        stability_var = safe_var(all_vals)

        res_names = [o for o in available if (o in deceptive_set or o in probing_set)]
        res_vals = [as_float(vs_dict[o]) for o in res_names]
        resilience_mean = safe_mean(res_vals)

        scalability = {}
        for n in scalability_sample_sizes:
            n_eff = max(0, min(int(n), len(available)))
            if n_eff == 0:
                scalability[f"scal_mean_n{n}"] = float("nan")
                scalability[f"scal_var_n{n}"] = float("nan")
                continue

            subset_means = []
            k = max(1, min(int(n_scalability_samples), 50))
            for _ in range(k):
                subset = rng.sample(available, n_eff)
                subset_vals = [as_float(vs_dict[o]) for o in subset]
                subset_means.append(safe_mean(subset_vals))

            scalability[f"scal_mean_n{n}"] = safe_mean(subset_means)
            scalability[f"scal_var_n{n}"] = safe_var(subset_means)

        row = {
            "agent": agent_name,
            "cumulative_wealth_mean": cumulative_wealth,
            "stability_var": stability_var,
            "resilience_mean": resilience_mean,
            "n_opponents_used": len(available),
            "n_resilience_opponents": len(res_names),
        }
        row.update(scalability)
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("cumulative_wealth_mean", ascending=False, kind="mergesort").reset_index(drop=True)
    return df


def run_all_pairwise_welch_tests(
    scores: Dict[str, Dict[str, List[int]]],
    opponents: List[StrategyOpponent],
    *,
    agent_order: List[str] = None,   # optional: control row ordering
) -> pd.DataFrame:
    """
    Computes Welch tests for all pairwise agent comparisons and applies Holm-Bonferroni
    correction over the full family of tests. If there are 6 agents, yields 15 rows.
    """

    # Determine agent list from scores unless an explicit ordering is provided
    agents = list(scores.keys())
    if agent_order is not None:
        agents = [a for a in agent_order if a in scores]
    agents = [a for a in agents if a in scores]

    # Build per-agent vector of per-opponent means (unit of analysis = opponent)
    per_agent = {}
    for agent_name in agents:
        per_opp = scores[agent_name]
        per_agent[agent_name] = np.array(
            [np.mean(per_opp[o.name]) for o in opponents],
            dtype=float
        )

    # All pairs
    results = []
    pvals = {}
    for a, b in itertools.combinations(agents, 2):
        label = f"{a}_vs_{b}"
        t, p, dof = welch_ttest(per_agent[a], per_agent[b])
        pvals[label] = p
        results.append({
            "comparison": label,
            "t": t,
            "p_uncorrected": p,
            "dof": dof,
        })

    # Holm-Bonferroni across the whole family
    adj = holm_bonferroni(pvals)
    for r in results:
        r["p_holm_bonferroni"] = adj.get(r["comparison"], 1.0)

    df = pd.DataFrame(results)

    # Optional: sort by corrected p-value then uncorrected p for readability
    if not df.empty:
        df = df.sort_values(["p_holm_bonferroni", "p_uncorrected"], ascending=[True, True]).reset_index(drop=True)

    return df

def _scores_to_matrix(scores, agents, opponents):
    """
    Returns:
      A: (n_agents, n_opponents) matrix of mean score across seeds
      agent_names, opp_names
    """
    agent_names = [a.name for a in agents]
    opp_names = [o.name for o in opponents]

    A = np.full((len(agent_names), len(opp_names)), np.nan, dtype=float)

    for i, an in enumerate(agent_names):
        per_opp = scores.get(an, {})
        for j, on in enumerate(opp_names):
            v = per_opp.get(on, None)
            if v is None:
                continue
            # v is usually list[int] (seeds)
            if isinstance(v, (list, tuple, np.ndarray)):
                if len(v) == 0:
                    continue
                A[i, j] = float(np.mean(v))
            else:
                A[i, j] = float(v)

    return A, agent_names, opp_names


def save_heatmap_agents_vs_opponents(
    scores,
    agents,
    opponents,
    *,
    out_png="heatmap_agents_vs_opponents.png",
    out_pdf="heatmap_agents_vs_opponents.pdf",
    normalize_per_agent=False,
    max_xticks=40,
):
    """
    Full heatmap: rows = agents, cols = opponents.
    If normalize_per_agent=True, z-scores each agent row to highlight relative strengths.
    """
    A, agent_names, opp_names = _scores_to_matrix(scores, agents, opponents)

    if normalize_per_agent:
        # z-score per row, ignoring NaNs
        row_means = np.nanmean(A, axis=1, keepdims=True)
        row_stds = np.nanstd(A, axis=1, keepdims=True)
        row_stds[row_stds == 0] = 1.0
        A_plot = (A - row_means) / row_stds
        title = "Agent vs Opponent (row-normalized z-score)"
        cbar_label = "z-score (per agent)"
    else:
        A_plot = A
        title = "Agent vs Opponent (mean score across seeds)"
        cbar_label = "mean score"

    # Figure sizing: scale with number of opponents, but cap to keep it readable.
    n_agents, n_opps = A_plot.shape
    fig_w = min(22, max(9, 0.25 * n_opps))
    fig_h = max(3.5, 0.6 * n_agents)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(A_plot, aspect="auto", interpolation="nearest")

    ax.set_title(title)
    ax.set_ylabel("Agent")
    ax.set_yticks(range(n_agents))
    ax.set_yticklabels(agent_names)

    # Opponent ticks: too many labels will be unreadable; downsample.
    if n_opps <= max_xticks:
        xtick_idx = list(range(n_opps))
    else:
        step = max(1, n_opps // max_xticks)
        xtick_idx = list(range(0, n_opps, step))

    ax.set_xticks(xtick_idx)
    ax.set_xticklabels([opp_names[k] for k in xtick_idx], rotation=90, fontsize=7)
    ax.set_xlabel("Opponent strategy")

    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label(cbar_label)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def save_heatmap_agents_vs_groups(
    scores,
    agents,
    opponents,
    *,
    out_png="heatmap_agents_vs_groups.png",
    out_pdf="heatmap_agents_vs_groups.pdf",
    normalize_per_agent=False,
    group_order=("Deterministic", "Stochastic", "Probing", "Deceptive", "Evolutionary/group"),
):
    """
    Group-averaged heatmap: rows = agents, cols = opponent groups.
    Much more readable for papers.
    """
    opp_group = {o.name: o.group for o in opponents}

    # Collect per agent per group values
    grouped = {a.name: defaultdict(list) for a in agents}
    for a in agents:
        per_opp = scores.get(a.name, {})
        for oname, v in per_opp.items():
            g = opp_group.get(oname, "Other")
            if isinstance(v, (list, tuple, np.ndarray)):
                if len(v) == 0:
                    continue
                grouped[a.name][g].append(float(np.mean(v)))
            else:
                grouped[a.name][g].append(float(v))

    # Decide which groups to show and in what order
    groups_present = set()
    for a in agents:
        groups_present |= set(grouped[a.name].keys())

    groups = [g for g in group_order if g in groups_present]
    # Append any remaining groups not in group_order
    for g in sorted(groups_present):
        if g not in groups:
            groups.append(g)

    agent_names = [a.name for a in agents]
    A = np.full((len(agent_names), len(groups)), np.nan, dtype=float)

    for i, an in enumerate(agent_names):
        for j, g in enumerate(groups):
            vals = grouped[an].get(g, [])
            if vals:
                A[i, j] = float(np.mean(vals))

    if normalize_per_agent:
        row_means = np.nanmean(A, axis=1, keepdims=True)
        row_stds = np.nanstd(A, axis=1, keepdims=True)
        row_stds[row_stds == 0] = 1.0
        A_plot = (A - row_means) / row_stds
        title = "Agent vs Opponent Group (row-normalized z-score)"
        cbar_label = "z-score (per agent)"
    else:
        A_plot = A
        title = "Agent vs Opponent Group (mean score across seeds)"
        cbar_label = "mean score"

    fig_w = max(7.5, 1.3 * len(groups))
    fig_h = max(3.5, 0.6 * len(agent_names))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(A_plot, aspect="auto", interpolation="nearest")

    ax.set_title(title)
    ax.set_ylabel("Agent")
    ax.set_yticks(range(len(agent_names)))
    ax.set_yticklabels(agent_names)

    ax.set_xlabel("Opponent group")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label(cbar_label)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def print_top_performers(scores, opponents, *, top_k=10):
    """
    Prints:
      1) Top agents by overall mean score across opponents (seed-averaged per opponent).
      2) Top benchmark opponents by average score they ALLOW agents to achieve
         (higher = easier opponents, lower = harder opponents).
      3) Top opponents per agent (who each agent performs best against).
    """
    opp_names = [o.name for o in opponents]
    agent_names = list(scores.keys())

    # Build agent x opponent matrix of seed-averaged means
    M = np.full((len(agent_names), len(opp_names)), np.nan, dtype=float)
    for i, a in enumerate(agent_names):
        per_opp = scores[a]
        for j, o in enumerate(opp_names):
            v = per_opp.get(o, None)
            if v is None:
                continue
            if isinstance(v, (list, tuple, np.ndarray)):
                if len(v) == 0:
                    continue
                M[i, j] = float(np.mean(v))
            else:
                M[i, j] = float(v)

   
    agent_means = np.nanmean(M, axis=1)
    df_agents = pd.DataFrame({"agent": agent_names, "mean_score": agent_means})
    df_agents = df_agents.sort_values("mean_score", ascending=False, kind="mergesort").reset_index(drop=True)

    print("\n=== Top agents overall (mean across opponents) ===")
    print(df_agents.head(top_k).to_string(index=False))

    
    opp_means = np.nanmean(M, axis=0)
    df_opps = pd.DataFrame({"opponent": opp_names, "avg_agent_score_vs_opponent": opp_means})
    df_opps = df_opps.sort_values("avg_agent_score_vs_opponent", ascending=False, kind="mergesort").reset_index(drop=True)

    print(f"\n=== Easiest benchmark opponents (top {top_k}, highest avg agent score) ===")
    print(df_opps.head(top_k).to_string(index=False))

    print(f"\n=== Hardest benchmark opponents (top {top_k}, lowest avg agent score) ===")
    print(df_opps.tail(top_k).sort_values("avg_agent_score_vs_opponent", ascending=True).to_string(index=False))

 
    print(f"\n=== Top {top_k} opponents per agent (best matchups) ===")
    for i, a in enumerate(agent_names):
        s = pd.Series(M[i, :], index=opp_names, dtype=float).dropna().sort_values(ascending=False)
        top = s.head(top_k)
        print(f"\n[{a}]")
        for name, val in top.items():
            print(f"  {name}: {val:.3f}")


    df_agents.to_csv("top_agents_overall.csv", index=False)
    df_opps.to_csv("benchmark_opponents_by_avg_agent_score.csv", index=False)
    print("\nWrote top_agents_overall.csv and benchmark_opponents_by_avg_agent_score.csv")




def compute_category_means_clean(
    scores: dict,
    opponents: list,
    *,
    category_order=("Deterministic", "Stochastic", "Probing", "Deceptive", "Evolutionary/group"),
    # short labels used in column names
    category_labels=None,
    include_counts=True,
    decimals=3,
) -> pd.DataFrame:
    """
    Output columns (example):
      det_mean, det_n, sto_mean, sto_n, prob_mean, prob_n, dec_mean, dec_n, evo_mean, evo_n
    Means are: average over opponents in that category, after averaging over seeds per opponent.
    """
    if category_labels is None:
        category_labels = {
            "Deterministic": "det",
            "Stochastic": "sto",
            "Probing": "prob",
            "Deceptive": "dec",
            "Evolutionary/group": "evo",
            "Other": "oth",
        }

    opp_to_cat = {o.name: o.group for o in opponents}

    rows = []
    for agent_name, per_opp in scores.items():
        cat_vals = defaultdict(list)

        for opp_name, seed_scores in per_opp.items():
            cat = opp_to_cat.get(opp_name, "Other")
            if isinstance(seed_scores, (list, tuple, np.ndarray)):
                if len(seed_scores) == 0:
                    continue
                v = float(np.mean(seed_scores))
            else:
                v = float(seed_scores)
            cat_vals[cat].append(v)

        row = {"agent": agent_name}
        for cat in category_order:
            short = category_labels.get(cat, cat.lower().replace("/", "_").replace(" ", "_"))
            vals = cat_vals.get(cat, [])
            row[f"{short}_mean"] = round(float(np.mean(vals)), decimals) if len(vals) else float("nan")
            if include_counts:
                row[f"{short}_n"] = int(len(vals))
        rows.append(row)

    return pd.DataFrame(rows)


def append_category_means_to_metrics(metrics_df: pd.DataFrame, cat_df: pd.DataFrame) -> pd.DataFrame:
    # keeps metrics_df order, just adds the new columns
    return metrics_df.merge(cat_df, on="agent", how="left")


def plot_avg_score_by_group(
    scores: dict,
    opponents: list,
    *,
    agent_names=("PersonalTrust", "TRAVOSLike", "Hearsay", "BayesianType", "Adversarial"),
    group_order=("Deterministic", "Stochastic", "Probing", "Deceptive", "Evolutionary/group"),
    out_png="avg_score_by_group.png",
    out_pdf="avg_score_by_group.pdf",
):
    """
    Grouped bar chart:
      x-axis = opponent groups
      bars = agents in agent_names
      y = mean score (seed-averaged per opponent, then averaged across opponents in group)

    This excludes DefectiveAgent and includes BayesianType.
    """
    from collections import defaultdict
    import numpy as np
    import matplotlib.pyplot as plt

    # opponent -> group
    opp_to_group = {o.name: o.group for o in opponents}

    # compute mean-per-group per agent
    group_means_by_agent = {}
    groups_present = set()

    for a in agent_names:
        if a not in scores:
            continue
        per_opp = scores[a]
        gvals = defaultdict(list)

        for opp_name, seed_scores in per_opp.items():
            g = opp_to_group.get(opp_name, "Other")
            groups_present.add(g)

            if isinstance(seed_scores, (list, tuple, np.ndarray)):
                if len(seed_scores) == 0:
                    continue
                v = float(np.mean(seed_scores))
            else:
                v = float(seed_scores)
            gvals[g].append(v)

        group_means_by_agent[a] = {g: (float(np.mean(vs)) if vs else np.nan) for g, vs in gvals.items()}

    # decide group order (use provided order, then any extras)
    groups = [g for g in group_order if g in groups_present]
    for g in sorted(groups_present):
        if g not in groups:
            groups.append(g)

    agents_used = [a for a in agent_names if a in group_means_by_agent]

    # build plot
    x = np.arange(len(groups))
    n = max(1, len(agents_used))
    width = 0.8 / n

    fig, ax = plt.subplots(figsize=(max(9, 1.6 * len(groups)), 4.5))

    for i, a in enumerate(agents_used):
        y = [group_means_by_agent[a].get(g, np.nan) for g in groups]
        ax.bar(x + (i - (n - 1) / 2) * width, y, width, label=a)

    ax.set_title("Average score by opponent group (bars = trust models)")
    ax.set_ylabel("Average score")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=25, ha="right")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

def main():
    rounds = 25
    seeds = 5

    opponents = get_opponents()
    if len(opponents) == 0:
        raise RuntimeError(
            "Loaded 0 opponents.\n"
            "Fix:\n"
            "  1) Ensure each *_strategies.py exports either:\n"
            "       - strategies = [(name, fn), ...], OR\n"
            "       - all_strategies = [fn, fn, ...]\n"
            "  2) Ensure tournament_runner.py can import those modules (same dir or ./strategies).\n"
        )

    agents = build_trust_agents(max_rounds=rounds)
    scores = run_benchmark(agents, opponents, rounds=rounds, seeds=seeds)

    plot_avg_score_by_group(
    scores,
    opponents,
    agent_names=("PersonalTrust", "TRAVOSLike", "Hearsay", "BayesianType", "Adversarial"),
    out_png="avg_score_by_group.png",
    out_pdf="avg_score_by_group.pdf",
    )
    print("Wrote avg_score_by_group.(png/pdf)")

    print_top_performers(scores, opponents, top_k=10)

    metrics_df = compute_metrics(scores, opponents)

    cat_df = compute_category_means_clean(scores, opponents)

    metrics_df = append_category_means_to_metrics(metrics_df, cat_df)
    metrics_df.to_csv("metrics_summary.csv", index=False)

    tests_df = run_all_pairwise_welch_tests(
    scores,
    opponents,
    agent_order=[
        "PersonalTrust", "TRAVOSLike", "Hearsay", "BayesianType", "Adversarial", "DefectiveAgent"
    ],
)

    print("\n=== Metrics (per-opponent seed-averaged) ===")
    print(metrics_df.to_string(index=False))

    print("\n=== Welch tests (Holm-Bonferroni corrected) ===")
    print(tests_df.to_string(index=False))

    metrics_df.to_csv("metrics_summary.csv", index=False)
    tests_df.to_csv("welch_tests.csv", index=False)
    print("\nWrote metrics_summary.csv and welch_tests.csv")

    save_heatmap_agents_vs_opponents(
        scores,
        agents,
        opponents,
        out_png="heatmap_agents_vs_opponents.png",
        out_pdf="heatmap_agents_vs_opponents.pdf",
        normalize_per_agent=False,   # set True if you want row-normalized comparison
    )

    save_heatmap_agents_vs_groups(
        scores,
        agents,
        opponents,
        out_png="heatmap_agents_vs_groups.png",
        out_pdf="heatmap_agents_vs_groups.pdf",
        normalize_per_agent=False,   # set True if you want row-normalized comparison
    )
    print("Wrote heatmap_agents_vs_opponents.(png/pdf) and heatmap_agents_vs_groups.(png/pdf)")




if __name__ == "__main__":
    main()

