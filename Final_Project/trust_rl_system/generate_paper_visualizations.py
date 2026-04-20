"""
Generate paper-ready figures for the promissory and POMDP trust models.

Outputs are written to ../paper_figures by default when run from this file:

    python3 -B trust_rl_system/generate_paper_visualizations.py
"""

from __future__ import annotations

import os
import random
import tempfile
from typing import Callable, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "trust_rl_system_mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from trust_rl_system.cda_nash_equilibrium import ACTIONS, analyze_cda_nash
    from trust_rl_system.pomdp_trust_model import POMDPTrustAgent
    from trust_rl_system.promissory_trust_game import (
        PromissoryAgent,
        PromissoryDilemma,
        full_deceiver,
        honest_full,
        honest_half,
        noisy_deceiver,
        partial_deceiver,
        proportional_reciprocator,
        skeptical_reciprocator,
        transparent_selfish,
        trust_builder_then_exploit,
    )
except ModuleNotFoundError:
    from cda_nash_equilibrium import ACTIONS, analyze_cda_nash
    from pomdp_trust_model import POMDPTrustAgent
    from promissory_trust_game import (
        PromissoryAgent,
        PromissoryDilemma,
        full_deceiver,
        honest_full,
        honest_half,
        noisy_deceiver,
        partial_deceiver,
        proportional_reciprocator,
        skeptical_reciprocator,
        transparent_selfish,
        trust_builder_then_exploit,
    )


ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(ROOT)
DEFAULT_OUTDIR = os.path.join(PROJECT_ROOT, "paper_figures")
ROUNDS = 25
SEEDS = 50

STATE_ORDER = ["honest", "partial", "deceptive", "cautious_honest", "nonparticipant"]
STATE_LABELS = {
    "honest": "Honest",
    "partial": "Partial",
    "deceptive": "Deceptive",
    "cautious_honest": "Cautious honest",
    "nonparticipant": "Nonparticipant",
}
STATE_COLORS = {
    "honest": "#0072B2",
    "partial": "#009E73",
    "deceptive": "#D55E00",
    "cautious_honest": "#CC79A7",
    "nonparticipant": "#6A6A6A",
}

OPPONENTS: Tuple[Tuple[str, Callable], ...] = (
    ("Honest full", honest_full),
    ("Honest half", honest_half),
    ("Partial deceiver", partial_deceiver),
    ("Full deceiver", full_deceiver),
    ("Trust-builder exploit", trust_builder_then_exploit),
    ("Transparent selfish", transparent_selfish),
    ("Noisy deceiver", noisy_deceiver),
)

PANEL_OPPONENTS: Tuple[Tuple[str, Callable], ...] = (
    ("Honest full", honest_full),
    ("Partial deceiver", partial_deceiver),
    ("Full deceiver", full_deceiver),
    ("Trust-builder exploit", trust_builder_then_exploit),
)


def ensure_outdir(outdir: str) -> str:
    os.makedirs(outdir, exist_ok=True)
    return outdir


def save_figure(fig, outdir: str, stem: str):
    png = os.path.join(outdir, f"{stem}.png")
    pdf = os.path.join(outdir, f"{stem}.pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.8)
    ax.set_axisbelow(True)


def make_subject(agent_name: str):
    if agent_name == "POMDPTrust":
        return POMDPTrustAgent(name="POMDPTrust")
    if agent_name == "SkepticalTrust":
        return PromissoryAgent(
            name="SkepticalTrust",
            policy=skeptical_reciprocator,
            trust_threshold=0.45,
        )
    if agent_name == "ProportionalTrust":
        return PromissoryAgent(name="ProportionalTrust", policy=proportional_reciprocator)
    raise ValueError(f"unknown subject agent: {agent_name}")


def run_match_trace(
    subject,
    opponent_name: str,
    opponent_policy: Callable,
    *,
    rounds: int = ROUNDS,
    seed: int = 17,
) -> Tuple[float, float, List[Dict[str, float]]]:
    random.seed(seed)
    game = PromissoryDilemma()
    actor = PromissoryAgent(opponent_name, opponent_policy)
    subject.reset_all()
    actor.reset_all()

    score_subject = 0.0
    score_actor = 0.0
    trace: List[Dict[str, float]] = []

    def append_trace(round_index: int, phase: str, record=None):
        belief = getattr(subject, "beliefs", {}).get(opponent_name, {})
        row: Dict[str, float] = {
            "round": round_index,
            "phase": phase,
            "opponent": opponent_name,
            "subject": subject.name,
            "subject_score": score_subject,
            "actor_score": score_actor,
            "subject_participates": float("nan"),
            "subject_delivery": float("nan"),
            "actor_delivery": float("nan"),
            "actor_promise": float("nan"),
            "subject_cda_action": "",
            "actor_cda_action": "",
            "subject_cda_nash_payoff": float("nan"),
            "actor_cda_nash_payoff": float("nan"),
            "subject_trust": subject.trust_for(opponent_name),
            "expected_fulfillment": float("nan"),
            "deception_probability": float("nan"),
            "action_value_abstain": float("nan"),
            "action_value_deceive": float("nan"),
            "action_value_cooperate_0.25": float("nan"),
            "action_value_cooperate_0.50": float("nan"),
            "action_value_cooperate_1.00": float("nan"),
            "action_value_participate_0.25": float("nan"),
            "action_value_participate_0.50": float("nan"),
            "action_value_participate_1.00": float("nan"),
            "nash_prior_cooperate": float("nan"),
            "nash_prior_deceive": float("nan"),
            "nash_prior_abstain": float("nan"),
        }
        for state in STATE_ORDER:
            row[f"posterior_{state}"] = belief.get(state, float("nan"))
        if hasattr(subject, "posterior_summary"):
            summary = subject.posterior_summary(opponent_name)
            row["expected_fulfillment"] = summary["expected_fulfillment"]
            row["deception_probability"] = summary["deception_probability"]
        if hasattr(subject, "last_action_values"):
            action_values = subject.last_action_values.get(opponent_name, {})
            row["action_value_abstain"] = action_values.get("abstain", float("nan"))
            row["action_value_deceive"] = action_values.get("deceive", float("nan"))
            row["action_value_cooperate_0.25"] = action_values.get("cooperate_0.25", float("nan"))
            row["action_value_cooperate_0.50"] = action_values.get("cooperate_0.50", float("nan"))
            row["action_value_cooperate_1.00"] = action_values.get("cooperate_1.00", float("nan"))
            row["action_value_participate_0.25"] = action_values.get("participate_0.25", float("nan"))
            row["action_value_participate_0.50"] = action_values.get("participate_0.50", float("nan"))
            row["action_value_participate_1.00"] = action_values.get("participate_1.00", float("nan"))
            row["nash_prior_cooperate"] = action_values.get("nash_prior_cooperate", float("nan"))
            row["nash_prior_deceive"] = action_values.get("nash_prior_deceive", float("nan"))
            row["nash_prior_abstain"] = action_values.get("nash_prior_abstain", float("nan"))
        if record is not None:
            row["subject_participates"] = float(record.move_a.participates)
            row["subject_delivery"] = record.move_a.delivery
            row["actor_delivery"] = record.move_b.delivery
            row["actor_promise"] = record.move_b.promise
            row["subject_cda_action"] = record.cda_action_a
            row["actor_cda_action"] = record.cda_action_b
            row["subject_cda_nash_payoff"] = record.cda_nash_payoff_a
            row["actor_cda_nash_payoff"] = record.cda_nash_payoff_b
        trace.append(row)

    if hasattr(subject, "belief_for"):
        subject.belief_for(opponent_name)
    append_trace(0, "prior")

    for round_index in range(1, rounds + 1):
        record = game.play_round(subject, actor, round_index - 1)
        score_subject += record.payoff_a
        score_actor += record.payoff_b
        append_trace(round_index, "posterior", record)

    return score_subject, score_actor, trace


def run_summary_experiment() -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    traces = []
    for subject_name in ("POMDPTrust", "SkepticalTrust", "ProportionalTrust"):
        for opponent_name, opponent_policy in OPPONENTS:
            for seed in range(SEEDS):
                subject = make_subject(subject_name)
                score_subject, score_actor, trace = run_match_trace(
                    subject,
                    opponent_name,
                    opponent_policy,
                    rounds=ROUNDS,
                    seed=1000 * seed + 17,
                )
                abstentions = sum(1 for row in trace if row["phase"] == "posterior" and row["subject_participates"] == 0.0)
                final_row = trace[-1]
                rows.append(
                    {
                        "subject": subject_name,
                        "opponent": opponent_name,
                        "seed": seed,
                        "subject_score": score_subject,
                        "actor_score": score_actor,
                        "abstention_rate": abstentions / ROUNDS,
                        "final_trust": subject.trust_for(opponent_name),
                        "final_expected_fulfillment": final_row["expected_fulfillment"],
                        "final_deception_probability": final_row["deception_probability"],
                    }
                )
                for row in trace:
                    row = dict(row)
                    row["seed"] = seed
                    traces.append(row)
    return pd.DataFrame(rows), pd.DataFrame(traces)


def generate_posterior_dynamics(outdir: str, trace_df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), sharex=True, sharey=True)
    for ax, (opponent_name, _policy) in zip(axes.flat, PANEL_OPPONENTS):
        data = trace_df[
            (trace_df["subject"] == "POMDPTrust")
            & (trace_df["opponent"] == opponent_name)
            & (trace_df["seed"] == 0)
        ].sort_values("round")
        for state in STATE_ORDER:
            ax.plot(
                data["round"],
                data[f"posterior_{state}"],
                label=STATE_LABELS[state],
                color=STATE_COLORS[state],
                linewidth=2.0,
            )
        ax.set_title(opponent_name)
        ax.set_ylim(-0.02, 1.02)
        style_axes(ax)
    for ax in axes[-1, :]:
        ax.set_xlabel("Round")
    for ax in axes[:, 0]:
        ax.set_ylabel("Posterior probability")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Bayesian belief updates over hidden opponent type", y=0.99, fontsize=14)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    return save_figure(fig, outdir, "fig1_pomdp_posterior_dynamics")


def generate_exploit_trajectory(outdir: str, trace_df: pd.DataFrame):
    data = trace_df[
        (trace_df["subject"] == "POMDPTrust")
        & (trace_df["opponent"] == "Trust-builder exploit")
        & (trace_df["seed"] == 0)
        & (trace_df["phase"] == "posterior")
    ].sort_values("round")

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.3), sharex=True)
    axes[0].plot(data["round"], data["actor_promise"], label="Actor promise", color="#0072B2", linewidth=2.0)
    axes[0].plot(data["round"], data["actor_delivery"], label="Actor delivery", color="#D55E00", linewidth=2.0)
    axes[0].plot(data["round"], data["subject_delivery"], label="Subject delivery", color="#009E73", linewidth=2.0)
    axes[0].set_ylabel("Promise / delivery")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(frameon=False, ncol=3, loc="upper right")
    style_axes(axes[0])

    axes[1].plot(
        data["round"],
        data["expected_fulfillment"],
        label="Expected fulfillment",
        color="#0072B2",
        linewidth=2.0,
    )
    axes[1].plot(
        data["round"],
        data["deception_probability"],
        label="P(deceptive)",
        color="#D55E00",
        linewidth=2.0,
    )
    axes[1].set_ylabel("Belief statistic")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].legend(frameon=False, ncol=2, loc="center right")
    style_axes(axes[1])

    participate = data["subject_participates"].astype(float)
    axes[2].step(data["round"], participate, where="mid", color="#6A6A6A", linewidth=2.0)
    axes[2].fill_between(data["round"], 0, participate, step="mid", color="#BDBDBD", alpha=0.35)
    axes[2].set_ylabel("Participates")
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(["No", "Yes"])
    axes[2].set_xlabel("Round")
    style_axes(axes[2])

    fig.suptitle("Trust-building exploitation produces posterior shift and abstention", y=0.99, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return save_figure(fig, outdir, "fig2_trust_builder_exploit_trajectory")


def generate_outcome_comparison(outdir: str, summary_df: pd.DataFrame):
    grouped = (
        summary_df.groupby(["subject", "opponent"], as_index=False)
        .agg(
            mean_score=("subject_score", "mean"),
            sem_score=("subject_score", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0),
        )
    )

    subjects = ["POMDPTrust", "SkepticalTrust", "ProportionalTrust"]
    opponents = [name for name, _policy in OPPONENTS]
    colors = {"POMDPTrust": "#0072B2", "SkepticalTrust": "#009E73", "ProportionalTrust": "#D55E00"}
    x = np.arange(len(opponents))
    width = 0.24

    fig, ax = plt.subplots(figsize=(12.0, 5.5))
    for i, subject in enumerate(subjects):
        data = grouped[grouped["subject"] == subject].set_index("opponent").reindex(opponents)
        xpos = x + (i - 1) * width
        ax.bar(
            xpos,
            data["mean_score"],
            width,
            yerr=data["sem_score"],
            capsize=3,
            label=subject,
            color=colors[subject],
            edgecolor="black",
            linewidth=0.4,
        )
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_ylabel("Mean subject score")
    ax.set_xlabel("Opponent policy")
    ax.set_xticks(x)
    ax.set_xticklabels(opponents, rotation=28, ha="right")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_title("Outcome comparison across trust policies and opponent types")
    style_axes(ax)
    fig.tight_layout()
    return save_figure(fig, outdir, "fig3_policy_outcome_comparison")


def generate_abstention_trust_summary(outdir: str, summary_df: pd.DataFrame):
    data = (
        summary_df[summary_df["subject"] == "POMDPTrust"]
        .groupby("opponent", as_index=False)
        .agg(
            abstention_rate=("abstention_rate", "mean"),
            final_trust=("final_trust", "mean"),
            deception_probability=("final_deception_probability", "mean"),
        )
    )
    opponents = [name for name, _policy in OPPONENTS]
    data = data.set_index("opponent").reindex(opponents).reset_index()
    x = np.arange(len(opponents))

    fig, ax = plt.subplots(figsize=(11.0, 5.3))
    ax.bar(
        x - 0.18,
        data["abstention_rate"],
        width=0.36,
        color="#6A6A6A",
        edgecolor="black",
        linewidth=0.4,
        label="Abstention rate",
    )
    ax.bar(
        x + 0.18,
        data["deception_probability"],
        width=0.36,
        color="#D55E00",
        edgecolor="black",
        linewidth=0.4,
        label="Final P(deceptive)",
    )
    ax.plot(x, data["final_trust"], color="#0072B2", marker="o", linewidth=2.0, label="Final expected fulfillment")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Rate / probability")
    ax.set_xlabel("Opponent policy")
    ax.set_xticks(x)
    ax.set_xticklabels(opponents, rotation=28, ha="right")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.set_title("POMDP trust links deception belief to abstention")
    style_axes(ax)
    fig.tight_layout()
    return save_figure(fig, outdir, "fig4_abstention_and_deception_summary")


def generate_final_posterior_heatmap(outdir: str, trace_df: pd.DataFrame):
    rows = []
    for opponent_name, _policy in OPPONENTS:
        final = trace_df[
            (trace_df["subject"] == "POMDPTrust")
            & (trace_df["opponent"] == opponent_name)
            & (trace_df["phase"] == "posterior")
        ]
        final = final.sort_values(["seed", "round"]).groupby("seed", as_index=False).tail(1)
        rows.append([float(final[f"posterior_{state}"].mean()) for state in STATE_ORDER])
    matrix = np.array(rows, dtype=float)

    fig, ax = plt.subplots(figsize=(8.7, 5.2))
    im = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(STATE_ORDER)))
    ax.set_xticklabels([STATE_LABELS[state] for state in STATE_ORDER], rotation=30, ha="right")
    ax.set_yticks(np.arange(len(OPPONENTS)))
    ax.set_yticklabels([name for name, _policy in OPPONENTS])
    ax.set_title("Mean final posterior over hidden opponent type")
    ax.set_xlabel("Hidden state")
    ax.set_ylabel("Observed opponent policy")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            color = "white" if value > 0.55 else "#222222"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color, fontsize=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("Posterior probability")
    fig.tight_layout()
    return save_figure(fig, outdir, "fig5_final_posterior_heatmap")


def generate_cda_nash_figure(outdir: str):
    analysis = analyze_cda_nash()
    rows = pd.DataFrame(analysis.as_rows())
    csv_path = os.path.join(outdir, "cda_nash_analysis.csv")
    rows.to_csv(csv_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), gridspec_kw={"width_ratios": [1.1, 1.0]})

    im = axes[0].imshow(analysis.payoff_matrix, vmin=0.0, vmax=2.0, cmap="YlGnBu")
    axes[0].set_xticks(np.arange(len(ACTIONS)))
    axes[0].set_xticklabels([action.title() for action in ACTIONS], rotation=25, ha="right")
    axes[0].set_yticks(np.arange(len(ACTIONS)))
    axes[0].set_yticklabels([action.title() for action in ACTIONS])
    axes[0].set_xlabel("Opponent action")
    axes[0].set_ylabel("Agent action")
    axes[0].set_title("C/D/A payoff matrix")
    for i in range(analysis.payoff_matrix.shape[0]):
        for j in range(analysis.payoff_matrix.shape[1]):
            value = analysis.payoff_matrix[i, j]
            color = "white" if value > 1.25 else "#222222"
            axes[0].text(j, i, f"{value:.0f}", ha="center", va="center", color=color, fontsize=11)
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.set_label("Payoff")

    x = np.arange(len(ACTIONS))
    axes[1].bar(
        x,
        analysis.equilibrium,
        color=["#0072B2", "#D55E00", "#6A6A6A"],
        edgecolor="black",
        linewidth=0.5,
        label="Equilibrium probability",
    )
    axes[1].plot(
        x,
        analysis.expected_payoffs / np.max(analysis.expected_payoffs),
        color="#009E73",
        marker="o",
        linewidth=2.0,
        label="Expected payoff, normalized",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([action.title() for action in ACTIONS], rotation=25, ha="right")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Probability / normalized payoff")
    axes[1].set_title("Full-support mixed Nash equilibrium")
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    style_axes(axes[1])

    fig.suptitle("Shared C/D/A Nash baseline used inside the trust models", y=1.02, fontsize=14)
    fig.tight_layout()
    figure_paths = save_figure(fig, outdir, "fig6_cda_nash_equilibrium")
    return (csv_path, *figure_paths)


def write_caption_guide(outdir: str):
    path = os.path.join(outdir, "FIGURE_CAPTIONS.md")
    text = """# Paper Figure Captions

Regenerate these figures with:

```bash
python3 -B trust_rl_system/generate_paper_visualizations.py
```

Use the PDF versions for a paper when possible. Use the PNG versions for quick
insertion into slides, drafts, or documents that do not handle PDF figures well.

## Figure 1. Bayesian belief updates over hidden opponent type

Posterior probabilities from the POMDP trust agent across repeated promissory
exchanges. The hidden state is not directly observed; the agent infers it from
promises, deliveries, and abstentions.

## Figure 2. Trust-building exploitation produces posterior shift and abstention

The actor initially delivers on promises, increasing participation, then
withholds the promised reward. The POMDP trust agent updates toward a deceptive
latent type and shifts from participation to abstention.

## Figure 3. Outcome comparison across trust policies and opponent types

Mean subject payoff over 25 rounds and 50 seeds. Error bars show standard error
across seeds. The POMDP agent is compared against a simple threshold-based
skeptical trust agent and a proportional trust agent.

## Figure 4. POMDP trust links deception belief to abstention

Final posterior deception probability, expected fulfillment, and abstention
rate by opponent policy. Deceptive policies produce high posterior deception and
higher abstention.

## Figure 5. Mean final posterior over hidden opponent type

Heatmap of final posterior probabilities after each opponent policy. Rows are
observed policies and columns are latent POMDP states.

## Figure 6. Shared cooperate, deceive, and abstain Nash baseline

The normal-form stage game uses a cyclic payoff structure: deception exploits
cooperation, abstention protects against deception, and cooperation beats
abstention when interaction would have created surplus. The symmetric mixed
Nash equilibrium assigns probability 1/3 to each action, making all three
actions equally viable. The promissory model records these C/D/A labels and
Nash-stage payoffs per round; the POMDP model uses the equilibrium as an
action prior while updating trust beliefs.
"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def main(outdir: str = DEFAULT_OUTDIR):
    outdir = ensure_outdir(outdir)
    summary_df, trace_df = run_summary_experiment()

    summary_path = os.path.join(outdir, "pomdp_policy_summary.csv")
    trace_path = os.path.join(outdir, "pomdp_round_traces.csv")
    summary_df.to_csv(summary_path, index=False)
    trace_df.to_csv(trace_path, index=False)

    generated = []
    generated.extend(generate_posterior_dynamics(outdir, trace_df))
    generated.extend(generate_exploit_trajectory(outdir, trace_df))
    generated.extend(generate_outcome_comparison(outdir, summary_df))
    generated.extend(generate_abstention_trust_summary(outdir, summary_df))
    generated.extend(generate_final_posterior_heatmap(outdir, trace_df))
    nash_csv, *nash_figures = generate_cda_nash_figure(outdir)
    generated.extend(nash_figures)
    caption_path = write_caption_guide(outdir)

    print(f"Wrote summary CSV: {summary_path}")
    print(f"Wrote round trace CSV: {trace_path}")
    print(f"Wrote Nash CSV: {nash_csv}")
    print(f"Wrote caption guide: {caption_path}")
    for path in generated:
        print(f"Wrote figure: {path}")


if __name__ == "__main__":
    main()
