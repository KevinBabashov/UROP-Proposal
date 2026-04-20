"""
Generate PNG figures for the project architecture diagrams.

These figures mirror the smaller Mermaid diagrams in PROJECT_ARCHITECTURE.md,
but are rendered with Matplotlib so they can be inserted directly into papers,
slides, and documents without requiring Mermaid support.
"""

from __future__ import annotations

import os
import tempfile
import textwrap
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "trust_rl_system_mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(ROOT)
OUTDIR = os.path.join(PROJECT_ROOT, "paper_figures")


BLUE = "#D9EAF7"
GREEN = "#DFF0E8"
ORANGE = "#F9E2C7"
PURPLE = "#E8DDF2"
GRAY = "#ECEFF3"
YELLOW = "#FFF2BF"
RED = "#F7D6D0"
WHITE = "#FFFFFF"
EDGE = "#333333"


@dataclass(frozen=True)
class Node:
    label: str
    x: float
    y: float
    w: float = 2.0
    h: float = 0.68
    color: str = WHITE


def ensure_outdir() -> str:
    os.makedirs(OUTDIR, exist_ok=True)
    return OUTDIR


def wrap_label(text: str, width: int = 24) -> str:
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False))


def draw_box(ax, node: Node):
    x0 = node.x - node.w / 2
    y0 = node.y - node.h / 2
    patch = FancyBboxPatch(
        (x0, y0),
        node.w,
        node.h,
        boxstyle="round,pad=0.035,rounding_size=0.06",
        linewidth=1.2,
        edgecolor=EDGE,
        facecolor=node.color,
    )
    ax.add_patch(patch)
    ax.text(
        node.x,
        node.y,
        wrap_label(node.label),
        ha="center",
        va="center",
        fontsize=10.5,
        color="#111111",
    )


def anchor(src: Node, dst: Node) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    dx = dst.x - src.x
    dy = dst.y - src.y
    if abs(dx) >= abs(dy):
        start = (src.x + (src.w / 2 if dx > 0 else -src.w / 2), src.y)
        end = (dst.x - (dst.w / 2 if dx > 0 else -dst.w / 2), dst.y)
    else:
        start = (src.x, src.y + (src.h / 2 if dy > 0 else -src.h / 2))
        end = (dst.x, dst.y - (dst.h / 2 if dy > 0 else -dst.h / 2))
    return start, end


def draw_arrow(ax, nodes: Dict[str, Node], src: str, dst: str, rad: float = 0.0):
    start, end = anchor(nodes[src], nodes[dst])
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=1.1,
        color=EDGE,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arrow)


def save_graph(
    stem: str,
    title: str,
    nodes: Dict[str, Node],
    edges: Sequence[Tuple[str, str]],
    *,
    figsize: Tuple[float, float] = (14, 8),
    xlim: Tuple[float, float] = (-6, 6),
    ylim: Tuple[float, float] = (-4, 4),
):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_title(title, fontsize=18, pad=18)
    for node in nodes.values():
        draw_box(ax, node)
    for src, dst in edges:
        draw_arrow(ax, nodes, src, dst)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    fig.tight_layout()
    path = os.path.join(OUTDIR, f"{stem}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def save_sequence_diagram():
    participants = ["Subject", "Actor", "Bayesian Trust Belief", "Payoff System"]
    xs = [0, 3.4, 6.8, 10.2]
    messages = [
        ("Subject", "Bayesian Trust Belief", "Current posterior over opponent type"),
        ("Bayesian Trust Belief", "Subject", "Expected delivery and deception risk"),
        ("Subject", "Subject", "Evaluate cooperate / deceive / abstain"),
        ("Actor", "Subject", "Promise amount"),
        ("Actor", "Subject", "Delivery amount"),
        ("Payoff System", "Subject", "Reward based on actual delivery"),
        ("Payoff System", "Actor", "Reward based on subject delivery"),
        ("Subject", "Bayesian Trust Belief", "Update from promise / delivery / abstention"),
        ("Bayesian Trust Belief", "Subject", "New posterior and trust estimate"),
    ]
    xmap = dict(zip(participants, xs))
    fig, ax = plt.subplots(figsize=(15, 8.5))
    ax.set_title("One Round In The Promissory POMDP Model", fontsize=18, pad=18)

    top_y = 9.2
    bottom_y = 0.6
    for participant, x in xmap.items():
        node = Node(participant, x, top_y, w=2.4, h=0.65, color=BLUE if participant != "Actor" else ORANGE)
        draw_box(ax, node)
        ax.plot([x, x], [top_y - 0.42, bottom_y], linestyle="--", color="#8A8A8A", linewidth=1.1)

    y = 8.15
    for src, dst, label in messages:
        x1 = xmap[src]
        x2 = xmap[dst]
        if src == dst:
            loop = FancyArrowPatch(
                (x1 + 0.25, y),
                (x1 + 0.25, y - 0.6),
                connectionstyle="arc3,rad=-1.2",
                arrowstyle="-|>",
                mutation_scale=13,
                linewidth=1.1,
                color=EDGE,
            )
            ax.add_patch(loop)
            ax.text(x1 + 0.85, y - 0.3, wrap_label(label, 28), va="center", fontsize=10)
        else:
            arrow = FancyArrowPatch(
                (x1, y),
                (x2, y),
                arrowstyle="-|>",
                mutation_scale=13,
                linewidth=1.1,
                color=EDGE,
                shrinkA=15,
                shrinkB=15,
            )
            ax.add_patch(arrow)
            ax.text((x1 + x2) / 2, y + 0.15, wrap_label(label, 32), ha="center", va="bottom", fontsize=10)
        y -= 0.82

    ax.set_xlim(-1.2, 11.4)
    ax.set_ylim(0.2, 10.0)
    ax.axis("off")
    fig.tight_layout()
    path = os.path.join(OUTDIR, "architecture_09_promissory_pomdp_round.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def high_level_system():
    nodes = {
        "A": Node("Trust-Aware IPD Project", 0, 3.2, w=3.2, color=YELLOW),
        "B": Node("Base Game", -9.0, 1.6, color=BLUE),
        "C": Node("Planning", -5.0, 1.6, color=GREEN),
        "D": Node("Learning", -1.0, 1.6, color=PURPLE),
        "E": Node("Trust Extensions", 3.4, 1.6, color=ORANGE),
        "F": Node("Paper Outputs", 9.2, 1.6, color=GRAY),
        "B1": Node("Classic IPD agents", -10.2, -0.1, w=2.2, color=BLUE),
        "B2": Node("Tournament runner", -7.7, -0.1, w=2.2, color=BLUE),
        "C1": Node("MCTS", -5.8, -0.1, w=1.6, color=GREEN),
        "C2": Node("UCT", -4.2, -0.1, w=1.6, color=GREEN),
        "D1": Node("GCN / GAT trust models", -2.2, -0.1, w=2.4, color=PURPLE),
        "D2": Node("GNN-assisted rollout values", 0.3, -0.1, w=2.5, color=PURPLE),
        "E1": Node("Promissory trust game", 2.4, -0.1, w=2.3, color=ORANGE),
        "E2": Node("POMDP Bayesian trust agent", 5.0, -0.1, w=2.6, color=ORANGE),
        "E3": Node("C/D/A Nash equilibrium", 3.7, -1.6, w=2.4, color=ORANGE),
        "F1": Node("Figures", 7.4, -0.1, w=1.7, color=GRAY),
        "F2": Node("CSV summaries", 9.2, -0.1, w=1.9, color=GRAY),
        "F3": Node("Captions", 11.0, -0.1, w=1.8, color=GRAY),
    }
    edges = [
        ("A", "B"), ("A", "C"), ("A", "D"), ("A", "E"), ("A", "F"),
        ("B", "B1"), ("B", "B2"), ("C", "C1"), ("C", "C2"),
        ("D", "D1"), ("D", "D2"), ("E", "E1"), ("E", "E2"), ("E", "E3"),
        ("E3", "E1"), ("E3", "E2"),
        ("F", "F1"), ("F", "F2"), ("F", "F3"),
    ]
    return save_graph(
        "architecture_01_high_level_system",
        "High-Level System",
        nodes,
        edges,
        figsize=(22, 7.5),
        xlim=(-11.6, 12.2),
        ylim=(-2.2, 3.8),
    )


def base_game_layer():
    nodes = {
        "A": Node("GameSetup.py", 0, 3.2, color=YELLOW),
        "B": Node("Agent", -4.2, 1.8, color=BLUE),
        "C": Node("Action Symbols", 0, 1.8, color=GREEN),
        "D": Node("Payoff Matrix", 4.2, 1.8, color=ORANGE),
        "B1": Node("history", -5.7, 0.4, color=BLUE),
        "B2": Node("opponent_history", -4.2, 0.4, color=BLUE),
        "B3": Node("wealth", -2.7, 0.4, color=BLUE),
        "B4": Node("trust dictionary", -4.2, -0.8, color=BLUE),
        "E": Node("Trust Update Model", -4.2, -2.0, color=PURPLE),
        "E1": Node("Personal trust", -6.0, -3.3, color=PURPLE),
        "E2": Node("Beta / TRAVOS-like", -4.2, -3.3, color=PURPLE),
        "E3": Node("Bayesian type", -2.4, -3.3, color=PURPLE),
        "E4": Node("Adversarial inversion", -4.2, -4.5, color=PURPLE),
        "C1": Node("C = cooperate", -1.3, 0.4, color=GREEN),
        "C2": Node("D = defect / deceive", 0.6, 0.4, color=GREEN),
        "C3": Node("A = abstain", 2.3, 0.4, color=GREEN),
        "D1": Node("C,C gives mutual reward", 4.2, 0.4, color=ORANGE),
        "D2": Node("D exploits C", 4.2, -0.8, color=ORANGE),
        "D3": Node("D,D gives mutual penalty", 4.2, -2.0, color=ORANGE),
        "D4": Node("A exits round with zero payoff", 4.2, -3.2, color=ORANGE),
    }
    edges = [
        ("A", "B"), ("A", "C"), ("A", "D"),
        ("B", "B1"), ("B", "B2"), ("B", "B3"), ("B", "B4"), ("B", "E"),
        ("E", "E1"), ("E", "E2"), ("E", "E3"), ("E", "E4"),
        ("C", "C1"), ("C", "C2"), ("C", "C3"),
        ("D", "D1"), ("D", "D2"), ("D", "D3"), ("D", "D4"),
    ]
    return save_graph("architecture_02_base_game_layer", "Base Game Layer", nodes, edges, figsize=(14, 10), xlim=(-7.2, 6.4), ylim=(-5.2, 4.0))


def tournament_layer():
    nodes = {
        "A": Node("tournament_runner.py / GamesPlaying.py", 0, 3.2, w=3.8, color=YELLOW),
        "B": Node("Build trust agents", -4, 1.8, color=BLUE),
        "C": Node("Load strategy opponents", 0, 1.8, color=GREEN),
        "D": Node("Run repeated matches", 4, 1.8, color=ORANGE),
        "C1": Node("deterministic", -3, 0.3, color=GREEN),
        "C2": Node("stochastic", -1.8, 0.3, color=GREEN),
        "C3": Node("probing", -0.6, 0.3, color=GREEN),
        "C4": Node("deceptive", 0.6, 0.3, color=GREEN),
        "C5": Node("evolutionary", 1.8, 0.3, color=GREEN),
        "C6": Node("group-aware", 3, 0.3, color=GREEN),
        "D1": Node("Both agents choose action", 4, 0.3, color=ORANGE),
        "D2": Node("Compute payoff", 4, -0.9, color=ORANGE),
        "D3": Node("Append histories", 4, -2.1, color=ORANGE),
        "D4": Node("Update trust", 4, -3.3, color=ORANGE),
        "E": Node("Outputs", -1.2, -2.1, color=GRAY),
        "E1": Node("metrics_summary.csv", -3.7, -3.6, color=GRAY),
        "E2": Node("welch_tests.csv", -1.5, -3.6, color=GRAY),
        "E3": Node("heatmaps", 0.5, -3.6, color=GRAY),
        "E4": Node("score summaries", 2.4, -3.6, color=GRAY),
    }
    edges = [
        ("A", "B"), ("A", "C"), ("A", "D"),
        ("C", "C1"), ("C", "C2"), ("C", "C3"), ("C", "C4"), ("C", "C5"), ("C", "C6"),
        ("D", "D1"), ("D1", "D2"), ("D2", "D3"), ("D3", "D4"),
        ("D", "E"), ("E", "E1"), ("E", "E2"), ("E", "E3"), ("E", "E4"),
    ]
    return save_graph("architecture_03_tournament_strategy_layer", "Tournament And Strategy Layer", nodes, edges, figsize=(15, 9), xlim=(-5.2, 5.6), ylim=(-4.4, 4.0))


def planning_layer():
    nodes = {
        "A": Node("Monte_Carlo.py", -3.8, 3.2, color=YELLOW),
        "B": Node("MCTS", -3.8, 2.0, color=GREEN),
        "C": Node("Root state", -6.0, 0.8, color=GREEN),
        "D": Node("Selection", -4.8, 0.8, color=GREEN),
        "E": Node("Expansion", -3.6, 0.8, color=GREEN),
        "F": Node("Rollout", -2.4, 0.8, color=GREEN),
        "G": Node("Backpropagation", -1.2, 0.8, color=GREEN),
        "H": Node("Choose most visited child", 0.4, 0.8, color=GREEN),
        "D1": Node("UCT score", -4.8, -0.6, color=ORANGE),
        "D2": Node("Average reward", -5.8, -1.8, color=ORANGE),
        "D3": Node("Exploration bonus", -3.8, -1.8, color=ORANGE),
        "I": Node("Upper_Confidence_Tree.py", 3.0, 3.2, w=3.0, color=YELLOW),
        "I1": Node("Standalone UCTNode", 3.0, 2.0, color=BLUE),
        "I2": Node("visits", 1.6, 0.8, color=BLUE),
        "I3": Node("total_reward", 3.0, 0.8, color=BLUE),
        "I4": Node("best_child", 4.4, 0.8, color=BLUE),
        "J": Node("MCTSWithLearningModel", 0.6, -1.2, w=2.7, color=PURPLE),
        "K": Node("Uses GNN prediction during rollout", 2.8, -2.4, w=3.3, color=PURPLE),
    }
    edges = [
        ("A", "B"), ("B", "C"), ("C", "D"), ("D", "E"), ("E", "F"), ("F", "G"), ("G", "H"),
        ("D", "D1"), ("D1", "D2"), ("D1", "D3"),
        ("I", "I1"), ("I1", "I2"), ("I1", "I3"), ("I1", "I4"),
        ("B", "J"), ("J", "K"),
    ]
    return save_graph("architecture_04_mcts_uct_planning", "Planning Layer: MCTS And UCT", nodes, edges, figsize=(16, 9), xlim=(-7.0, 5.8), ylim=(-3.2, 4.0))


def gnn_layer():
    nodes = {
        "A": Node("Graph Learning Layer", 0, 3.2, color=YELLOW),
        "B": Node("Graph_Neural_Network.py", -4, 1.9, w=3.0, color=BLUE),
        "C": Node("GAT.py", 0, 1.9, color=PURPLE),
        "D": Node("train_rl_gnn.py", 4, 1.9, color=GREEN),
        "B1": Node("GCNConv", -4, 0.7, color=BLUE),
        "B2": Node("Node features", -5.2, -0.5, color=BLUE),
        "B3": Node("Edges between agents", -4, -1.7, color=BLUE),
        "B4": Node("Trust/value prediction", -2.7, -0.5, color=BLUE),
        "C1": Node("GATConv", 0, 0.7, color=PURPLE),
        "C2": Node("Attention over neighbors", 0, -0.5, color=PURPLE),
        "C3": Node("Trust/value prediction", 0, -1.7, color=PURPLE),
        "D1": Node("Training scaffold", 4, 0.7, color=GREEN),
        "D2": Node("Currently uses dummy graph data", 4, -0.5, w=3.0, color=GREEN),
        "D3": Node("Saves trust_gnn.pth", 4, -1.7, color=GREEN),
        "E": Node("MCTSWithLearningModel", -0.8, -3.1, w=2.8, color=ORANGE),
        "E1": Node("GNN prediction used as rollout value", 1.8, -3.1, w=3.5, color=ORANGE),
    }
    edges = [
        ("A", "B"), ("A", "C"), ("A", "D"),
        ("B", "B1"), ("B1", "B2"), ("B2", "B3"), ("B3", "B4"),
        ("C", "C1"), ("C1", "C2"), ("C2", "C3"),
        ("D", "D1"), ("D1", "D2"), ("D2", "D3"),
        ("B4", "E"), ("C3", "E"), ("E", "E1"),
    ]
    return save_graph("architecture_05_graph_neural_network_layer", "Graph Neural Network Layer", nodes, edges, figsize=(15, 9), xlim=(-6.4, 5.8), ylim=(-4.0, 4.0))


def promissory_layer():
    nodes = {
        "A": Node("promissory_trust_game.py", 0, 3.2, w=3.0, color=YELLOW),
        "B": Node("PromiseMove", -4.2, 1.8, color=BLUE),
        "B1": Node("promise", -5.6, 0.5, color=BLUE),
        "B2": Node("delivery", -4.2, 0.5, color=BLUE),
        "B3": Node("participates", -2.8, 0.5, color=BLUE),
        "B4": Node("C/D/A action label", -3.6, -0.9, color=BLUE),
        "C": Node("Deception gap", -5.7, -0.9, color=RED),
        "C1": Node("promise - delivery", -5.7, -2.1, color=RED),
        "D": Node("PromissoryAgent", 0, 1.8, color=GREEN),
        "D1": Node("own move history", -0.8, 0.5, color=GREEN),
        "D2": Node("opponent move history", 0.9, 0.5, color=GREEN),
        "D3": Node("trust per opponent", 0, -0.9, color=GREEN),
        "E": Node("PromissoryDilemma", 4.2, 1.8, color=ORANGE),
        "E1": Node("Payoff uses actual delivery", 4.2, 0.5, color=ORANGE),
        "E2": Node("Trust update uses fulfillment", 4.2, -0.9, color=ORANGE),
        "E3": Node("Abstention gives zero payoff", 4.2, -2.3, color=ORANGE),
        "E4": Node("RoundRecord stores C/D/A Nash payoff", 4.2, -3.7, w=3.4, color=ORANGE),
        "N": Node("cda_nash_equilibrium.py", -1.0, -1.5, w=3.0, color=GRAY),
        "N1": Node("Classify moves", -2.1, -2.8, color=GRAY),
        "N2": Node("Cyclic Nash payoff matrix", 0.2, -2.8, w=2.5, color=GRAY),
        "F": Node("Example actions", 0, -4.2, color=PURPLE),
        "F1": Node("Honest: promise 1, deliver 1", -3.0, -5.6, w=3.0, color=PURPLE),
        "F2": Node("Partial deception: promise 1, deliver 0.35", -0.9, -6.8, w=3.5, color=PURPLE),
        "F3": Node("Full deception: promise 1, deliver 0", 1.6, -5.6, w=3.4, color=PURPLE),
        "F4": Node("Abstain: participates = false", 3.2, -6.8, w=3.0, color=PURPLE),
    }
    edges = [
        ("A", "B"), ("B", "B1"), ("B", "B2"), ("B", "B3"), ("B", "B4"),
        ("B1", "C"), ("B2", "C"), ("C", "C1"),
        ("A", "D"), ("D", "D1"), ("D", "D2"), ("D", "D3"),
        ("A", "E"), ("E", "E1"), ("E", "E2"), ("E", "E3"), ("E", "E4"),
        ("A", "N"), ("N", "N1"), ("N", "N2"), ("N1", "B4"), ("N2", "E4"),
        ("A", "F"), ("F", "F1"), ("F", "F2"), ("F", "F3"), ("F", "F4"),
    ]
    return save_graph("architecture_06_promissory_trust_game", "Promissory Trust Game", nodes, edges, figsize=(15, 13), xlim=(-6.8, 5.8), ylim=(-7.6, 4.0))


def pomdp_layer():
    nodes = {
        "A": Node("pomdp_trust_model.py", 0, 3.2, color=YELLOW),
        "B": Node("Hidden Trust State", -4.3, 1.9, color=BLUE),
        "B1": Node("honest", -5.8, 0.6, color=BLUE),
        "B2": Node("partial", -4.6, 0.6, color=BLUE),
        "B3": Node("deceptive", -3.4, 0.6, color=BLUE),
        "B4": Node("cautious_honest", -5.1, -0.6, color=BLUE),
        "B5": Node("nonparticipant", -3.6, -0.6, color=BLUE),
        "C": Node("Observation", 0, 1.9, color=GREEN),
        "C1": Node("promise", -1.2, 0.6, color=GREEN),
        "C2": Node("delivery", 0, 0.6, color=GREEN),
        "C3": Node("abstention", 1.2, 0.6, color=GREEN),
        "D": Node("BayesianTrustBelief", 4.2, 1.9, color=ORANGE),
        "D1": Node("Prior", 3.0, 0.6, color=ORANGE),
        "D2": Node("Prediction step", 4.2, -0.6, color=ORANGE),
        "D3": Node("Likelihood of observation", 5.4, 0.6, w=2.6, color=ORANGE),
        "D4": Node("Posterior", 4.2, -1.8, color=ORANGE),
        "E": Node("POMDPTrustAgent", 0, -2.1, color=PURPLE),
        "E1": Node("Estimate expected delivery", -2.8, -3.4, color=PURPLE),
        "E2": Node("Estimate deception risk", -0.8, -4.6, color=PURPLE),
        "E3": Node("Evaluate cooperate / deceive / abstain", 1.5, -3.4, w=3.5, color=PURPLE),
        "E4": Node("Decision boundary", 3.6, -4.6, color=PURPLE),
        "F": Node("C/D/A Nash equilibrium", -4.3, -2.1, w=3.0, color=GRAY),
        "F1": Node("Action prior: 1/3 each", -5.3, -3.4, w=2.4, color=GRAY),
        "F2": Node("No dominated pure action", -3.2, -4.6, w=2.8, color=GRAY),
    }
    edges = [
        ("A", "B"), ("B", "B1"), ("B", "B2"), ("B", "B3"), ("B", "B4"), ("B", "B5"),
        ("A", "C"), ("C", "C1"), ("C", "C2"), ("C", "C3"),
        ("A", "D"), ("D", "D1"), ("D1", "D2"), ("D2", "D3"), ("D3", "D4"),
        ("A", "E"), ("E", "E1"), ("E1", "E2"), ("E2", "E3"), ("E3", "E4"),
        ("A", "F"), ("F", "F1"), ("F", "F2"), ("F1", "E3"), ("F2", "E3"),
    ]
    return save_graph("architecture_07_pomdp_bayesian_trust_model", "POMDP Bayesian Trust Model", nodes, edges, figsize=(15, 10), xlim=(-6.7, 6.8), ylim=(-5.3, 4.0))


def nash_layer():
    nodes = {
        "A": Node("cda_nash_equilibrium.py", 0, 3.2, w=3.0, color=YELLOW),
        "B": Node("Normal-form stage game", 0, 2.0, w=2.8, color=BLUE),
        "C": Node("Actions", -4, 0.8, color=GREEN),
        "C1": Node("cooperate", -5.3, -0.4, color=GREEN),
        "C2": Node("deceive", -4, -0.4, color=GREEN),
        "C3": Node("abstain", -2.7, -0.4, color=GREEN),
        "D": Node("Cyclic payoffs", 0, 0.8, color=ORANGE),
        "D1": Node("Deceive beats cooperate", -1.4, -0.4, color=ORANGE),
        "D2": Node("Abstain beats deceive", 0, -1.6, color=ORANGE),
        "D3": Node("Cooperate beats abstain", 1.4, -0.4, color=ORANGE),
        "E": Node("Symmetric mixed Nash equilibrium", 4.2, 0.8, w=3.4, color=PURPLE),
        "E1": Node("P(cooperate) = 1/3", 3.0, -0.4, color=PURPLE),
        "E2": Node("P(deceive) = 1/3", 4.2, -1.6, color=PURPLE),
        "E3": Node("P(abstain) = 1/3", 5.4, -0.4, color=PURPLE),
        "F": Node("No dominated pure action", 0, -3.1, w=3.0, color=GRAY),
        "F1": Node("Each action is best response to something", 0, -4.3, w=4.0, color=GRAY),
        "G": Node("Used by promissory_trust_game.py", -4.3, -3.1, w=3.4, color=YELLOW),
        "G1": Node("Round C/D/A labels and Nash-stage payoffs", -4.3, -4.3, w=4.0, color=YELLOW),
        "H": Node("Used by pomdp_trust_model.py", 4.3, -3.1, w=3.2, color=YELLOW),
        "H1": Node("POMDP action priors and baseline values", 4.3, -4.3, w=3.8, color=YELLOW),
    }
    edges = [
        ("A", "B"), ("B", "C"), ("C", "C1"), ("C", "C2"), ("C", "C3"),
        ("B", "D"), ("D", "D1"), ("D", "D2"), ("D", "D3"),
        ("B", "E"), ("E", "E1"), ("E", "E2"), ("E", "E3"),
        ("B", "F"), ("F", "F1"),
        ("A", "G"), ("G", "G1"), ("A", "H"), ("H", "H1"),
    ]
    return save_graph("architecture_08_cda_nash_model", "Shared Cooperate / Deceive / Abstain Nash Model", nodes, edges, figsize=(16, 10), xlim=(-6.6, 6.9), ylim=(-5.0, 4.0))


def main():
    ensure_outdir()
    paths = [
        high_level_system(),
        base_game_layer(),
        tournament_layer(),
        planning_layer(),
        gnn_layer(),
        promissory_layer(),
        pomdp_layer(),
        nash_layer(),
        save_sequence_diagram(),
    ]
    print("Generated architecture PNGs:")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
