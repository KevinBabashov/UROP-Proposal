"""
Nash-equilibrium stage game for cooperate/deceive/abstain.

This module defines the shared normal-form game used by the promissory and
POMDP extensions. The promissory model maps each promise-delivery move into
this action space, and the POMDP model uses the mixed equilibrium as a
strategic prior/baseline while evaluating uncertain actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np


COOPERATE = "cooperate"
DECEIVE = "deceive"
ABSTAIN = "abstain"

ACTIONS: Tuple[str, str, str] = (COOPERATE, DECEIVE, ABSTAIN)


@dataclass(frozen=True)
class NashAnalysis:
    actions: Tuple[str, ...]
    payoff_matrix: np.ndarray
    equilibrium: np.ndarray
    expected_payoffs: np.ndarray
    pure_dominated_actions: Tuple[str, ...]
    best_response_witnesses: Mapping[str, str]

    def as_rows(self) -> List[Dict[str, float]]:
        rows: List[Dict[str, float]] = []
        for i, action in enumerate(self.actions):
            row = {
                "action": action,
                "equilibrium_probability": float(self.equilibrium[i]),
                "equilibrium_expected_payoff": float(self.expected_payoffs[i]),
                "best_response_to": self.best_response_witnesses.get(action, ""),
            }
            for j, opponent_action in enumerate(self.actions):
                row[f"payoff_vs_{opponent_action}"] = float(self.payoff_matrix[i, j])
            rows.append(row)
        return rows


def cyclic_cda_payoff_matrix(
    *,
    win: float = 2.0,
    tie: float = 1.0,
    loss: float = 0.0,
) -> np.ndarray:
    """
    Return a cooperate/deceive/abstain payoff matrix.

    Rows are the focal agent's action and columns are the opponent's action.
    The column player's payoff is the transpose of this matrix.

    Cyclic interpretation:
      - deceive beats cooperate
      - abstain beats deceive
      - cooperate beats abstain

    With the default values, the unique symmetric mixed Nash equilibrium is
    (1/3, 1/3, 1/3), and each pure action has expected payoff 1 at equilibrium.
    """

    if not (win > tie > loss):
        raise ValueError("expected win > tie > loss")

    return np.array(
        [
            [tie, loss, win],
            [win, tie, loss],
            [loss, win, tie],
        ],
        dtype=float,
    )


def normalize_strategy(strategy: Sequence[float]) -> np.ndarray:
    strategy_array = np.asarray(strategy, dtype=float)
    if strategy_array.ndim != 1 or strategy_array.shape[0] != len(ACTIONS):
        raise ValueError(f"strategy must have {len(ACTIONS)} probabilities")
    if np.any(strategy_array < 0.0):
        raise ValueError("strategy cannot contain negative probabilities")
    total = float(np.sum(strategy_array))
    if total <= 0.0:
        raise ValueError("strategy probabilities must sum to a positive value")
    return strategy_array / total


def expected_payoffs_against(
    opponent_strategy: Sequence[float],
    payoff_matrix: np.ndarray,
) -> np.ndarray:
    strategy = normalize_strategy(opponent_strategy)
    return np.asarray(payoff_matrix, dtype=float) @ strategy


def find_full_support_symmetric_equilibrium(payoff_matrix: np.ndarray) -> np.ndarray:
    """
    Solve for a full-support symmetric mixed equilibrium.

    For a full-support equilibrium, every pure action must have the same
    expected payoff against the equilibrium mixture:

        A[0]x = A[1]x = A[2]x
        sum(x) = 1
    """

    matrix = np.asarray(payoff_matrix, dtype=float)
    if matrix.shape != (len(ACTIONS), len(ACTIONS)):
        raise ValueError(f"payoff_matrix must be {len(ACTIONS)}x{len(ACTIONS)}")

    equations = np.vstack(
        [
            matrix[0] - matrix[1],
            matrix[0] - matrix[2],
            np.ones(len(ACTIONS)),
        ]
    )
    targets = np.array([0.0, 0.0, 1.0], dtype=float)
    solution = np.linalg.solve(equations, targets)

    if np.any(solution < -1e-9):
        raise ValueError(f"full-support equilibrium has negative probabilities: {solution}")
    return normalize_strategy(np.maximum(solution, 0.0))


def is_symmetric_nash_equilibrium(
    strategy: Sequence[float],
    payoff_matrix: np.ndarray,
    *,
    atol: float = 1e-9,
) -> bool:
    """
    Check the one-population symmetric Nash condition.

    Every action used with positive probability must be a best response, and no
    unused action can do better than the support payoff.
    """

    strategy_array = normalize_strategy(strategy)
    payoffs = expected_payoffs_against(strategy_array, payoff_matrix)
    best_payoff = float(np.max(payoffs))
    for probability, payoff in zip(strategy_array, payoffs):
        if probability > atol and not np.isclose(payoff, best_payoff, atol=atol):
            return False
        if probability <= atol and payoff > best_payoff + atol:
            return False
    return True


def pure_dominated_actions(
    payoff_matrix: np.ndarray,
    actions: Sequence[str] = ACTIONS,
) -> Tuple[str, ...]:
    """
    Return actions strictly dominated by another pure action.

    In the default CDA game this returns an empty tuple.
    """

    matrix = np.asarray(payoff_matrix, dtype=float)
    dominated = []
    for i, action in enumerate(actions):
        for j, _other in enumerate(actions):
            if i == j:
                continue
            weakly_better_everywhere = np.all(matrix[j] >= matrix[i])
            strictly_better_somewhere = np.any(matrix[j] > matrix[i])
            if weakly_better_everywhere and strictly_better_somewhere:
                dominated.append(action)
                break
    return tuple(dominated)


def best_response_witnesses(
    payoff_matrix: np.ndarray,
    actions: Sequence[str] = ACTIONS,
) -> Dict[str, str]:
    """
    Return an opponent action for which each action is a strict best response.

    If every action is a strict best response to at least one possible opponent
    action, then no action is dominated by any mixed strategy.
    """

    matrix = np.asarray(payoff_matrix, dtype=float)
    witnesses: Dict[str, str] = {}
    for action_index, action in enumerate(actions):
        for opponent_index, opponent_action in enumerate(actions):
            column = matrix[:, opponent_index]
            if np.argmax(column) == action_index and np.sum(np.isclose(column, column[action_index])) == 1:
                witnesses[action] = opponent_action
                break
    return witnesses


def analyze_cda_nash(
    *,
    win: float = 2.0,
    tie: float = 1.0,
    loss: float = 0.0,
) -> NashAnalysis:
    matrix = cyclic_cda_payoff_matrix(win=win, tie=tie, loss=loss)
    equilibrium = find_full_support_symmetric_equilibrium(matrix)
    expected_payoffs = expected_payoffs_against(equilibrium, matrix)
    dominated = pure_dominated_actions(matrix)
    witnesses = best_response_witnesses(matrix)
    return NashAnalysis(
        actions=ACTIONS,
        payoff_matrix=matrix,
        equilibrium=equilibrium,
        expected_payoffs=expected_payoffs,
        pure_dominated_actions=dominated,
        best_response_witnesses=witnesses,
    )


def format_analysis(analysis: NashAnalysis) -> str:
    lines = ["=== Cooperate / Deceive / Abstain Nash analysis ==="]
    lines.append("Payoff matrix rows = focal action, columns = opponent action")
    header = " " * 12 + " ".join(f"{action:>10s}" for action in analysis.actions)
    lines.append(header)
    for action, row in zip(analysis.actions, analysis.payoff_matrix):
        lines.append(f"{action:>12s} " + " ".join(f"{value:10.3f}" for value in row))

    lines.append("\nSymmetric mixed equilibrium:")
    for action, probability, payoff in zip(
        analysis.actions,
        analysis.equilibrium,
        analysis.expected_payoffs,
    ):
        lines.append(f"  {action:>10s}: p={probability:.3f}, expected payoff={payoff:.3f}")

    dominated = ", ".join(analysis.pure_dominated_actions) if analysis.pure_dominated_actions else "none"
    lines.append(f"\nPure dominated actions: {dominated}")
    lines.append("Strict best-response witnesses:")
    for action in analysis.actions:
        witness = analysis.best_response_witnesses.get(action, "none")
        lines.append(f"  {action:>10s} is best response to {witness}")
    return "\n".join(lines)


def main():
    analysis = analyze_cda_nash()
    print(format_analysis(analysis))


if __name__ == "__main__":
    main()
