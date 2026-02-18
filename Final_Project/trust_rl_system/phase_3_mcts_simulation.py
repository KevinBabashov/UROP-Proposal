import numpy as np
from typing import Tuple, Dict, List

from GameSetup import COOPERATE, DEFECT, ABSTAIN


def get_payoff(action_a: str, action_b: str) -> Tuple[int, int]:
    """Standard IPD payoff matrix: (R,T,S,P)=(3,5,0,-1)."""
    if action_a == ABSTAIN or action_b == ABSTAIN:
        return 0, 0

    if action_a == COOPERATE and action_b == COOPERATE:
        return 3, 3
    if action_a == DEFECT and action_b == DEFECT:
        return -1, -1
    if action_a == COOPERATE and action_b == DEFECT:
        return 0, 5
    if action_a == DEFECT and action_b == COOPERATE:
        return 5, 0
    return 0, 0


class StrategyOpponent:
    """Wraps a pure function strategy(history, opponent_history) -> action."""
    def __init__(self, name: str, func):
        self.name = name
        self.func = func

    def decide_action(self, opponent, shared_trust=None):
        # opponent is expected to be an Agent-like object with per-opponent histories.
        # We expose the same signature as Agent.decide_action to simplify pairing code.
        if shared_trust is None:
            shared_trust = {}

        my_hist = getattr(self, "history", {}).get(opponent.name, [])
        opp_hist = getattr(self, "opponent_history", {}).get(opponent.name, [])
        return self.func(my_hist, opp_hist)

    def ensure_history_keys(self, opponent_name: str):
        if not hasattr(self, "history"):
            self.history = {}
        if not hasattr(self, "opponent_history"):
            self.opponent_history = {}
        self.history.setdefault(opponent_name, [])
        self.opponent_history.setdefault(opponent_name, [])


class Phase3Simulator:
    def __init__(self, max_rounds: int = 25, seed: int = 0):
        self.max_rounds = max_rounds
        self.rng = np.random.RandomState(seed)

    def run_match(self, agent1, agent2, eps_explore: float = 0.0) -> Tuple[int, int]:
        """Run a single pairwise match for max_rounds rounds."""
        s1, s2 = 0, 0

        # Ensure per-opponent history dicts exist
        agent1.history.setdefault(agent2.name, [])
        agent1.opponent_history.setdefault(agent2.name, [])
        agent2.history.setdefault(agent1.name, [])
        agent2.opponent_history.setdefault(agent1.name, [])

        # Some opponents may be StrategyOpponent wrappers
        if hasattr(agent1, "ensure_history_keys"):
            agent1.ensure_history_keys(agent2.name)
        if hasattr(agent2, "ensure_history_keys"):
            agent2.ensure_history_keys(agent1.name)

        for _ in range(self.max_rounds):
            # Optional epsilon exploration for learned agents
            if eps_explore > 0.0 and self.rng.rand() < eps_explore and hasattr(agent1, "decide_action"):
                a1 = COOPERATE if self.rng.rand() < 0.5 else DEFECT
            else:
                a1 = agent1.decide_action(agent2, shared_trust={})

            if eps_explore > 0.0 and self.rng.rand() < eps_explore and hasattr(agent2, "decide_action"):
                a2 = COOPERATE if self.rng.rand() < 0.5 else DEFECT
            else:
                a2 = agent2.decide_action(agent1, shared_trust={}) if hasattr(agent2, "decide_action") else agent2.play()

            p1, p2 = get_payoff(a1, a2)
            s1 += p1
            s2 += p2

            # Update histories for both
            agent1.history[agent2.name].append(a1)
            agent1.opponent_history[agent2.name].append(a2)
            agent2.history[agent1.name].append(a2)
            agent2.opponent_history[agent1.name].append(a1)

            # Update trust states if supported
            if hasattr(agent1, "update_trust"):
                agent1.update_trust(agent2.name, a2, my_action=a1)
            if hasattr(agent2, "update_trust"):
                agent2.update_trust(agent1.name, a1, my_action=a2)

        return s1, s2
