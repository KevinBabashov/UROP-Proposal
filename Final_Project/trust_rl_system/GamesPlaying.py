import os
import sys
import random
import inspect
import importlib
from typing import Callable, Dict, List, Tuple

import numpy as np

# -----------------------------
# Path setup so local imports work
# -----------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))              # .../trust_rl_system
PARENT = os.path.dirname(ROOT)                                 # .../Final_Project (parent)

for p in (ROOT, PARENT):
    if p not in sys.path:
        sys.path.insert(0, p)

from GameSetup import Agent, COOPERATE, DEFECT, ABSTAIN


# -----------------------------
# Strategy module importing
# -----------------------------
def _import_first(*candidates: str):
    last_err = None
    for name in candidates:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as e:
            last_err = e
    raise last_err


def import_strategy_module(basename: str):
    """
    Try multiple layouts:
      - deterministic_strategies
      - strategies.deterministic_strategies
      - trust_rl_system.deterministic_strategies
      - trust_rl_system.strategies.deterministic_strategies
    """
    return _import_first(
        basename,
        f"strategies.{basename}",
        f"trust_rl_system.{basename}",
        f"trust_rl_system.strategies.{basename}",
    )


# -----------------------------
# Strategy discovery utilities
# -----------------------------
def _extract_strategy_list(mod) -> List[Tuple[str, Callable]]:
    """
    Returns list[(name, fn)] from a module.

    Supports:
      - strategies / STRATEGIES / all_strategies / ALL_STRATEGIES
      - fallback: all top-level callables with signature (my_hist, opp_hist)
    """
    for attr in ("strategies", "STRATEGIES", "all_strategies", "ALL_STRATEGIES"):
        if hasattr(mod, attr):
            lst = getattr(mod, attr)
            out = []
            for item in lst:
                if isinstance(item, tuple) and len(item) == 2:
                    name, fn = item
                    out.append((str(name), fn))
                elif isinstance(item, dict) and "name" in item and ("fn" in item or "func" in item):
                    fn = item.get("fn", item.get("func"))
                    out.append((str(item["name"]), fn))
            return out

    # Fallback: scan for functions defined in the module with 2 positional params.
    out = []
    for name in dir(mod):
        if name.startswith("_"):
            continue
        fn = getattr(mod, name)
        if not callable(fn):
            continue
        if getattr(fn, "__module__", None) != getattr(mod, "__name__", None):
            continue
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            continue
        params = list(sig.parameters.values())
        if len(params) >= 2 and all(
            p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params[:2]
        ):
            out.append((name, fn))

    out.sort(key=lambda x: x[0].lower())
    return out


def load_opponent_strategies() -> List[Tuple[str, Callable, str]]:
    """
    Returns list[(name, fn, group_label)] across the *_strategies.py modules.
    """
    deterministic_strategies = import_strategy_module("deterministic_strategies")
    stochastic_strategies = import_strategy_module("stochastic_strategies")
    probing_strategies = import_strategy_module("probing_strategies")
    deceptive_strategies = import_strategy_module("deceptive_strategies")
    evolutionary_strategies = import_strategy_module("evolutionary_strategies")
    group_aware_strategies = import_strategy_module("group_aware_strategies")

    modules = [
        (deterministic_strategies, "Deterministic"),
        (stochastic_strategies, "Stochastic"),
        (probing_strategies, "Probing"),
        (deceptive_strategies, "Deceptive"),
        (evolutionary_strategies, "Evolutionary/group"),
        (group_aware_strategies, "Evolutionary/group"),
    ]

    seen = set()
    out: List[Tuple[str, Callable, str]] = []
    for mod, group in modules:
        for name, fn in _extract_strategy_list(mod):
            key = (name, group)
            if key in seen:
                continue
            seen.add(key)
            out.append((name, fn, group))

    return out


# -----------------------------
# Simple IPD match runner
# -----------------------------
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


def _ensure_agent_fields(agent: Agent):
    """
    Make Agents compatible across your different code versions.
    - GameSetup may use strategy_fn instead of strategy
    - trust dict may not exist until initialized
    - history may be list in your code; keep that assumption here
    """
    if not hasattr(agent, "strategy") and hasattr(agent, "strategy_fn"):
        agent.strategy = agent.strategy_fn

    if not hasattr(agent, "trust") or agent.trust is None:
        agent.trust = {}

    if not hasattr(agent, "history") or agent.history is None:
        agent.history = []
    if not hasattr(agent, "opponent_history") or agent.opponent_history is None:
        agent.opponent_history = []


def run_match(a: Agent, b: Agent, rounds: int = 25, seed: int = 0) -> Tuple[int, int]:
    """
    Plays a single IPD match of length `rounds` between Agents a and b.
    Returns (score_a, score_b) for this match only.
    """
    random.seed(seed)
    np.random.seed(seed)

    _ensure_agent_fields(a)
    _ensure_agent_fields(b)

    a.reset()
    b.reset()

    _ensure_agent_fields(a)
    _ensure_agent_fields(b)

    score_a = 0
    score_b = 0

    shared_trust: Dict[str, Dict[str, float]] = {}

    for _ in range(rounds):
        act_a = a.decide_action(b, shared_trust)
        act_b = b.decide_action(a, shared_trust)

        pa, pb = payoff(act_a, act_b)
        score_a += pa
        score_b += pb

        a.history.append(act_a)
        a.opponent_history.append(act_b)
        b.history.append(act_b)
        b.opponent_history.append(act_a)

        if getattr(a, "trust_model", None) is not None:
            a.update_trust(b.name, act_b, my_action=act_a)
        if getattr(b, "trust_model", None) is not None:
            b.update_trust(a.name, act_a, my_action=act_b)

    return score_a, score_b


# -----------------------------
# Convenience constructors
# -----------------------------
def build_trust_agents() -> List[Agent]:
    return [
        Agent(name="PersonalTrust", trust_model=1),
        Agent(name="TRAVOSLike", trust_model=2),
        Agent(name="Hearsay", trust_model=3),
        Agent(name="BayesianType", trust_model=4),
        Agent(name="Adversarial", trust_model=5),
    ]


def build_strategy_agents() -> List[Agent]:
    agents: List[Agent] = []
    for name, fn, _group in load_opponent_strategies():
        opp = Agent(name=name, trust_model=0)  # must be int; 0 = "no trust model"
        # Attach strategy function in the way your GameSetup.Agent expects
        opp.strategy_fn = fn
        if not hasattr(opp, "strategy"):
            opp.strategy = fn  # some code paths use .strategy
        # Mark as non-trust / fixed strategy opponent (optional but helps clarity)
        opp.is_opponent = True
        agents.append(opp)
    return agents



# -----------------------------
# Main: quick benchmark
# -----------------------------
def main():
    rounds = 25
    seeds = 5

    trust_agents = build_trust_agents()
    opponents = build_strategy_agents()

    if len(opponents) == 0:
        raise RuntimeError(
            "Loaded 0 opponents. Fix: ensure your *_strategies.py modules exist and contain "
            "either a list named 'strategies' (or STRATEGIES/all_strategies) or top-level "
            "functions with signature (my_hist, opp_hist)."
        )

    scores: Dict[str, Dict[str, List[int]]] = {a.name: {} for a in trust_agents}
    for a in trust_agents:
        for opp in opponents:
            scores[a.name][opp.name] = []
            for s in range(seeds):
                sa, _ = run_match(a, opp, rounds=rounds, seed=1000 * s + 17)
                scores[a.name][opp.name].append(sa)

    print("\n=== Quick benchmark summary (trust agents vs strategy opponents) ===")
    for a in trust_agents:
        per_opp_means = [float(np.mean(scores[a.name][opp.name])) for opp in opponents]
        print(
            f"{a.name:>12s}  mean={np.mean(per_opp_means):8.3f}  "
            f"var={np.var(per_opp_means):8.3f}  n={len(opponents)}"
        )


if __name__ == "__main__":
    main()



