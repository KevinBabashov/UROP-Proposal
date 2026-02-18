# GameSetup.py (REPLACE ENTIRE FILE)
import random
from typing import Callable, Dict, List, Optional

# Action symbols
COOPERATE = "C"
DEFECT = "D"
ABSTAIN = "A"

# Standard IPD payoffs used in the paper:
# R=3, T=5, S=0, P=-1
PAYOFFS = {
    (COOPERATE, COOPERATE): (3, 3),
    (DEFECT, DEFECT): (-1, -1),
    (DEFECT, COOPERATE): (5, 0),
    (COOPERATE, DEFECT): (0, 5),
    (ABSTAIN, COOPERATE): (0, 0),
    (COOPERATE, ABSTAIN): (0, 0),
    (ABSTAIN, DEFECT): (0, 0),
    (DEFECT, ABSTAIN): (0, 0),
    (ABSTAIN, ABSTAIN): (0, 0),
}


class Agent:
    """
    Trust-aware agent used by tournament_runner.py.

    Compatibility:
      - Exposes both .strategy and .strategy_fn (aliases).
      - Exposes .history and .opponent_history as lists for the current match (reset per pairing).
      - Exposes .trust as dict[str,float] mapping opponent_name -> trust in [0,1].
      - Exposes update_trust(opponent_name, opponent_action, my_action=...) used by the runner.
    """

    def __init__(
        self,
        name: str,
        strategy_fn: Optional[Callable] = None,
        trust_model: int = 1,
        trust_threshold: float = 0.5,
        alpha: float = 0.25,
        beta: float = 0.5,
        max_rounds: int = 25,
        debug: bool = False,
    ):
        self.name = name

        # Strategy function signature: (history:list[str], opponent_history:list[str]) -> action
        self.strategy_fn = strategy_fn
        self.strategy = strategy_fn  # alias for older code

        self.trust_model = int(trust_model)
        self.trust_threshold = float(trust_threshold)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.max_rounds = int(max_rounds)
        self.debug = bool(debug)

        self.reset()

    def reset(self):
        # Per-match state (tournament_runner resets before every pairing)
        self.wealth = 0
        self.history: List[str] = []
        self.opponent_history: List[str] = []

        # Cross-match structures (safe even if reset every match)
        if not hasattr(self, "trust") or not isinstance(getattr(self, "trust"), dict):
            self.trust: Dict[str, float] = {}
        if not hasattr(self, "evidence") or not isinstance(getattr(self, "evidence"), dict):
            self.evidence: Dict[str, Dict[str, int]] = {}
        if not hasattr(self, "beliefs") or not isinstance(getattr(self, "beliefs"), dict):
            self.beliefs: Dict[str, Dict[str, float]] = {}

    def decide_action(self, opponent, shared_trust=None):
        # Ensure expected attributes exist even if this Agent object was created by older code.
        if not hasattr(self, "strategy") and hasattr(self, "strategy_fn"):
            self.strategy = self.strategy_fn
        if not hasattr(self, "trust") or not isinstance(getattr(self, "trust"), dict):
            self.trust = {}

        if self.strategy is not None:
            return self.strategy(self.history, self.opponent_history)

        trust_level = float(self.trust.get(getattr(opponent, "name", str(opponent)), 0.5))
        return COOPERATE if trust_level >= self.trust_threshold else DEFECT

    def update_trust(self, opponent_name: str, opponent_action: str, my_action: Optional[str] = None):
        # Ensure dicts exist
        if not hasattr(self, "trust") or not isinstance(getattr(self, "trust"), dict):
            self.trust = {}
        if not hasattr(self, "evidence") or not isinstance(getattr(self, "evidence"), dict):
            self.evidence = {}
        if not hasattr(self, "beliefs") or not isinstance(getattr(self, "beliefs"), dict):
            self.beliefs = {}

        if self.trust_model == 1:
            self._update_personal(opponent_name, opponent_action)
        elif self.trust_model in (2, 3):
            # Minimal TRAVOS-like / Hearsay placeholder:
            # treat as direct evidence Beta-Bernoulli and use posterior mean.
            self._update_beta(opponent_name, opponent_action)
        elif self.trust_model == 4:
            self._update_bayesian_type(opponent_name, opponent_action, my_action)
        elif self.trust_model == 5:
            # Adversarial reporting baseline - update direct trust, then invert it to simulate poisoned channel.
            self._update_personal(opponent_name, opponent_action)
            self.trust[opponent_name] = 1.0 - float(self.trust.get(opponent_name, 0.5))
        else:
            self._update_personal(opponent_name, opponent_action)

    def _update_personal(self, opponent_name: str, opponent_action: str):
        prev = float(self.trust.get(opponent_name, 0.5))
        obs = 1.0 if opponent_action == COOPERATE else 0.0
        self.trust[opponent_name] = (1.0 - self.alpha) * prev + self.alpha * obs

    def _update_beta(self, opponent_name: str, opponent_action: str):
        ev = self.evidence.setdefault(opponent_name, {"s": 0, "f": 0})
        if opponent_action == COOPERATE:
            ev["s"] += 1
        else:
            ev["f"] += 1
        s, f = ev["s"], ev["f"]
        # Beta(1,1) prior
        self.trust[opponent_name] = (s + 1.0) / (s + f + 2.0)

    def _update_bayesian_type(self, opponent_name: str, opponent_action: str, my_action: Optional[str]):
        """
        Discrete latent-type inference:
          z in {Coop, Recip, Def}
        Likelihood:
          Coop: P(C)=theta_C
          Def:  P(C)=theta_D
          Recip: if my_action last round was C, P(C)=theta_RC else theta_RD
        Posterior update by Bayes rule (categorical).
        """
        theta_C = 0.85
        theta_D = 0.15
        theta_RC = 0.80
        theta_RD = 0.20

        b = self.beliefs.setdefault(opponent_name, {"Coop": 1 / 3, "Recip": 1 / 3, "Def": 1 / 3})

        if my_action is None:
            pC_recip = 0.50
        else:
            pC_recip = theta_RC if my_action == COOPERATE else theta_RD

        obsC = (opponent_action == COOPERATE)

        def like(pC: float) -> float:
            return pC if obsC else (1.0 - pC)

        post = {
            "Coop": b["Coop"] * like(theta_C),
            "Recip": b["Recip"] * like(pC_recip),
            "Def": b["Def"] * like(theta_D),
        }
        Z = post["Coop"] + post["Recip"] + post["Def"]
        if Z <= 0:
            b["Coop"] = b["Recip"] = b["Def"] = 1 / 3
        else:
            b["Coop"] = post["Coop"] / Z
            b["Recip"] = post["Recip"] / Z
            b["Def"] = post["Def"] / Z

        p_next = b["Coop"] * theta_C + b["Def"] * theta_D + b["Recip"] * pC_recip
        self.trust[opponent_name] = float(p_next)
