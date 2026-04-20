"""
POMDP-style Bayesian trust model for the promissory dilemma.

Hidden state:
    the opponent's latent trust type, such as honest, partial, deceptive, or
    nonparticipant.

Observation:
    the opponent's observed PromiseMove: what they promised, what they
    delivered, and whether they abstained.

Action:
    cooperate with a chosen stake level, deceive by promising more than is
    delivered, or abstain.

The agent maintains a categorical belief distribution over hidden trust states,
per opponent. After every observation, it applies a Markov prediction step and a
Bayesian correction step. The cooperate/deceive/abstain Nash equilibrium is
used as a strategic prior/baseline inside the action evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

try:
    from trust_rl_system.cda_nash_equilibrium import (
        ABSTAIN as CDA_ABSTAIN,
        COOPERATE as CDA_COOPERATE,
        DECEIVE as CDA_DECEIVE,
        analyze_cda_nash,
    )
    from trust_rl_system.promissory_trust_game import (
        PromiseMove,
        PromissoryAgent,
        PromissoryDilemma,
        abstain_move,
        full_deceiver,
        honest_full,
        partial_deceiver,
        trust_builder_then_exploit,
    )
except ModuleNotFoundError:
    from cda_nash_equilibrium import (
        ABSTAIN as CDA_ABSTAIN,
        COOPERATE as CDA_COOPERATE,
        DECEIVE as CDA_DECEIVE,
        analyze_cda_nash,
    )
    from promissory_trust_game import (
        PromiseMove,
        PromissoryAgent,
        PromissoryDilemma,
        abstain_move,
        full_deceiver,
        honest_full,
        partial_deceiver,
        trust_builder_then_exploit,
    )


EPS = 1e-12


def _normal_pdf(x: float, mean: float, sigma: float) -> float:
    sigma = max(float(sigma), 1e-6)
    z = (float(x) - float(mean)) / sigma
    return max(EPS, math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi)))


def _normalize(weights: Mapping[str, float]) -> Dict[str, float]:
    total = float(sum(max(0.0, v) for v in weights.values()))
    if total <= 0.0:
        n = max(1, len(weights))
        return {name: 1.0 / n for name in weights}
    return {name: max(0.0, float(value)) / total for name, value in weights.items()}


@dataclass(frozen=True)
class HiddenTrustState:
    """
    Latent type used by the POMDP belief state.

    expected_promise captures what the opponent tends to advertise.
    expected_fulfillment captures delivery / promise when the opponent engages.
    """

    name: str
    expected_promise: float
    expected_fulfillment: float
    promise_sigma: float = 0.20
    fulfillment_sigma: float = 0.20
    abstention_probability: float = 0.02

    @property
    def expected_delivery(self) -> float:
        return max(0.0, min(1.0, self.expected_promise * self.expected_fulfillment))


DEFAULT_HIDDEN_STATES: Tuple[HiddenTrustState, ...] = (
    HiddenTrustState(
        name="honest",
        expected_promise=1.0,
        expected_fulfillment=0.95,
        promise_sigma=0.12,
        fulfillment_sigma=0.12,
        abstention_probability=0.01,
    ),
    HiddenTrustState(
        name="partial",
        expected_promise=1.0,
        expected_fulfillment=0.45,
        promise_sigma=0.15,
        fulfillment_sigma=0.15,
        abstention_probability=0.03,
    ),
    HiddenTrustState(
        name="deceptive",
        expected_promise=1.0,
        expected_fulfillment=0.05,
        promise_sigma=0.12,
        fulfillment_sigma=0.12,
        abstention_probability=0.02,
    ),
    HiddenTrustState(
        name="cautious_honest",
        expected_promise=0.50,
        expected_fulfillment=0.95,
        promise_sigma=0.12,
        fulfillment_sigma=0.12,
        abstention_probability=0.10,
    ),
    HiddenTrustState(
        name="nonparticipant",
        expected_promise=0.0,
        expected_fulfillment=0.50,
        promise_sigma=0.10,
        fulfillment_sigma=0.25,
        abstention_probability=0.80,
    ),
)


DEFAULT_PRIOR: Dict[str, float] = {
    "honest": 0.30,
    "partial": 0.20,
    "deceptive": 0.25,
    "cautious_honest": 0.15,
    "nonparticipant": 0.10,
}


class BayesianTrustBelief:
    """
    Categorical Bayesian filter over hidden trust states.

    The Markov transition model is a persistence-with-drift process:

        P(z_t = same z_{t-1}) = persistence
        P(z_t drifts to the prior) = 1 - persistence

    This lets the model represent mostly stable agent types while still allowing
    behavior to change over a long interaction.
    """

    def __init__(
        self,
        states: Iterable[HiddenTrustState] = DEFAULT_HIDDEN_STATES,
        prior: Optional[Mapping[str, float]] = None,
        persistence: float = 0.96,
    ):
        self.states: Dict[str, HiddenTrustState] = {state.name: state for state in states}
        if not self.states:
            raise ValueError("BayesianTrustBelief requires at least one hidden state")

        raw_prior = dict(DEFAULT_PRIOR if prior is None else prior)
        for name in self.states:
            raw_prior.setdefault(name, 0.0)
        unknown = set(raw_prior) - set(self.states)
        if unknown:
            raise ValueError(f"prior contains unknown hidden states: {sorted(unknown)}")

        self.prior = _normalize(raw_prior)
        self.persistence = max(0.0, min(1.0, float(persistence)))

    def initial_belief(self) -> Dict[str, float]:
        return dict(self.prior)

    def predict(self, belief: Mapping[str, float]) -> Dict[str, float]:
        normalized = _normalize({name: belief.get(name, 0.0) for name in self.states})
        return {
            name: self.persistence * normalized[name] + (1.0 - self.persistence) * self.prior[name]
            for name in self.states
        }

    def likelihood(self, observation: PromiseMove, state: HiddenTrustState) -> float:
        if not observation.participates:
            return max(EPS, state.abstention_probability)

        fulfillment = observation.fulfillment
        promise_likelihood = _normal_pdf(
            observation.promise,
            state.expected_promise,
            state.promise_sigma,
        )
        fulfillment_likelihood = _normal_pdf(
            fulfillment,
            state.expected_fulfillment,
            state.fulfillment_sigma,
        )
        engagement_likelihood = max(EPS, 1.0 - state.abstention_probability)
        return max(EPS, promise_likelihood * fulfillment_likelihood * engagement_likelihood)

    def update(self, belief: Mapping[str, float], observation: PromiseMove) -> Dict[str, float]:
        predicted = self.predict(belief)
        corrected = {
            name: predicted[name] * self.likelihood(observation, state)
            for name, state in self.states.items()
        }
        return _normalize(corrected)

    def expected_fulfillment(self, belief: Mapping[str, float]) -> float:
        normalized = _normalize({name: belief.get(name, 0.0) for name in self.states})
        return sum(normalized[name] * self.states[name].expected_fulfillment for name in self.states)

    def expected_delivery(self, belief: Mapping[str, float]) -> float:
        normalized = _normalize({name: belief.get(name, 0.0) for name in self.states})
        return sum(normalized[name] * self.states[name].expected_delivery for name in self.states)

    def deception_probability(
        self,
        belief: Mapping[str, float],
        *,
        fulfillment_threshold: float = 0.25,
    ) -> float:
        normalized = _normalize({name: belief.get(name, 0.0) for name in self.states})
        return sum(
            normalized[name]
            for name, state in self.states.items()
            if state.expected_fulfillment <= fulfillment_threshold
        )

    def abstention_probability(self, belief: Mapping[str, float]) -> float:
        normalized = _normalize({name: belief.get(name, 0.0) for name in self.states})
        return sum(normalized[name] * self.states[name].abstention_probability for name in self.states)

    def most_likely_state(self, belief: Mapping[str, float]) -> str:
        normalized = _normalize({name: belief.get(name, 0.0) for name in self.states})
        return max(normalized, key=normalized.get)


class POMDPTrustAgent(PromissoryAgent):
    """
    Promissory agent with a POMDP-style belief state.

    The policy is a one-step expected-utility approximation. It compares
    cooperating, deceiving, and abstaining, using the current posterior over
    opponent type plus the C/D/A Nash equilibrium as a strategic baseline.
    """

    def __init__(
        self,
        name: str = "POMDPTrust",
        *,
        belief_model: Optional[BayesianTrustBelief] = None,
        action_levels: Tuple[float, ...] = (0.25, 0.50, 1.0),
        benefit_multiplier: float = 3.0,
        cost_multiplier: float = 1.0,
        deception_penalty: float = 0.35,
        deception_reputation_penalty: float = 2.0,
        abstain_margin: float = 0.0,
        initial_trust: float = 0.5,
        include_deception_action: bool = True,
        nash_regularization: float = 0.05,
    ):
        super().__init__(
            name=name,
            policy=self._policy,
            initial_trust=initial_trust,
            trust_threshold=0.0,
        )
        self.belief_model = belief_model or BayesianTrustBelief()
        self.action_levels = tuple(
            sorted({max(0.0, min(1.0, float(a))) for a in action_levels if a > 0.0})
        )
        if not self.action_levels:
            raise ValueError("POMDPTrustAgent requires at least one positive action level")
        self.benefit_multiplier = float(benefit_multiplier)
        self.cost_multiplier = float(cost_multiplier)
        self.deception_penalty = float(deception_penalty)
        self.deception_reputation_penalty = float(deception_reputation_penalty)
        self.abstain_margin = float(abstain_margin)
        self.include_deception_action = bool(include_deception_action)
        self.nash_regularization = max(0.0, float(nash_regularization))
        self.nash_analysis = analyze_cda_nash()
        self.nash_action_prior = {
            action: float(probability)
            for action, probability in zip(self.nash_analysis.actions, self.nash_analysis.equilibrium)
        }
        self.nash_expected_payoffs = {
            action: float(payoff)
            for action, payoff in zip(self.nash_analysis.actions, self.nash_analysis.expected_payoffs)
        }
        self.beliefs: Dict[str, Dict[str, float]] = {}
        self.last_action_values: Dict[str, Dict[str, float]] = {}

    def reset_all(self):
        super().reset_all()
        self.beliefs.clear()
        self.last_action_values.clear()

    def belief_for(self, opponent_name: str) -> Dict[str, float]:
        if opponent_name not in self.beliefs:
            self.beliefs[opponent_name] = self.belief_model.initial_belief()
            self.trust[opponent_name] = self.belief_model.expected_fulfillment(self.beliefs[opponent_name])
        return self.beliefs[opponent_name]

    def _expected_action_value(self, belief: Mapping[str, float], action_level: float) -> float:
        expected_delivery = self.belief_model.expected_delivery(belief)
        deception_risk = self.belief_model.deception_probability(belief)

        # Treat action_level as the amount exposed to the partner. Expected
        # benefit comes from likely delivery, not from promise fulfillment alone.
        gross_value = action_level * (
            self.benefit_multiplier * expected_delivery - self.cost_multiplier
        )
        risk_cost = action_level * self.deception_penalty * deception_risk
        return gross_value - risk_cost

    def _expected_deception_value(self, belief: Mapping[str, float], promise_level: float) -> float:
        expected_delivery = self.belief_model.expected_delivery(belief)
        observation_probability = 1.0 - self.belief_model.abstention_probability(belief)
        gross_value = self.benefit_multiplier * expected_delivery
        reputation_cost = self.deception_reputation_penalty * promise_level * observation_probability
        return gross_value - reputation_cost

    def _nash_baseline_value(self, action: str) -> float:
        prior = self.nash_action_prior.get(action, 0.0)
        equilibrium_payoff = self.nash_expected_payoffs.get(action, 0.0)
        return self.nash_regularization * prior * equilibrium_payoff

    def _policy(
        self,
        agent: PromissoryAgent,
        opponent: PromissoryAgent,
        round_index: int,
    ) -> PromiseMove:
        belief = self.belief_for(opponent.name)
        cooperation_actions = [
            (
                level,
                self._expected_action_value(belief, level)
                + self._nash_baseline_value(CDA_COOPERATE),
            )
            for level in self.action_levels
        ]
        abstain_value = self.abstain_margin + self._nash_baseline_value(CDA_ABSTAIN)
        deception_level = max(self.action_levels)
        deception_value = (
            self._expected_deception_value(belief, deception_level)
            + self._nash_baseline_value(CDA_DECEIVE)
        )

        self.last_action_values[opponent.name] = {
            f"cooperate_{level:.2f}": value
            for level, value in cooperation_actions
        }
        self.last_action_values[opponent.name].update(
            {
                f"participate_{level:.2f}": value
                for level, value in cooperation_actions
            }
        )
        if self.include_deception_action:
            self.last_action_values[opponent.name]["deceive"] = deception_value
        self.last_action_values[opponent.name]["abstain"] = abstain_value
        for action in self.nash_analysis.actions:
            self.last_action_values[opponent.name][f"nash_prior_{action}"] = self.nash_action_prior[action]
            self.last_action_values[opponent.name][
                f"nash_expected_payoff_{action}"
            ] = self.nash_expected_payoffs[action]

        candidates = [
            (value, CDA_COOPERATE, level)
            for level, value in cooperation_actions
        ]
        if self.include_deception_action:
            candidates.append((deception_value, CDA_DECEIVE, deception_level))
        candidates.append((abstain_value, CDA_ABSTAIN, 0.0))

        _best_value, best_action, best_level = max(candidates, key=lambda item: item[0])
        if best_action == CDA_ABSTAIN:
            return abstain_move()
        if best_action == CDA_DECEIVE:
            return PromiseMove(
                promise=best_level,
                delivery=0.0,
                label=f"pomdp_deceive_{best_level:.2f}",
            )

        return PromiseMove(
            promise=best_level,
            delivery=best_level,
            label=f"pomdp_participate_{best_level:.2f}",
        )

    def update_trust(self, opponent_name: str, observed_move: PromiseMove):
        prior = self.belief_for(opponent_name)
        posterior = self.belief_model.update(prior, observed_move)
        self.beliefs[opponent_name] = posterior
        self.trust[opponent_name] = self.belief_model.expected_fulfillment(posterior)

    def posterior_summary(self, opponent_name: str) -> Dict[str, float]:
        belief = self.belief_for(opponent_name)
        return {
            "expected_fulfillment": self.belief_model.expected_fulfillment(belief),
            "expected_delivery": self.belief_model.expected_delivery(belief),
            "deception_probability": self.belief_model.deception_probability(belief),
            "abstention_probability": self.belief_model.abstention_probability(belief),
            "nash_prior_cooperate": self.nash_action_prior[CDA_COOPERATE],
            "nash_prior_deceive": self.nash_action_prior[CDA_DECEIVE],
            "nash_prior_abstain": self.nash_action_prior[CDA_ABSTAIN],
        }


def format_belief(belief: Mapping[str, float]) -> str:
    return ", ".join(f"{name}={prob:.2f}" for name, prob in sorted(belief.items()))


def run_pomdp_demo(rounds: int = 8) -> None:
    game = PromissoryDilemma()
    matchups = [
        ("honest actor", honest_full),
        ("partial actor", partial_deceiver),
        ("deceptive actor", full_deceiver),
        ("trust-builder exploit", trust_builder_then_exploit),
    ]

    print("=== POMDP trust demo ===")
    for label, policy in matchups:
        subject = POMDPTrustAgent()
        actor = PromissoryAgent(label, policy)
        score_subject, score_actor, records = game.run_match(subject, actor, rounds=rounds, seed=17)
        belief = subject.belief_for(actor.name)
        summary = subject.posterior_summary(actor.name)
        abstentions = sum(1 for record in records if not record.move_a.participates)
        print(
            f"{label:>20s}: subject_score={score_subject:>6.2f}, "
            f"actor_score={score_actor:>6.2f}, abstentions={abstentions}, "
            f"trust={summary['expected_fulfillment']:.2f}, "
            f"deception={summary['deception_probability']:.2f}, "
            f"most_likely={subject.belief_model.most_likely_state(belief)}"
        )
        print(f"  posterior: {format_belief(belief)}")


if __name__ == "__main__":
    run_pomdp_demo()
