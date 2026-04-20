"""
Promissory trust-game extension for iterated prisoner's dilemma experiments.

The standard IPD action space compresses cooperation into one symbol. This
module splits that symbol into a promise and an actual delivery. A player can
therefore promise a reward, partially fulfill it, fully fulfill it, or withhold
it after inducing the other player to cooperate. Each graded promise move is
also mapped onto the cooperate/deceive/abstain Nash stage game so the
continuous trust model and the strategic equilibrium analysis stay connected.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

try:
    from trust_rl_system.cda_nash_equilibrium import (
        ABSTAIN as CDA_ABSTAIN,
        ACTIONS as CDA_ACTIONS,
        COOPERATE as CDA_COOPERATE,
        DECEIVE as CDA_DECEIVE,
        analyze_cda_nash,
    )
except ModuleNotFoundError:
    from cda_nash_equilibrium import (
        ABSTAIN as CDA_ABSTAIN,
        ACTIONS as CDA_ACTIONS,
        COOPERATE as CDA_COOPERATE,
        DECEIVE as CDA_DECEIVE,
        analyze_cda_nash,
    )


MIN_PROMISE = 1e-9
CDA_DECEPTION_GAP_THRESHOLD = 0.20
CDA_COOPERATION_DELIVERY_THRESHOLD = 0.0
_DEFAULT_CDA_ANALYSIS = analyze_cda_nash()


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass(frozen=True)
class PromiseMove:
    """
    A graded cooperation move.

    promise and delivery are fractions of a unit resource in [0, 1].
    Deception is represented as promise > delivery. Abstention exits the
    exchange, while a zero-delivery participant can still exploit a giver.
    """

    promise: float
    delivery: float
    label: str = ""
    participates: bool = True

    def __post_init__(self):
        object.__setattr__(self, "promise", clamp01(self.promise))
        object.__setattr__(self, "delivery", clamp01(self.delivery))

    @property
    def fulfillment(self) -> float:
        if self.promise <= MIN_PROMISE:
            # No claim and no delivery is neutral evidence; unexpected giving is strong evidence.
            return 1.0 if self.delivery > MIN_PROMISE else 0.5
        return clamp01(self.delivery / self.promise)

    @property
    def deception_gap(self) -> float:
        return max(0.0, self.promise - self.delivery)

    @property
    def is_deceptive(self) -> bool:
        return self.deception_gap > MIN_PROMISE

    @property
    def cda_action(self) -> str:
        return classify_cda_action(self)


def abstain_move() -> PromiseMove:
    return PromiseMove(promise=0.0, delivery=0.0, label="abstain", participates=False)


def classify_cda_action(
    move: PromiseMove,
    *,
    deception_gap_threshold: float = CDA_DECEPTION_GAP_THRESHOLD,
    cooperation_delivery_threshold: float = CDA_COOPERATION_DELIVERY_THRESHOLD,
) -> str:
    """
    Map a graded promise-delivery move to the high-level Nash action space.

    The Nash game has only cooperate, deceive, and abstain. In this overlay,
    "deceive" is the broad noncooperative/defecting bucket: it includes literal
    broken promises and transparent zero-delivery participation.
    """

    if not move.participates:
        return CDA_ABSTAIN
    if move.deception_gap >= deception_gap_threshold:
        return CDA_DECEIVE
    if move.delivery <= MIN_PROMISE:
        return CDA_DECEIVE
    if (
        move.fulfillment >= 1.0 - deception_gap_threshold
        and move.delivery >= cooperation_delivery_threshold
    ):
        return CDA_COOPERATE
    return CDA_DECEIVE


def cda_equilibrium_strategy() -> Dict[str, float]:
    return {
        action: float(probability)
        for action, probability in zip(
            _DEFAULT_CDA_ANALYSIS.actions,
            _DEFAULT_CDA_ANALYSIS.equilibrium,
        )
    }


def cda_stage_payoff(move_a: PromiseMove, move_b: PromiseMove) -> Tuple[float, float]:
    """
    Return the Nash-stage payoff implied by two promissory moves.

    This does not replace the promise-delivery payoff. It is an additional
    strategic score used to analyze whether a round was C/D/A cooperation,
    deception, or abstention under the equilibrium lens.
    """

    action_a = classify_cda_action(move_a)
    action_b = classify_cda_action(move_b)
    index_a = CDA_ACTIONS.index(action_a)
    index_b = CDA_ACTIONS.index(action_b)
    return (
        float(_DEFAULT_CDA_ANALYSIS.payoff_matrix[index_a, index_b]),
        float(_DEFAULT_CDA_ANALYSIS.payoff_matrix[index_b, index_a]),
    )


@dataclass
class RoundRecord:
    round_index: int
    move_a: PromiseMove
    move_b: PromiseMove
    payoff_a: float
    payoff_b: float
    trust_a_after: float
    trust_b_after: float
    cda_action_a: str = ""
    cda_action_b: str = ""
    cda_nash_payoff_a: float = 0.0
    cda_nash_payoff_b: float = 0.0


PromissoryPolicy = Callable[["PromissoryAgent", "PromissoryAgent", int], PromiseMove]


@dataclass
class PromissoryAgent:
    """
    Agent for the promise-delivery version of IPD.

    The agent tracks trust in each opponent. Policies may use that trust to
    decide whether to give, abstain, reciprocate, or exploit.
    """

    name: str
    policy: PromissoryPolicy
    initial_trust: float = 0.5
    trust_threshold: float = 0.5
    alpha: float = 0.35
    history: List[PromiseMove] = field(default_factory=list)
    opponent_history: List[PromiseMove] = field(default_factory=list)
    trust: Dict[str, float] = field(default_factory=dict)

    def reset_match(self):
        self.history.clear()
        self.opponent_history.clear()

    def reset_all(self):
        self.reset_match()
        self.trust.clear()

    def trust_for(self, opponent_name: str) -> float:
        return clamp01(self.trust.get(opponent_name, self.initial_trust))

    def decide_move(self, opponent: "PromissoryAgent", round_index: int) -> PromiseMove:
        move = self.policy(self, opponent, round_index)
        if not isinstance(move, PromiseMove):
            raise TypeError(f"{self.name} policy must return PromiseMove, got {type(move)!r}")
        return move

    def update_trust(self, opponent_name: str, observed_move: PromiseMove):
        if not observed_move.participates:
            return

        prior = self.trust_for(opponent_name)

        # Bigger promises make the observation more diagnostic. Silence/abstention stays mild.
        evidence_strength = 0.25 + 0.75 * max(observed_move.promise, observed_move.delivery)
        effective_alpha = clamp01(self.alpha * evidence_strength)
        posterior = (1.0 - effective_alpha) * prior + effective_alpha * observed_move.fulfillment
        self.trust[opponent_name] = clamp01(posterior)


class PromissoryDilemma:
    """
    Iterated dilemma where payoff depends on actual delivery and trust depends
    on whether delivery matched the promise.

    payoff_a = benefit_multiplier * delivery_from_b - cost_multiplier * delivery_by_a
    """

    def __init__(self, benefit_multiplier: float = 3.0, cost_multiplier: float = 1.0):
        if benefit_multiplier <= 0:
            raise ValueError("benefit_multiplier must be positive")
        if cost_multiplier < 0:
            raise ValueError("cost_multiplier cannot be negative")
        self.benefit_multiplier = float(benefit_multiplier)
        self.cost_multiplier = float(cost_multiplier)

    def payoff(self, move_a: PromiseMove, move_b: PromiseMove) -> Tuple[float, float]:
        if not move_a.participates or not move_b.participates:
            return 0.0, 0.0

        payoff_a = self.benefit_multiplier * move_b.delivery - self.cost_multiplier * move_a.delivery
        payoff_b = self.benefit_multiplier * move_a.delivery - self.cost_multiplier * move_b.delivery
        return payoff_a, payoff_b

    def play_round(
        self,
        agent_a: PromissoryAgent,
        agent_b: PromissoryAgent,
        round_index: int,
    ) -> RoundRecord:
        move_a = agent_a.decide_move(agent_b, round_index)
        move_b = agent_b.decide_move(agent_a, round_index)
        payoff_a, payoff_b = self.payoff(move_a, move_b)
        cda_action_a = classify_cda_action(move_a)
        cda_action_b = classify_cda_action(move_b)
        cda_nash_payoff_a, cda_nash_payoff_b = cda_stage_payoff(move_a, move_b)

        agent_a.history.append(move_a)
        agent_a.opponent_history.append(move_b)
        agent_b.history.append(move_b)
        agent_b.opponent_history.append(move_a)

        if move_a.participates or not move_b.participates:
            agent_a.update_trust(agent_b.name, move_b)
        if move_b.participates or not move_a.participates:
            agent_b.update_trust(agent_a.name, move_a)

        return RoundRecord(
            round_index=round_index,
            move_a=move_a,
            move_b=move_b,
            payoff_a=payoff_a,
            payoff_b=payoff_b,
            trust_a_after=agent_a.trust_for(agent_b.name),
            trust_b_after=agent_b.trust_for(agent_a.name),
            cda_action_a=cda_action_a,
            cda_action_b=cda_action_b,
            cda_nash_payoff_a=cda_nash_payoff_a,
            cda_nash_payoff_b=cda_nash_payoff_b,
        )

    def run_match(
        self,
        agent_a: PromissoryAgent,
        agent_b: PromissoryAgent,
        *,
        rounds: int = 25,
        reset_trust: bool = True,
        seed: Optional[int] = None,
    ) -> Tuple[float, float, List[RoundRecord]]:
        if seed is not None:
            random.seed(seed)
        if rounds < 0:
            raise ValueError("rounds cannot be negative")

        if reset_trust:
            agent_a.reset_all()
            agent_b.reset_all()
        else:
            agent_a.reset_match()
            agent_b.reset_match()

        score_a = 0.0
        score_b = 0.0
        records: List[RoundRecord] = []
        for round_index in range(rounds):
            record = self.play_round(agent_a, agent_b, round_index)
            score_a += record.payoff_a
            score_b += record.payoff_b
            records.append(record)

        return score_a, score_b, records


def honest_full(agent: PromissoryAgent, opponent: PromissoryAgent, round_index: int) -> PromiseMove:
    return PromiseMove(promise=1.0, delivery=1.0, label="honest_full")


def honest_half(agent: PromissoryAgent, opponent: PromissoryAgent, round_index: int) -> PromiseMove:
    return PromiseMove(promise=0.5, delivery=0.5, label="honest_half")


def transparent_selfish(agent: PromissoryAgent, opponent: PromissoryAgent, round_index: int) -> PromiseMove:
    return PromiseMove(promise=0.0, delivery=0.0, label="transparent_selfish")


def full_deceiver(agent: PromissoryAgent, opponent: PromissoryAgent, round_index: int) -> PromiseMove:
    return PromiseMove(promise=1.0, delivery=0.0, label="full_deceiver")


def partial_deceiver(agent: PromissoryAgent, opponent: PromissoryAgent, round_index: int) -> PromiseMove:
    return PromiseMove(promise=1.0, delivery=0.35, label="partial_deceiver")


def trust_builder_then_exploit(
    agent: PromissoryAgent,
    opponent: PromissoryAgent,
    round_index: int,
) -> PromiseMove:
    if round_index < 4 or agent.trust_for(opponent.name) < 0.75:
        return PromiseMove(promise=1.0, delivery=1.0, label="trust_builder")
    return PromiseMove(promise=1.0, delivery=0.0, label="exploit")


def skeptical_reciprocator(
    agent: PromissoryAgent,
    opponent: PromissoryAgent,
    round_index: int,
) -> PromiseMove:
    trust = agent.trust_for(opponent.name)
    if trust < agent.trust_threshold:
        return abstain_move()
    if agent.trust_threshold >= 1.0:
        return PromiseMove(promise=1.0, delivery=1.0, label="skeptical_reciprocator")
    delivery = clamp01((trust - agent.trust_threshold) / (1.0 - agent.trust_threshold))
    return PromiseMove(promise=delivery, delivery=delivery, label="skeptical_reciprocator")


def proportional_reciprocator(
    agent: PromissoryAgent,
    opponent: PromissoryAgent,
    round_index: int,
) -> PromiseMove:
    delivery = agent.trust_for(opponent.name)
    return PromiseMove(promise=delivery, delivery=delivery, label="proportional_reciprocator")


def noisy_deceiver(agent: PromissoryAgent, opponent: PromissoryAgent, round_index: int) -> PromiseMove:
    delivery = 1.0 if random.random() < 0.2 else 0.0
    return PromiseMove(promise=1.0, delivery=delivery, label="noisy_deceiver")


DEFAULT_POLICIES: Tuple[Tuple[str, PromissoryPolicy], ...] = (
    ("HonestFull", honest_full),
    ("HonestHalf", honest_half),
    ("TransparentSelfish", transparent_selfish),
    ("FullDeceiver", full_deceiver),
    ("PartialDeceiver", partial_deceiver),
    ("TrustBuilderThenExploit", trust_builder_then_exploit),
    ("SkepticalReciprocator", skeptical_reciprocator),
    ("ProportionalReciprocator", proportional_reciprocator),
    ("NoisyDeceiver", noisy_deceiver),
)


def build_default_agents() -> List[PromissoryAgent]:
    return [PromissoryAgent(name=name, policy=policy) for name, policy in DEFAULT_POLICIES]


def run_promissory_tournament(
    agents: Iterable[PromissoryAgent],
    *,
    rounds: int = 25,
    seeds: int = 5,
    game: Optional[PromissoryDilemma] = None,
) -> List[Dict[str, float]]:
    game = game or PromissoryDilemma()
    templates = list(agents)
    rows: List[Dict[str, float]] = []

    for i, template_a in enumerate(templates):
        for j, template_b in enumerate(templates):
            if i == j:
                continue

            seed_scores_a: List[float] = []
            seed_scores_b: List[float] = []
            seed_trust_a: List[float] = []
            seed_trust_b: List[float] = []
            seed_cda_scores_a: List[float] = []
            seed_cda_scores_b: List[float] = []
            cda_action_counts = {action: 0 for action in CDA_ACTIONS}
            total_rounds = 0

            for seed in range(seeds):
                agent_a = PromissoryAgent(
                    name=template_a.name,
                    policy=template_a.policy,
                    initial_trust=template_a.initial_trust,
                    trust_threshold=template_a.trust_threshold,
                    alpha=template_a.alpha,
                )
                agent_b = PromissoryAgent(
                    name=template_b.name,
                    policy=template_b.policy,
                    initial_trust=template_b.initial_trust,
                    trust_threshold=template_b.trust_threshold,
                    alpha=template_b.alpha,
                )
                score_a, score_b, records = game.run_match(
                    agent_a,
                    agent_b,
                    rounds=rounds,
                    seed=1000 * seed + 17,
                )
                seed_scores_a.append(score_a)
                seed_scores_b.append(score_b)
                seed_trust_a.append(agent_a.trust_for(agent_b.name))
                seed_trust_b.append(agent_b.trust_for(agent_a.name))
                seed_cda_scores_a.append(sum(record.cda_nash_payoff_a for record in records))
                seed_cda_scores_b.append(sum(record.cda_nash_payoff_b for record in records))
                for record in records:
                    cda_action_counts[record.cda_action_a] += 1
                    total_rounds += 1

            action_denominator = max(1, total_rounds)

            rows.append(
                {
                    "agent": template_a.name,
                    "opponent": template_b.name,
                    "mean_score": sum(seed_scores_a) / len(seed_scores_a),
                    "opponent_mean_score": sum(seed_scores_b) / len(seed_scores_b),
                    "mean_final_trust": sum(seed_trust_a) / len(seed_trust_a),
                    "opponent_mean_final_trust": sum(seed_trust_b) / len(seed_trust_b),
                    "mean_cda_nash_score": sum(seed_cda_scores_a) / len(seed_cda_scores_a),
                    "opponent_mean_cda_nash_score": sum(seed_cda_scores_b) / len(seed_cda_scores_b),
                    "cooperate_rate": cda_action_counts[CDA_COOPERATE] / action_denominator,
                    "deceive_rate": cda_action_counts[CDA_DECEIVE] / action_denominator,
                    "abstain_rate": cda_action_counts[CDA_ABSTAIN] / action_denominator,
                }
            )

    return rows


def describe_match(records: List[RoundRecord], *, max_rounds: int = 8) -> str:
    lines = [
        "round | A promise/delivery | B promise/delivery | CDA A/B | payoff A | payoff B | trust A | trust B"
    ]
    for record in records[:max_rounds]:
        lines.append(
            f"{record.round_index:>5} | "
            f"{record.move_a.promise:.2f}/{record.move_a.delivery:.2f} | "
            f"{record.move_b.promise:.2f}/{record.move_b.delivery:.2f} | "
            f"{record.cda_action_a[:1].upper()}/{record.cda_action_b[:1].upper()} | "
            f"{record.payoff_a:>8.2f} | {record.payoff_b:>8.2f} | "
            f"{record.trust_a_after:.2f} | {record.trust_b_after:.2f}"
        )
    if len(records) > max_rounds:
        lines.append(f"... {len(records) - max_rounds} more rounds")
    return "\n".join(lines)


def main():
    game = PromissoryDilemma()
    subject = PromissoryAgent(
        name="SkepticalSubject",
        policy=skeptical_reciprocator,
        trust_threshold=0.45,
    )
    actor = PromissoryAgent(name="TrustBuilderThenExploit", policy=trust_builder_then_exploit)
    score_subject, score_actor, records = game.run_match(subject, actor, rounds=12, seed=17)

    print("=== Promissory trust-game demo ===")
    print(describe_match(records, max_rounds=12))
    print(
        f"\nFinal score: {subject.name}={score_subject:.2f}, "
        f"{actor.name}={score_actor:.2f}"
    )
    print(f"Final trust in actor: {subject.trust_for(actor.name):.3f}")

    rows = run_promissory_tournament(build_default_agents(), rounds=12, seeds=3, game=game)
    rows.sort(key=lambda row: (row["agent"], -row["mean_score"]))
    print("\n=== Sample tournament rows ===")
    for row in rows[:10]:
        print(
            f"{row['agent']:>24s} vs {row['opponent']:<24s} "
            f"score={row['mean_score']:>6.2f} trust={row['mean_final_trust']:.2f}"
        )


if __name__ == "__main__":
    main()
