import unittest

from trust_rl_system.cda_nash_equilibrium import ABSTAIN, COOPERATE, DECEIVE
from trust_rl_system.promissory_trust_game import (
    PromiseMove,
    PromissoryAgent,
    PromissoryDilemma,
    abstain_move,
    cda_equilibrium_strategy,
    classify_cda_action,
    full_deceiver,
    honest_full,
    honest_half,
    partial_deceiver,
    skeptical_reciprocator,
    transparent_selfish,
)


class PromissoryTrustGameTests(unittest.TestCase):
    def test_fulfillment_tracks_promise_delivery_gap(self):
        self.assertEqual(PromiseMove(1.0, 1.0).fulfillment, 1.0)
        self.assertEqual(PromiseMove(1.0, 0.0).fulfillment, 0.0)
        self.assertAlmostEqual(PromiseMove(1.0, 0.35).fulfillment, 0.35)
        self.assertEqual(PromiseMove(0.0, 0.0).fulfillment, 0.5)

    def test_deception_reduces_observer_trust(self):
        game = PromissoryDilemma()
        subject = PromissoryAgent("Subject", skeptical_reciprocator, trust_threshold=0.0)
        actor = PromissoryAgent("Actor", full_deceiver)

        _score_subject, _score_actor, _records = game.run_match(subject, actor, rounds=3)

        self.assertLess(subject.trust_for(actor.name), subject.initial_trust)

    def test_honest_delivery_increases_observer_trust(self):
        game = PromissoryDilemma()
        subject = PromissoryAgent("Subject", skeptical_reciprocator, trust_threshold=0.0)
        actor = PromissoryAgent("Actor", honest_full)

        _score_subject, _score_actor, _records = game.run_match(subject, actor, rounds=3)

        self.assertGreater(subject.trust_for(actor.name), subject.initial_trust)

    def test_partial_deception_lands_between_honesty_and_full_deception(self):
        game = PromissoryDilemma()

        honest_subject = PromissoryAgent("Subject", skeptical_reciprocator, trust_threshold=0.0)
        honest_actor = PromissoryAgent("Actor", honest_full)
        game.run_match(honest_subject, honest_actor, rounds=4)

        partial_subject = PromissoryAgent("Subject", skeptical_reciprocator, trust_threshold=0.0)
        partial_actor = PromissoryAgent("Actor", partial_deceiver)
        game.run_match(partial_subject, partial_actor, rounds=4)

        deceptive_subject = PromissoryAgent("Subject", skeptical_reciprocator, trust_threshold=0.0)
        deceptive_actor = PromissoryAgent("Actor", full_deceiver)
        game.run_match(deceptive_subject, deceptive_actor, rounds=4)

        self.assertGreater(
            honest_subject.trust_for(honest_actor.name),
            partial_subject.trust_for(partial_actor.name),
        )
        self.assertGreater(
            partial_subject.trust_for(partial_actor.name),
            deceptive_subject.trust_for(deceptive_actor.name),
        )

    def test_payoff_uses_actual_delivery_not_promised_delivery(self):
        game = PromissoryDilemma(benefit_multiplier=3.0)
        honest = PromiseMove(1.0, 1.0)
        deceptive = PromiseMove(1.0, 0.0)

        payoff_a, payoff_b = game.payoff(honest, deceptive)

        self.assertEqual(payoff_a, -1.0)
        self.assertEqual(payoff_b, 3.0)

    def test_abstention_exits_exchange_without_payoff(self):
        game = PromissoryDilemma(benefit_multiplier=3.0)
        payoff_a, payoff_b = game.payoff(abstain_move(), PromiseMove(1.0, 1.0))

        self.assertEqual(payoff_a, 0.0)
        self.assertEqual(payoff_b, 0.0)

    def test_promissory_moves_are_classified_into_cda_nash_actions(self):
        agent = PromissoryAgent("Agent", honest_full)
        opponent = PromissoryAgent("Opponent", honest_full)

        self.assertEqual(classify_cda_action(honest_full(agent, opponent, 0)), COOPERATE)
        self.assertEqual(classify_cda_action(honest_half(agent, opponent, 0)), COOPERATE)
        self.assertEqual(classify_cda_action(full_deceiver(agent, opponent, 0)), DECEIVE)
        self.assertEqual(classify_cda_action(partial_deceiver(agent, opponent, 0)), DECEIVE)
        self.assertEqual(classify_cda_action(transparent_selfish(agent, opponent, 0)), DECEIVE)
        self.assertEqual(classify_cda_action(abstain_move()), ABSTAIN)
        self.assertEqual(PromiseMove(1.0, 1.0).cda_action, COOPERATE)

    def test_round_records_include_cda_nash_overlay(self):
        game = PromissoryDilemma()
        honest = PromissoryAgent("Honest", honest_full)
        deceiver = PromissoryAgent("Deceiver", full_deceiver)

        record = game.play_round(honest, deceiver, 0)

        self.assertEqual(record.cda_action_a, COOPERATE)
        self.assertEqual(record.cda_action_b, DECEIVE)
        self.assertEqual(record.cda_nash_payoff_a, 0.0)
        self.assertEqual(record.cda_nash_payoff_b, 2.0)

    def test_cda_equilibrium_strategy_is_available_from_promissory_layer(self):
        strategy = cda_equilibrium_strategy()

        self.assertAlmostEqual(strategy[COOPERATE], 1 / 3)
        self.assertAlmostEqual(strategy[DECEIVE], 1 / 3)
        self.assertAlmostEqual(strategy[ABSTAIN], 1 / 3)


if __name__ == "__main__":
    unittest.main()
