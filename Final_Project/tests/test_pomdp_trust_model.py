import unittest

from trust_rl_system.cda_nash_equilibrium import ABSTAIN, COOPERATE, DECEIVE
from trust_rl_system.pomdp_trust_model import BayesianTrustBelief, POMDPTrustAgent
from trust_rl_system.promissory_trust_game import (
    PromiseMove,
    PromissoryAgent,
    PromissoryDilemma,
    abstain_move,
    full_deceiver,
    honest_full,
)


class POMDPTrustModelTests(unittest.TestCase):
    def test_fulfilled_promise_shifts_posterior_toward_honest_type(self):
        model = BayesianTrustBelief()
        prior = model.initial_belief()
        posterior = model.update(prior, PromiseMove(promise=1.0, delivery=1.0))

        self.assertGreater(posterior["honest"], prior["honest"])
        self.assertEqual(model.most_likely_state(posterior), "honest")

    def test_broken_promise_shifts_posterior_toward_deceptive_type(self):
        model = BayesianTrustBelief()
        prior = model.initial_belief()
        posterior = model.update(prior, PromiseMove(promise=1.0, delivery=0.0))

        self.assertGreater(posterior["deceptive"], prior["deceptive"])
        self.assertEqual(model.most_likely_state(posterior), "deceptive")

    def test_abstention_is_observed_as_nonparticipant_evidence(self):
        model = BayesianTrustBelief()
        prior = model.initial_belief()
        posterior = model.update(prior, abstain_move())

        self.assertGreater(posterior["nonparticipant"], prior["nonparticipant"])
        self.assertEqual(model.most_likely_state(posterior), "nonparticipant")

    def test_pomdp_agent_abstains_after_observing_deception(self):
        game = PromissoryDilemma()
        subject = POMDPTrustAgent()
        actor = PromissoryAgent("Deceiver", full_deceiver)

        _subject_score, _actor_score, records = game.run_match(subject, actor, rounds=5)

        self.assertTrue(any(not record.move_a.participates for record in records[1:]))
        self.assertGreater(subject.posterior_summary(actor.name)["deception_probability"], 0.90)

    def test_pomdp_agent_keeps_participating_with_honest_actor(self):
        game = PromissoryDilemma()
        subject = POMDPTrustAgent()
        actor = PromissoryAgent("Honest", honest_full)

        _subject_score, _actor_score, records = game.run_match(subject, actor, rounds=5)

        self.assertTrue(all(record.move_a.participates for record in records))
        self.assertGreater(subject.posterior_summary(actor.name)["expected_fulfillment"], 0.90)

    def test_pomdp_agent_updates_from_observed_partner_abstention(self):
        game = PromissoryDilemma()
        subject = POMDPTrustAgent()
        abstainer = PromissoryAgent("Abstainer", lambda _a, _b, _round: abstain_move())

        game.run_match(subject, abstainer, rounds=1)

        self.assertEqual(subject.belief_model.most_likely_state(subject.belief_for(abstainer.name)), "nonparticipant")

    def test_simple_trust_agents_do_not_treat_abstention_as_fulfillment_evidence(self):
        game = PromissoryDilemma()
        subject = PromissoryAgent("Subject", honest_full)
        abstainer = PromissoryAgent("Abstainer", lambda _a, _b, _round: abstain_move())

        game.run_match(subject, abstainer, rounds=3)

        self.assertEqual(subject.trust_for(abstainer.name), subject.initial_trust)

    def test_pomdp_agent_evaluates_cda_nash_action_space(self):
        subject = POMDPTrustAgent()
        actor = PromissoryAgent("Honest", honest_full)

        move = subject.decide_move(actor, 0)
        action_values = subject.last_action_values[actor.name]
        summary = subject.posterior_summary(actor.name)

        self.assertEqual(move.cda_action, COOPERATE)
        self.assertIn("cooperate_1.00", action_values)
        self.assertIn("deceive", action_values)
        self.assertIn("abstain", action_values)
        self.assertAlmostEqual(summary["nash_prior_cooperate"], 1 / 3)
        self.assertAlmostEqual(summary["nash_prior_deceive"], 1 / 3)
        self.assertAlmostEqual(summary["nash_prior_abstain"], 1 / 3)
        self.assertAlmostEqual(action_values[f"nash_prior_{COOPERATE}"], 1 / 3)
        self.assertAlmostEqual(action_values[f"nash_prior_{DECEIVE}"], 1 / 3)
        self.assertAlmostEqual(action_values[f"nash_prior_{ABSTAIN}"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
