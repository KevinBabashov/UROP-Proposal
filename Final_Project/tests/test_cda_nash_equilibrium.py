import unittest

import numpy as np

from trust_rl_system.cda_nash_equilibrium import (
    ABSTAIN,
    ACTIONS,
    COOPERATE,
    DECEIVE,
    analyze_cda_nash,
    best_response_witnesses,
    cyclic_cda_payoff_matrix,
    expected_payoffs_against,
    find_full_support_symmetric_equilibrium,
    is_symmetric_nash_equilibrium,
    pure_dominated_actions,
)


class CDANashEquilibriumTests(unittest.TestCase):
    def test_default_equilibrium_mixes_all_actions_equally(self):
        matrix = cyclic_cda_payoff_matrix()
        equilibrium = find_full_support_symmetric_equilibrium(matrix)

        np.testing.assert_allclose(equilibrium, np.array([1 / 3, 1 / 3, 1 / 3]))

    def test_all_actions_have_equal_expected_payoff_at_equilibrium(self):
        matrix = cyclic_cda_payoff_matrix()
        equilibrium = find_full_support_symmetric_equilibrium(matrix)
        payoffs = expected_payoffs_against(equilibrium, matrix)

        np.testing.assert_allclose(payoffs, np.ones(3))

    def test_uniform_mixture_is_symmetric_nash_equilibrium(self):
        matrix = cyclic_cda_payoff_matrix()

        self.assertTrue(is_symmetric_nash_equilibrium([1 / 3, 1 / 3, 1 / 3], matrix))

    def test_no_pure_action_is_dominated(self):
        matrix = cyclic_cda_payoff_matrix()

        self.assertEqual(pure_dominated_actions(matrix), ())

    def test_each_action_has_a_strict_best_response_witness(self):
        matrix = cyclic_cda_payoff_matrix()
        witnesses = best_response_witnesses(matrix)

        self.assertEqual(witnesses[COOPERATE], ABSTAIN)
        self.assertEqual(witnesses[DECEIVE], COOPERATE)
        self.assertEqual(witnesses[ABSTAIN], DECEIVE)

    def test_analysis_rows_include_equilibrium_and_payoffs(self):
        analysis = analyze_cda_nash()
        rows = analysis.as_rows()

        self.assertEqual([row["action"] for row in rows], list(ACTIONS))
        for row in rows:
            self.assertAlmostEqual(row["equilibrium_probability"], 1 / 3)
            self.assertAlmostEqual(row["equilibrium_expected_payoff"], 1.0)


if __name__ == "__main__":
    unittest.main()
