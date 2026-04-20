# POMDP Trust Model

This module adds a partially observable Markov decision process layer to the
promissory trust game.

## Core Idea

The agent cannot directly observe whether its partner is honest, partially
cooperative, deceptive, cautious, or unwilling to participate. Those are hidden
states. The agent only observes behavior: what the partner promised, what the
partner delivered, and whether the partner abstained.

This turns trust into a belief state instead of a fixed score.

## POMDP Components

Hidden state:

```text
z_t in {honest, partial, deceptive, cautious_honest, nonparticipant}
```

Observation:

```text
o_t = observed PromiseMove(promise, delivery, participates)
```

Actions:

```text
a_t in {
    cooperate_0.25,
    cooperate_0.50,
    cooperate_1.00,
    deceive,
    abstain
}
```

Belief state:

```text
b_t(z) = P(z_t = z | observations so far)
```

Reward approximation used by the planning policy:

```text
U(action_level) =
    action_level * (benefit_multiplier * expected_delivery - cost_multiplier)
    - action_level * deception_penalty * P(deceptive)
```

Deception is represented as promising a stake while delivering zero. Its
one-step value is high only if the partner is expected to deliver, and it is
penalized by a reputation cost because the broken promise will be observed:

```text
U(deceive) =
    benefit_multiplier * expected_delivery
    - deception_reputation_penalty * promise_level * P(observed)
```

Abstention prevents immediate loss. The agent abstains when abstention has the
highest value under the current belief and strategic baseline.

`expected_delivery` is used for reward planning because payoff depends on what
the partner actually gives, not merely on the ratio between promise and
delivery.

## Nash Prior Inside The POMDP

The POMDP no longer treats the Nash equilibrium as a separate side analysis.
It imports the cooperate/deceive/abstain stage game and stores its symmetric
mixed equilibrium as an action prior:

```text
P(cooperate) = 1/3
P(deceive)   = 1/3
P(abstain)   = 1/3
```

The agent records these priors in `last_action_values` and
`posterior_summary`. A small `nash_regularization` term adds the equilibrium
baseline to action values. Because the default equilibrium is uniform, it does
not force one behavior to dominate. Instead, it makes the three high-level
actions part of the same decision calculation, while the Bayesian posterior
decides which action is best in the current trust state.

## Bayesian Update

The belief update has two steps.

First, a Markov prediction step allows opponent type to persist while still
leaving room for behavioral drift:

```text
predicted(z) = persistence * b_{t-1}(z) + (1 - persistence) * prior(z)
```

Then the agent applies Bayes rule:

```text
b_t(z) = P(o_t | z) * predicted(z) / sum_z P(o_t | z) * predicted(z)
```

The likelihood term `P(o_t | z)` is computed from Gaussian likelihoods over the
observed promise level and fulfillment ratio:

```text
fulfillment = delivery / promise
```

If the partner abstains, the model treats that as an observation of
nonparticipation rather than a broken promise.

## Why Abstention Adds Depth

Binary IPD forces every round into cooperate or defect. Adding abstention gives
the subject a third kind of decision:

- cooperate when the posterior favors honest or partially honest types
- deceive when the agent is allowed to exploit and the expected benefit
  outweighs reputational cost
- reduce exposure or stop participating when the posterior favors deception
- avoid updating from fulfillment when no exchange occurs, while still learning
  that the partner may be a nonparticipant

This is useful for both trust research and POMDP modeling because it separates
punishment from risk management. The agent is not merely retaliating. It is
choosing whether the expected value of another interaction justifies exposure.

## Files

- `pomdp_trust_model.py`: hidden states, Bayesian filter, POMDP trust agent, demo
- `promissory_trust_game.py`: promise-delivery game and abstention-aware updates
- `tests/test_pomdp_trust_model.py`: tests for inference and abstention behavior
