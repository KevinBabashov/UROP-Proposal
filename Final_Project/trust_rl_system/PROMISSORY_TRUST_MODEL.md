# Promissory Trust Game

This extension generalizes the iterated prisoner's dilemma from binary
cooperate/defect choices into a promise-delivery exchange.

## Behavioral Domain

The domain is any repeated interaction where one agent can induce another agent
to cooperate by promising a reward, then choose how much of that promised reward
to actually deliver. The model is not tied to stock trading. Stock advice,
shared investments, peer-to-peer lending, favors, recommendations, and informal
bargains all fit the same structure.

The smallest unit of behavior is one promissory exchange:

1. Agent A chooses how much to promise and how much to actually deliver.
2. Agent B does the same, or abstains from the exchange.
3. Payoffs are computed from actual delivery.
4. Trust is updated from the gap between promise and delivery.

## Subject View

The subject sees a partner's promise, reputation, and recent behavior. In a
text forum version, this would be a post or recommendation. In the general
model, it is simply a signal that says: "If you cooperate, I will return value."

The subject must transform that signal into an action by estimating:

- whether the partner is likely to fulfill the promise
- how much reward is available if the promise is fulfilled
- how much can be lost if the promise is false
- whether abstention is safer than participating

## Actions

Each participating move has two continuous components:

- `promise`: the advertised reward or cooperation level, from 0.0 to 1.0
- `delivery`: the actual reward or cooperation level, from 0.0 to 1.0

Examples:

- honest cooperation: `promise=1.0`, `delivery=1.0`
- partial cooperation: `promise=1.0`, `delivery=0.35`
- full deception: `promise=1.0`, `delivery=0.0`
- transparent selfishness: `promise=0.0`, `delivery=0.0`
- abstention: exit the exchange, yielding zero payoff and no new fulfillment evidence

## C/D/A Nash Overlay

The promissory model now includes the cooperate/deceive/abstain Nash action
space directly. Each continuous `PromiseMove` is classified into a high-level
C/D/A action:

- `cooperate`: participates and delivers enough to fulfill the promise
- `deceive`: participates but withholds delivery or breaks the promise
- `abstain`: does not participate in the exchange

This means the model has both levels at once:

- the psychological/trust level: how much was promised, how much was delivered,
  and how trust changes
- the game-theory level: whether the move counts as cooperate, deceive, or
  abstain in the Nash stage game

Every `RoundRecord` now stores:

- `cda_action_a`
- `cda_action_b`
- `cda_nash_payoff_a`
- `cda_nash_payoff_b`

The Nash payoff is an additional analysis score. It does not replace the
promise-delivery payoff. This lets the paper say that a round had a real
reward outcome and also a strategic C/D/A interpretation.

## Payoff

Payoff depends on what was actually delivered, not on what was promised:

```text
payoff_a = benefit_multiplier * delivery_from_b - cost_multiplier * delivery_by_a
payoff_b = benefit_multiplier * delivery_from_a - cost_multiplier * delivery_by_b
```

This preserves the dilemma. Withholding delivery can create a short-term payoff
advantage, but broken promises damage future trust.

## Trust Update

The observer computes a fulfillment ratio:

```text
fulfillment = delivery / promise
```

When promise is zero and delivery is zero, the observation is neutral rather
than deceptive. Trust is updated toward the fulfillment signal:

```text
trust_next = (1 - alpha) * trust_prior + alpha * fulfillment
```

Large promises are treated as stronger evidence than weak or silent promises.
This means a highly confident false promise damages trust more sharply than a
small or ambiguous signal.

## Relation To The Original IPD

The old IPD action `C` is equivalent to an honest high promise and high
delivery. The old action `D` can now be represented in two different ways:

- transparent refusal: low promise, low delivery
- deception: high promise, low delivery

That distinction is the main addition. The model can now ask whether an agent
is selfish but honest, selfish and deceptive, partially cooperative, or fully
cooperative.

## POMDP Extension

`pomdp_trust_model.py` adds a CSCI-style partially observable Markov decision
process layer. The opponent's true type is hidden, and the subject maintains a
Bayesian belief distribution over latent types such as honest, partial,
deceptive, cautious honest, and nonparticipant.

The subject observes promises, deliveries, and abstentions, then updates its
posterior belief with Bayes rule. Its next action is chosen from the integrated
C/D/A action space: cooperate at a chosen stake level, deceive by promising
more than it delivers, or abstain. The Nash equilibrium provides the baseline
that keeps all three high-level actions strategically live; the Bayesian belief
then moves the decision boundary based on observed trust evidence.

See `POMDP_TRUST_MODEL.md` for the formal mapping.
