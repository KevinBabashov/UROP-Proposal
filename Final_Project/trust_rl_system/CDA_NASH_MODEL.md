# Cooperate / Deceive / Abstain Nash Model

This module defines a small normal-form game for the three high-level actions:

- cooperate
- deceive
- abstain

It is now incorporated into both trust extensions:

- `promissory_trust_game.py` classifies each graded promise-delivery move as
  cooperate, deceive, or abstain and stores the corresponding Nash-stage payoff
  in each round record.
- `pomdp_trust_model.py` uses the symmetric mixed equilibrium as an action
  prior/baseline while it evaluates cooperate, deceive, and abstain under a
  Bayesian belief state.

## Why A New Stage Game Is Needed

The original prisoner's dilemma makes defection/deception strongly attractive
in a one-shot setting. Abstention can also dominate if it always prevents loss.
That is useful for some trust simulations, but it is not useful if the goal is
to study a setting where cooperation, deception, and abstention are all
strategically live options.

To avoid dominance, this model uses a cyclic payoff structure:

```text
deceive beats cooperate
abstain beats deceive
cooperate beats abstain
```

The interpretation is:

- deception exploits an exposed cooperator
- abstention avoids being exploited by deception
- cooperation beats abstention when interaction would have created surplus

## Payoff Matrix

Rows are the focal agent's action. Columns are the opponent's action.

```text
              opponent
              C    D    A
agent C       1    0    2
agent D       2    1    0
agent A       0    2    1
```

The opponent's payoff is the transpose of this matrix, making the game
symmetric.

## Nash Equilibrium

The symmetric mixed Nash equilibrium is:

```text
P(cooperate) = 1/3
P(deceive)   = 1/3
P(abstain)   = 1/3
```

At this equilibrium, every action has the same expected payoff:

```text
E[cooperate] = E[deceive] = E[abstain] = 1
```

That is what makes each action equally viable to the agent.

## No Dominated Action

No pure action dominates another pure action. More strongly, each action is a
strict best response to some possible opponent action:

- cooperate is the best response to abstain
- deceive is the best response to cooperate
- abstain is the best response to deceive

This best-response witness property means none of the three actions can be
discarded as strategically irrelevant.

## Intended Use

Use this model as the game-theory lens inside the promissory and POMDP
extensions. It is not intended to replace the promise-delivery payoff, the
Bayesian belief update, or the iterated prisoner's dilemma benchmark. Those
models answer different questions. This model answers one narrow question:

Can cooperation, deception, and abstention be represented in a game where all
three actions remain viable at equilibrium?

In this construction, yes.

The incorporated version lets the paper connect that answer back to actual
simulated behavior: a move can have a promise amount, a delivered amount, a
trust update, and a Nash C/D/A interpretation all in the same round.
