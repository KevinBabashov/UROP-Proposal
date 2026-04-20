# Paper Figure Captions

Regenerate these figures with:

```bash
python3 -B trust_rl_system/generate_paper_visualizations.py
```

Use the PDF versions for a paper when possible. Use the PNG versions for quick
insertion into slides, drafts, or documents that do not handle PDF figures well.

## Figure 1. Bayesian belief updates over hidden opponent type

Posterior probabilities from the POMDP trust agent across repeated promissory
exchanges. The hidden state is not directly observed; the agent infers it from
promises, deliveries, and abstentions.

## Figure 2. Trust-building exploitation produces posterior shift and abstention

The actor initially delivers on promises, increasing participation, then
withholds the promised reward. The POMDP trust agent updates toward a deceptive
latent type and shifts from participation to abstention.

## Figure 3. Outcome comparison across trust policies and opponent types

Mean subject payoff over 25 rounds and 50 seeds. Error bars show standard error
across seeds. The POMDP agent is compared against a simple threshold-based
skeptical trust agent and a proportional trust agent.

## Figure 4. POMDP trust links deception belief to abstention

Final posterior deception probability, expected fulfillment, and abstention
rate by opponent policy. Deceptive policies produce high posterior deception and
higher abstention.

## Figure 5. Mean final posterior over hidden opponent type

Heatmap of final posterior probabilities after each opponent policy. Rows are
observed policies and columns are latent POMDP states.

## Figure 6. Shared cooperate, deceive, and abstain Nash baseline

The normal-form stage game uses a cyclic payoff structure: deception exploits
cooperation, abstention protects against deception, and cooperation beats
abstention when interaction would have created surplus. The symmetric mixed
Nash equilibrium assigns probability 1/3 to each action, making all three
actions equally viable. The promissory model records these C/D/A labels and
Nash-stage payoffs per round; the POMDP model uses the equilibrium as an
action prior while updating trust beliefs.
