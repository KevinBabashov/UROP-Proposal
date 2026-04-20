# Architecture Figure Index

These PNG files were generated from the project architecture diagrams.

Regenerate them with:

```bash
python3 -B trust_rl_system/generate_architecture_figures.py
```

## Files

- `architecture_01_high_level_system.png`: high-level project overview
- `architecture_02_base_game_layer.png`: base IPD game, actions, payoff, and trust updates
- `architecture_03_tournament_strategy_layer.png`: tournament runner and strategy families
- `architecture_04_mcts_uct_planning.png`: Monte Carlo tree search and upper confidence tree logic
- `architecture_05_graph_neural_network_layer.png`: GCN/GAT trust model layer
- `architecture_06_promissory_trust_game.png`: promise vs delivery trust game
- `architecture_07_pomdp_bayesian_trust_model.png`: POMDP hidden-state Bayesian trust model
- `architecture_08_cda_nash_model.png`: shared cooperate/deceive/abstain Nash model used by promissory and POMDP layers
- `architecture_09_promissory_pomdp_round.png`: one-round promissory POMDP sequence
