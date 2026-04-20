# Project Architecture

The original all-in-one diagram was too dense to read comfortably, so this file
breaks the system into smaller Mermaid diagrams. These should render much larger
in Markdown viewers that support Mermaid.

For the easiest viewing, open the zoomable HTML version:

`paper_figures/project_architecture_viewer.html`

## 1. High-Level System

```mermaid
flowchart LR
    A["Trust-Aware IPD Project"] --> B["Base Game"]
    A --> C["Planning"]
    A --> D["Learning"]
    A --> E["Trust Extensions"]
    A --> F["Paper Outputs"]

    B --> B1["Classic IPD agents"]
    B --> B2["Tournament runner"]

    C --> C1["MCTS"]
    C --> C2["UCT"]

    D --> D1["GCN / GAT trust models"]
    D --> D2["GNN-assisted rollout values"]

    E --> E1["Promissory trust game"]
    E --> E2["POMDP Bayesian trust agent"]
    E --> E3["C/D/A Nash equilibrium"]
    E3 --> E1
    E3 --> E2

    F --> F1["Figures"]
    F --> F2["CSV summaries"]
    F --> F3["Captions"]
```

## 2. Base Game Layer

```mermaid
flowchart TD
    A["GameSetup.py"] --> B["Agent"]
    A --> C["Action Symbols"]
    A --> D["Payoff Matrix"]

    C --> C1["C = cooperate"]
    C --> C2["D = defect / deceive"]
    C --> C3["A = abstain"]

    B --> B1["history"]
    B --> B2["opponent_history"]
    B --> B3["wealth"]
    B --> B4["trust dictionary"]

    B --> E["Trust Update Model"]
    E --> E1["Personal trust"]
    E --> E2["Beta / TRAVOS-like"]
    E --> E3["Bayesian type"]
    E --> E4["Adversarial inversion"]

    D --> D1["C,C gives mutual reward"]
    D --> D2["D exploits C"]
    D --> D3["D,D gives mutual penalty"]
    D --> D4["A exits round with zero payoff"]
```

## 3. Tournament And Strategy Layer

```mermaid
flowchart TD
    A["tournament_runner.py / GamesPlaying.py"] --> B["Build trust agents"]
    A --> C["Load strategy opponents"]
    A --> D["Run repeated matches"]

    C --> C1["deterministic_strategies.py"]
    C --> C2["stochastic_strategies.py"]
    C --> C3["probing_strategies.py"]
    C --> C4["deceptive_strategies.py"]
    C --> C5["evolutionary_strategies.py"]
    C --> C6["group_aware_strategies.py"]

    D --> D1["Each round: both agents choose action"]
    D1 --> D2["Compute payoff"]
    D2 --> D3["Append histories"]
    D3 --> D4["Update trust"]

    D --> E["Outputs"]
    E --> E1["metrics_summary.csv"]
    E --> E2["welch_tests.csv"]
    E --> E3["heatmaps"]
    E --> E4["score summaries"]
```

## 4. Planning Layer: MCTS And UCT

```mermaid
flowchart TD
    A["Monte_Carlo.py"] --> B["MCTS"]
    B --> C["Root state"]
    C --> D["Selection"]
    D --> E["Expansion"]
    E --> F["Rollout"]
    F --> G["Backpropagation"]
    G --> H["Choose most visited child"]

    D --> D1["UCT score"]
    D1 --> D2["Average reward"]
    D1 --> D3["Exploration bonus"]

    I["Upper_Confidence_Tree.py"] --> I1["Standalone UCTNode"]
    I1 --> I2["visits"]
    I1 --> I3["total_reward"]
    I1 --> I4["best_child"]

    B --> J["MCTSWithLearningModel"]
    J --> K["Uses GNN prediction during rollout"]
```

## 5. Graph Neural Network Layer

```mermaid
flowchart TD
    A["Graph Learning Layer"] --> B["Graph_Neural_Network.py"]
    A --> C["GAT.py"]
    A --> D["train_rl_gnn.py"]

    B --> B1["GCNConv"]
    B1 --> B2["Node features"]
    B1 --> B3["Edges between agents"]
    B3 --> B4["Trust/value prediction"]

    C --> C1["GATConv"]
    C1 --> C2["Attention over neighbors"]
    C2 --> C3["Trust/value prediction"]

    D --> D1["Training scaffold"]
    D1 --> D2["Currently uses dummy graph data"]
    D2 --> D3["Saves trust_gnn.pth"]

    B4 --> E["MCTSWithLearningModel"]
    C3 --> E
    E --> E1["GNN prediction used as rollout value"]
```

## 6. Promissory Trust Game

```mermaid
flowchart TD
    A["promissory_trust_game.py"] --> B["PromiseMove"]
    B --> B1["promise"]
    B --> B2["delivery"]
    B --> B3["participates"]
    B --> B4["C/D/A action label"]

    B1 --> C["Deception gap"]
    B2 --> C
    C --> C1["promise - delivery"]

    A --> D["PromissoryAgent"]
    D --> D1["history of own moves"]
    D --> D2["history of opponent moves"]
    D --> D3["trust per opponent"]

    A --> E["PromissoryDilemma"]
    E --> E1["Payoff uses actual delivery"]
    E --> E2["Trust update uses fulfillment"]
    E --> E3["Abstention gives zero payoff"]
    E --> E4["RoundRecord stores C/D/A Nash payoff"]

    N["cda_nash_equilibrium.py"] --> N1["Classify moves as cooperate / deceive / abstain"]
    N --> N2["Cyclic Nash payoff matrix"]
    N1 --> B4
    N2 --> E4

    F["Example actions"] --> F1["Honest: promise 1, deliver 1"]
    F --> F2["Partial deception: promise 1, deliver 0.35"]
    F --> F3["Full deception: promise 1, deliver 0"]
    F --> F4["Abstain: participates = false"]
```

## 7. POMDP Bayesian Trust Model

```mermaid
flowchart TD
    A["pomdp_trust_model.py"] --> B["Hidden Trust State"]
    B --> B1["honest"]
    B --> B2["partial"]
    B --> B3["deceptive"]
    B --> B4["cautious_honest"]
    B --> B5["nonparticipant"]

    A --> C["Observation"]
    C --> C1["promise"]
    C --> C2["delivery"]
    C --> C3["abstention"]

    A --> D["BayesianTrustBelief"]
    D --> D1["Prior"]
    D1 --> D2["Prediction step"]
    D2 --> D3["Likelihood of observation"]
    D3 --> D4["Posterior"]

    A --> E["POMDPTrustAgent"]
    E --> E1["Estimate expected delivery"]
    E --> E2["Estimate deception risk"]
    E --> E3["Evaluate cooperate / deceive / abstain"]
    E3 --> E4["Decision boundary"]

    N["C/D/A Nash equilibrium"] --> N1["Action prior: 1/3 each"]
    N --> N2["No dominated pure action"]
    N1 --> E3
    N2 --> E3
```

## 8. Shared Cooperate / Deceive / Abstain Nash Model

```mermaid
flowchart TD
    A["cda_nash_equilibrium.py"] --> B["Normal-form stage game"]
    B --> C["Actions"]
    C --> C1["cooperate"]
    C --> C2["deceive"]
    C --> C3["abstain"]

    B --> D["Cyclic payoffs"]
    D --> D1["Deceive beats cooperate"]
    D --> D2["Abstain beats deceive"]
    D --> D3["Cooperate beats abstain"]

    B --> E["Symmetric mixed Nash equilibrium"]
    E --> E1["P(cooperate) = 1/3"]
    E --> E2["P(deceive) = 1/3"]
    E --> E3["P(abstain) = 1/3"]

    B --> F["No dominated pure action"]
    F --> F1["Each action is best response to something"]

    A --> G["Used by promissory_trust_game.py"]
    A --> H["Used by pomdp_trust_model.py"]
    G --> G1["Round C/D/A labels and Nash-stage payoffs"]
    H --> H1["POMDP action priors and baseline values"]
```

## 9. One Round In The Promissory POMDP Model

```mermaid
sequenceDiagram
    participant Subject
    participant Actor
    participant Belief as Bayesian Trust Belief
    participant Payoff as Payoff System

    Subject->>Belief: Current posterior over opponent type
    Belief-->>Subject: Expected delivery and deception risk
    Subject->>Subject: Evaluate cooperate / deceive / abstain
    Actor->>Subject: Promise amount
    Actor->>Subject: Delivery amount
    Payoff->>Subject: Reward based on actual delivery
    Payoff->>Actor: Reward based on subject delivery
    Subject->>Belief: Update from promise / delivery / abstention
    Belief-->>Subject: New posterior and trust estimate
```
