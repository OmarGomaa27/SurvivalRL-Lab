# SurvivalRL-Lab

SurvivalRL-Lab is a Gymnasium-compatible reinforcement learning benchmark environment built from a custom roguelike survival game. The project is designed to support experimentation with reinforcement learning agents in a partially observable grid-world environment with enemy pressure, resource collection, weapon progression, sparse rewards, and a delayed boss objective.

The environment is inspired by survival roguelikes such as *Vampire Survivors*, but is structured as an RL research and engineering platform rather than only a playable game. Agents must learn to survive escalating enemy waves, collect gems, level up, use weapon upgrades effectively, and eventually defeat a boss under limited visibility and long-horizon reward conditions.

## Project Goals

The goal of SurvivalRL-Lab is to create a reusable reinforcement learning environment for training, benchmarking, and comparing different agent strategies.

The project focuses on the following engineering goals:

1. Provide a standard Gymnasium environment interface for the custom survival game.
2. Support headless simulation for fast reinforcement learning training.
3. Define clear observation and action spaces for RL agents.
4. Establish baseline performance using random and heuristic agents.
5. Train and evaluate modern reinforcement learning algorithms such as PPO and DQN.
6. Compare classical tabular Q-learning against deep reinforcement learning methods.
7. Track evaluation metrics such as survival time, win rate, reward, XP, kills, wave progression, and boss defeats.
8. Produce reproducible experiments with documented results, plots, and trained-agent demonstrations.

## Environment Overview

SurvivalRL-Lab represents the game as a 20×20 grid environment. The player-controlled agent moves through the map while avoiding enemies, collecting gems, and progressing through waves.

The environment includes:

* Grid-based movement
* Static walls and walkable tiles
* Fog-of-war / limited visibility
* Enemy spawning and pursuit behavior
* Gem collection and XP progression
* Level-up events
* Weapon upgrades
* Multiple weapon types
* Boss spawning
* Episode termination through death, survival limit, or boss defeat
* Reward shaping for survival, exploration, collection, combat, and objective completion

## Game Mechanics

### Agent

The agent occupies one tile on the grid and has a health value. It can move in one of four cardinal directions or stay in place. Movement is constrained by the map boundaries and wall tiles.

### Enemies

Enemies spawn on walkable tiles and move toward the agent using greedy pursuit behavior. Contact with enemies damages the agent. Enemy waves escalate over time, increasing pressure as the episode progresses.

### Gems and XP

Enemies can drop gems when defeated. The agent collects gems by moving onto their tile. Gems increase XP, and XP milestones trigger level-up events.

### Weapons

The environment includes multiple weapon types with distinct behavior:

* Magic Wand: targets enemies within range
* Axe: launches arcing projectiles
* Whip: attacks in the facing direction
* Spell Books: orbit around the agent and damage nearby enemies

Weapons scale through upgrade levels, modifying attributes such as damage, range, cooldown, projectiles, bursts, or orbit count.

### Boss Objective

A boss spawns later in the episode. Defeating the boss is treated as the primary win condition. This creates a delayed reward structure where the agent must balance short-term survival with long-term objective completion.

## Reinforcement Learning Interface

The environment exposes a standard Gymnasium API:

```python
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)
```

This interface allows the environment to be used with standard reinforcement learning libraries such as Stable-Baselines3.

## Action Space

The initial action space is movement-only:

| Action | Meaning    |
| -----: | ---------- |
|      0 | Stay       |
|      1 | Move Up    |
|      2 | Move Down  |
|      3 | Move Left  |
|      4 | Move Right |

Weapon-selection and level-up decisions are intentionally excluded from the first environment version to keep the initial training task focused and measurable. Future versions may expose weapon choices through a separate decision module or a multi-action policy design.

## Observation Space

The initial environment uses a compact vector observation designed for MLP-based RL policies.

The observation includes normalized values for:

* Agent x-position
* Agent y-position
* Agent HP
* Nearest enemy relative x-distance
* Nearest enemy relative y-distance
* Nearest enemy Manhattan distance
* Nearest gem relative x-distance
* Nearest gem relative y-distance
* Nearest gem Manhattan distance
* Current wave
* Current kills
* Current XP
* Current XP level
* Episode progress

This vector observation provides a stable first training target before introducing higher-dimensional grid-based observations.

Future versions may add a multi-channel grid observation suitable for CNN policies. Potential channels include walls, revealed tiles, enemies, gems, player position, boss position, and projectiles.

## Reward Design

The reward function is designed to encourage useful intermediate behaviors while preserving the long-term boss objective.

Positive rewards may include:

* Surviving each tick
* Revealing new tiles
* Moving closer to nearby gems
* Collecting gems
* Leveling up
* Defeating enemies
* Defeating the boss
* Surviving to the episode limit

Negative rewards may include:

* Moving away from nearby gems
* Taking damage
* Remaining near enemies while at low HP
* Dying early

The reward structure is intentionally shaped because the environment contains sparse and delayed objectives. Without intermediate rewards, agents may struggle to discover useful survival and progression behaviors.

## Project Architecture

```text
SurvivalRL-Lab/
  game/
    agent.py
    config.py
    enemy.py
    gems.py
    level_up.py
    simulation.py
    stats.py
    weapon_handlers.py
    weapons.py

  survivalrl/
    envs/
      survival_env.py

  scripts/
    smoke_test_env.py
    check_env.py

  pyproject.toml
  requirements.txt
  README.md
```

### `game/`

Contains the core game logic and simulation mechanics. This layer defines the agent, enemies, map, weapons, gems, XP progression, combat behavior, reward calculation, and episode updates.

### `survivalrl/`

Contains the reinforcement learning interface and environment wrappers. This layer adapts the game simulation into a standard Gymnasium environment.

### `scripts/`

Contains runnable project scripts for validation, evaluation, training, and future experiment workflows.

## Roadmap

### Phase 1: Environment Standardization

Convert the custom game simulation into a Gymnasium-compatible reinforcement learning environment.

Key tasks:

* Implement `SurvivalEnv`
* Define the action space
* Define the observation space
* Connect environment actions to game movement
* Connect the simulation reward to the Gymnasium step output
* Return useful episode metadata through the `info` dictionary
* Support headless execution without requiring the Pygame rendering loop

Validation criteria:

* Environment can reset successfully
* Environment can step through random actions
* Environment returns valid observations, rewards, done flags, and info dictionaries
* Gymnasium environment checker passes

### Phase 2: Baseline Evaluation

Establish baseline performance before training deep reinforcement learning agents.

Key tasks:

* Implement a random-agent evaluator
* Run multiple random-policy episodes
* Record baseline metrics
* Implement a simple heuristic agent
* Compare heuristic performance against random performance
* Save evaluation results to CSV

Target metrics:

* Win rate
* Average survival ticks
* Average episode reward
* Average XP collected
* Average kills
* Average wave reached
* Boss win count
* Average final HP
* Episode termination reason

### Phase 3: Heuristic Agent Design

Create a deterministic rule-based agent to provide a stronger non-learning baseline.

Potential heuristic behavior:

* Move away from nearby enemies when HP is low
* Move toward visible gems when enemy pressure is manageable
* Avoid walls and trapped positions
* Prefer safer movement when enemies are close
* Explore when no immediate gem or enemy signal is available

Purpose:

The heuristic agent provides a meaningful comparison point for trained RL policies. A learned agent should eventually outperform both random behavior and simple hand-coded survival logic.

### Phase 4: PPO Training Baseline

Train a modern policy-gradient reinforcement learning agent using Stable-Baselines3 PPO.

Key tasks:

* Add a PPO training script
* Use the vector observation space with `MlpPolicy`
* Train the agent over a configurable number of timesteps
* Save trained model checkpoints
* Evaluate trained PPO models across multiple episodes
* Compare PPO against random and heuristic baselines

Target outputs:

* Trained PPO model
* Evaluation metrics
* Reward curves
* Survival-time comparison
* Win-rate comparison
* Failure analysis

### Phase 5: Experiment Tracking

Add structured experiment tracking for reproducibility and comparison.

Key tasks:

* Log training metrics
* Save evaluation results
* Track hyperparameters
* Store model checkpoints
* Add optional Weights & Biases integration
* Generate plots from experiment outputs

Tracked values may include:

* Episode reward
* Episode length
* Win rate
* Boss wins
* XP collected
* Kills
* Wave reached
* Policy loss
* Value loss
* Entropy
* Training timesteps
* Evaluation performance

### Phase 6: Tabular Q-Learning Integration

Integrate the existing tabular Q-learning agent as a formal benchmark within the new environment.

Key tasks:

* Adapt the original Q-learning agent to the Gymnasium environment
* Reuse or reconstruct the tabular state representation
* Evaluate the Q-learning policy under the same metrics as the other agents
* Compare Q-learning against random, heuristic, and PPO agents

Purpose:

This phase allows the project to compare classical reinforcement learning against deep reinforcement learning in the same custom environment.

### Phase 7: Expanded Observation Design

Add a grid-based observation mode for agents that can process spatial information directly.

Potential observation channels:

* Wall layout
* Revealed tiles
* Agent position
* Enemy positions
* Gem positions
* Boss position
* Projectiles or weapon effects
* HP or danger indicators

Purpose:

The vector observation provides a simple first training setup. A grid observation allows future CNN-based policies to learn from spatial structure more directly.

### Phase 8: DQN or CNN-Based Agent

Train a deep Q-network or CNN-based policy using the expanded observation design.

Key tasks:

* Implement grid observation mode
* Configure a CNN-compatible policy
* Train DQN or PPO with CNN features
* Compare results against vector-based PPO
* Analyze whether spatial observations improve agent behavior

Purpose:

This phase tests whether richer observations improve performance in a partially observable survival environment.

### Phase 9: Rendering and Demonstration

Add or restore rendering support for trained-agent demonstrations.

Key tasks:

* Implement optional `render()` support
* Create a script to watch trained agents play
* Generate gameplay videos or GIFs
* Show comparisons between random, heuristic, and trained agents

Purpose:

Visual demonstrations make the project easier to understand and more useful for portfolio presentation.

### Phase 10: Documentation and Results Report

Produce final documentation that presents the project as a complete RL benchmark.

Key documentation sections:

* Environment overview
* Game mechanics
* Observation space
* Action space
* Reward design
* Agent baselines
* Training setup
* Evaluation metrics
* Results table
* Training curves
* Demo media
* Limitations
* Future work

## Evaluation Plan

Agents should be evaluated across a fixed number of episodes using identical environment settings.

Each evaluation should report:

| Metric                 | Description                                       |
| ---------------------- | ------------------------------------------------- |
| Win Rate               | Percentage of episodes where the boss is defeated |
| Average Survival Ticks | Mean number of ticks survived per episode         |
| Average Reward         | Mean cumulative reward per episode                |
| Average XP             | Mean XP collected per episode                     |
| Average Kills          | Mean enemies defeated per episode                 |
| Average Wave           | Mean final wave reached                           |
| Boss Wins              | Number of boss defeats                            |
| Average Final HP       | Mean HP at episode end                            |
| Termination Reason     | Death, timeout, or boss win                       |

This makes agent performance comparable across random policies, heuristic policies, tabular Q-learning, PPO, and future deep RL methods.

## Expected Agent Comparison

The project is designed to compare increasingly capable agents:

1. Random Agent
   A baseline that samples actions uniformly from the action space.

2. Heuristic Agent
   A rule-based agent that uses simple survival and collection logic.

3. Tabular Q-Learning Agent
   A classical reinforcement learning agent using a hand-designed state abstraction.

4. PPO Agent
   A deep reinforcement learning policy trained with Stable-Baselines3.

5. Future DQN / CNN Agent
   A spatial deep RL agent trained using grid-based observations.

## Technical Significance

SurvivalRL-Lab is designed to demonstrate practical reinforcement learning engineering skills:

* Custom environment design
* Gymnasium API implementation
* Headless simulation
* Reward shaping
* Partial observability
* Long-horizon objectives
* Baseline comparison
* Deep RL training
* Experiment tracking
* Reproducible evaluation
* Model demonstration

The project is intended to show not only that agents can be trained, but that their performance can be measured, compared, and explained through structured experiments.

## Future Work

Potential future extensions include:

* Multi-action policy design for movement and weapon upgrades
* Separate weapon-selection agent
* Curriculum learning across easier and harder map configurations
* Procedurally generated maps
* Difficulty scaling
* Additional enemy types
* Additional weapons and defensive mechanics
* CNN-based spatial observation policies
* Vectorized environments for faster training
* Hyperparameter sweeps
* WandB experiment dashboards
* Human-play baseline comparison
* Demo deployment through Hugging Face Spaces
