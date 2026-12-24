# Deep Reinforcement Learning Chess AI (Python & Native Rust)

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/Rust-2021-000000?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyO3](https://img.shields.io/badge/PyO3-Maturin%20FFI-orange)](https://pyo3.rs/)
[![Pygame](https://img.shields.io/badge/Pygame-GUI-green)](https://www.pygame.org/)

An end-to-end **Deep Reinforcement Learning (DRL) Chess Engine & Interactive Application** built with **PyTorch**, **Pygame**, and **Native Rust (PyO3)**. The project implements **AlphaZero (MCTS + Policy/Value Net)**, **PPO**, **A2C**, and **DQN**, featuring **128-board concurrent self-play**, **Stockfish Teacher/Coach knowledge distillation**, **Curriculum Learning**, and **Elo rating & tactical evaluation**.

---

## Showcase

| Play Mode (Human vs AI / AI vs AI) | Concurrent Self-Play Training |
|---|---|
| ![Play Mode](assets/showcase/image1.png) | ![Training Mode](assets/showcase/image2.png) |

---

## Key Features

- **Multiple RL Algorithms**:
  - **AlphaZero**: Policy/Value Residual CNN paired with Monte Carlo Tree Search (Python & Native Rust).
  - **PPO** (Proximal Policy Optimization), **A2C** (Advantage Actor-Critic), and **DQN** (Deep Q-Network).
- **High-Performance Native Rust Backend (`algorithms-rs`)**:
  - Offloads chess rules (`shakmaty`), board encoding, and batched MCTS to **Rust** via **PyO3** + **Maturin** with **Rayon** multithreading.
- **Concurrent Self-Play & Curriculum Learning**:
  - Trains across **128 parallel boards** simultaneously (`concurrent_mode/`) or single-board mode (`normal_mode/`).
  - Supports **Opening, Middlegame, and Endgame** curriculum stages.
- **Stockfish Teacher & Coach**:
  - Generates pre-training datasets from Stockfish evaluations and applies **reward shaping** during RL training.
- **Multi-Task Residual CNN Architecture (`56 × 8 × 8` → `20,480` actions)**:
  - Predicts **Policy**, **Value**, **Opponent Policy**, and **Game Phase** (Opening/Middlegame/Endgame).
- **Interactive GUI & Analytics**:
  - Human vs Human, Human vs AI, AI vs AI with Sampling/Greedy decoding and **Opponent-Aware Lookahead**.
  - Live **Elo Rating** tracking ($K = 32$, base `1200`), **Tactical Evaluation** (mate-in-one, free captures, endgame conversion), and automated **Matplotlib/Seaborn** training plots.

---

## System Architecture

```mermaid
flowchart TB
    UI["Pygame GUI<br/>(menu_scene.py, play_scene.py)"] --> Match["Match & Players<br/>(match.py, players.py)"]
    Match --> Agents["RL Agents<br/>(AlphaZero, PPO, A2C, DQN)"]
    Agents --> Net["PolicyValueNet (PyTorch)<br/>ResNet 56x8x8 -> 20,480 Actions"]
    Agents -->|FFI via PyO3| Rust["Native Rust MCTS<br/>(algorithms-rs: shakmaty + rayon)"]
    
    Train["Training Pipeline<br/>(normal_mode / concurrent_mode 128x)"] --> Agents
    Train --> Curr["Curriculum & Tactical Eval<br/>(curriculum.py, skill_eval.py)"]
    Train --> SF["Stockfish Teacher/Coach<br/>(Pre-training & Reward Shaping)"]
    Train --> Logs["Metrics, Elo & Plots<br/>(checkpoints.py, plot_logging/)"]
```

---

## Tech Stack

- **Languages**: Python 3.10+, Rust (Edition 2021)
- **Deep Learning & RL**: PyTorch (CUDA supported), NumPy, AlphaZero, PPO, A2C, DQN
- **Systems & FFI**: PyO3, Maturin, Rayon (Multithreading), `shakmaty`, `half` (FP16)
- **Chess & UI**: Pygame, `python-chess`, Stockfish
- **Data & Visualization**: Matplotlib, Pandas, Seaborn, `zstandard`, JSON/CSV

---

## Project Structure

```text
src/
├── main.py                 # Pygame entry point
├── menu_scene.py           # Mode & model configuration UI
├── play_scene.py           # Interactive gameplay & recording
├── match.py                # Match management
├── players.py              # Human, Random, and AI players
├── encoding.py             # 56x8x8 board tensor & 20,480 action mapping
├── model.py                # Multi-head Residual Policy/Value CNN
├── strategy.py             # Opponent modeling & lookahead
├── curriculum.py           # Opening / Middlegame / Endgame curriculum
├── skill_eval.py           # Tactical skill evaluation
├── checkpoints.py          # Checkpoint & metrics persistence
├── algorithms/             # AlphaZero, PPO, A2C, DQN implementations
├── algorithms-rs/          # Native Rust MCTS & chess rules (PyO3 + Rayon)
├── normal_mode/            # Single-game training loop
├── concurrent_mode/        # 128-board parallel training loop
├── plot_logging/           # Elo tracking, CSV/JSON logging & plotting
├── stockfish/              # Stockfish teacher, coach & reward shaping
├── pretraining/            # Pre-training pipeline & checkpoint export
└── tests/                  # Unit tests
```

---

## Quick Start

### 1. Local Setup (Python)

```powershell
# Clone the repository
git clone https://github.com/Pham-Minh-Duong/chess-rl-alphazero-rust.git
cd chess-rl-alphazero-rust

# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install pygame torch numpy matplotlib pandas seaborn python-chess zstandard
```

*(Optional)* Install PyTorch with CUDA for GPU acceleration, and download **Stockfish** if using Teacher/Coach features.

### 2. Build Native Rust MCTS (Optional)

```powershell
cd src\algorithms-rs
pip install maturin
maturin develop --release
cd ..\..
```

### 3. Run the Application

```powershell
python src\main.py
```

---

## Testing

Run Python unit tests and Rust tests:

```powershell
# Python unit tests
python -m pytest src\tests

# Rust unit tests
cd src\algorithms-rs
cargo test --no-default-features
```

---

## Deployment & Usage Notes

- **Checkpoints**: Saved per side (`white_<algo>.pt`, `black_<algo>.pt`) under `checkpoints/`.
- **Analytics**: Generate training and match Elo/loss/win-rate plots from JSON logs:
  ```powershell
  python src\plot_logging\record_plot.py
  ```
