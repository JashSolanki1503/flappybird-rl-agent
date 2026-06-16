# 🐦 Flappy Bird AI using Deep Q-Network (DQN)

Train an autonomous Flappy Bird agent using **Deep Reinforcement Learning** and the **Deep Q-Network (DQN)** algorithm.

The agent learns to navigate through pipes by interacting with the environment, collecting rewards, and improving its policy over time through experience replay and target network synchronization.

---

## 🎯 Project Overview

This project implements a Deep Q-Network (DQN) agent from scratch using:

- PyTorch
- Gymnasium
- Flappy Bird Gymnasium Environment
- Experience Replay Memory
- Target Network Synchronization
- Epsilon-Greedy Exploration Strategy

The objective of the agent is simple:

> Survive as long as possible while successfully passing through incoming pipes.

---

## 🧠 Reinforcement Learning Formulation

### Agent
The Flappy Bird AI

### Environment
Flappy Bird Gymnasium Environment

### State Space

The environment returns a numerical observation vector describing:

- Bird position
- Bird velocity
- Distance to pipes
- Pipe heights
- Other game-related features

State Dimension:

```python
12
```

### Action Space

The agent can perform two actions:

| Action | Meaning |
|----------|----------|
| 0 | Do Nothing |
| 1 | Flap |

---

## 🏆 Reward Structure

The environment provides rewards based on survival:

- Positive reward for surviving
- Additional reward for successfully passing pipes
- Episode terminates when collision occurs

The goal is to maximize cumulative reward.

---

# 🏗️ Deep Q-Network Architecture

The Q-Network predicts Q-values for every possible action.

```text
Input Layer (12 Features)
          │
          ▼
Dense Layer (256 Neurons)
          │
        ReLU
          │
          ▼
Output Layer (2 Actions)
```

Implemented in:

```text
dqn.py
```

```python
Input: State Vector
Output: Q(s,a) for all actions
```

---

# 🔄 Experience Replay

The agent stores experiences in a replay buffer.

Each experience consists of:

```text
(State,
 Action,
 Next State,
 Reward,
 Done)
```

Replay memory is implemented using:

```python
collections.deque
```

Benefits:

- Breaks correlation between samples
- Stabilizes training
- Improves convergence

Implemented in:

```text
experience_replay.py
```

---

# 🎯 Epsilon-Greedy Exploration

To balance exploration and exploitation:

### Exploration

Random action:

```python
env.action_space.sample()
```

### Exploitation

Best action predicted by DQN:

```python
policy_dqn(state).argmax()
```

Exploration probability:

```yaml
epsilon_init: 1
epsilon_min: 0.05
epsilon_decay: 0.99995
```

---

# 🧠 Target Network

Training directly against a constantly changing network causes instability.

To solve this:

- Policy Network learns continuously
- Target Network updates periodically

```python
target_dqn.load_state_dict(
    policy_dqn.state_dict()
)
```

Benefits:

- More stable learning
- Reduced oscillations
- Improved convergence

---

# 📚 Bellman Equation

The DQN learns using the Bellman Optimality Principle:

Q-value target:

```text
Target =
Reward +
γ × max(Q(next_state))
```

Implemented as:

```python
target_q = rewards + (
    1 - terminations
) * gamma * target_dqn(next_states).max(dim=1)[0]
```

---

# ⚙️ Hyperparameters

Configuration is stored in:

```text
parameters.yaml
```

| Parameter | Value |
|------------|----------|
| Learning Rate (α) | 0.001 |
| Discount Factor (γ) | 0.99 |
| Initial Epsilon | 1.0 |
| Minimum Epsilon | 0.05 |
| Replay Memory Size | 100000 |
| Mini Batch Size | 32 |
| Target Sync Rate | 10 |
| Reward Threshold | 1000 |

---

# 📂 Project Structure

```text
Flappy_Bird_DQN/
│
├── agent.py
├── dqn.py
├── experience_replay.py
├── parameters.yaml
│
├── runs/
│   ├── flappybirdv0.log
│   └── flappybirdv0.pt
│
└── README.md
```

---

# 🚀 Training

Start training:

```bash
python agent.py flappybirdv0 --train
```

The agent will:

- Interact with environment
- Store experiences
- Sample mini-batches
- Update DQN
- Synchronize target network
- Save best model

Saved Model:

```text
runs/flappybirdv0.pt
```

Training Logs:

```text
runs/flappybirdv0.log
```

---

# 🎮 Testing

Run trained model:

```bash
python agent.py flappybirdv0
```

The agent loads:

```text
runs/flappybirdv0.pt
```

and plays Flappy Bird autonomously.

---

# 📈 Training Workflow

```text
Environment
     │
     ▼
Observe State
     │
     ▼
Choose Action
(Epsilon-Greedy)
     │
     ▼
Execute Action
     │
     ▼
Receive Reward
     │
     ▼
Store Experience
     │
     ▼
Replay Memory
     │
     ▼
Sample Mini-Batch
     │
     ▼
Update DQN
     │
     ▼
Sync Target Network
```

---

# 🛠️ Installation

Clone repository:

```bash
git clone https://github.com/yourusername/Flappy_Bird_DQN.git
cd Flappy_Bird_DQN
```

Install dependencies:

```bash
pip install torch
pip install gymnasium
pip install flappy-bird-gymnasium
pip install pyyaml
```

---

# 🔬 Key Concepts Demonstrated

- Reinforcement Learning
- Deep Reinforcement Learning
- Deep Q-Network (DQN)
- Bellman Equation
- Experience Replay
- Target Networks
- Epsilon-Greedy Strategy
- Function Approximation using Neural Networks

---

# 📌 Future Improvements

Potential enhancements:

- Double DQN (DDQN)
- Dueling DQN
- Prioritized Experience Replay
- Noisy Networks
- Rainbow DQN
- PPO Implementation
- TensorBoard Monitoring

---

# 👨‍💻 Author

Jash Solanki

Aspiring AI/ML Engineer passionate about:

- Reinforcement Learning
- Deep Learning
- Computer Vision
- Large Language Models (LLMs)
- Retrieval-Augmented Generation (RAG)

---