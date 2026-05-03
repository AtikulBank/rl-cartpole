"""
============================================================
  Reinforcement Learning — Deep Q-Network (DQN)
  Author  : Atikul Islam | github.com/AtikulBank
============================================================
  Phase 5: Specialization — Reinforcement Learning
  Skills : MDP, Q-Learning, DQN, Experience Replay,
           Epsilon-Greedy, Target Network, PyTorch
============================================================
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("   DEEP Q-NETWORK (DQN) — by Atikul Islam")
print("=" * 60)
print("   Reinforcement Learning — CartPole Environment\n")

torch.manual_seed(42)
np.random.seed(42)

# ── 1. CartPole-like Environment ──────────────────────────
class CartPoleEnv:
    """Simplified CartPole environment"""
    def __init__(self):
        self.state_dim  = 4   # [cart_pos, cart_vel, pole_angle, pole_vel]
        self.action_dim = 2   # [push_left, push_right]
        self.reset()

    def reset(self):
        self.state   = np.random.uniform(-0.05, 0.05, 4)
        self.steps   = 0
        return self.state.copy()

    def step(self, action):
        force = 1.0 if action == 1 else -1.0
        self.state[0] += self.state[1] * 0.02
        self.state[1] += force * 0.01 + np.random.normal(0, 0.01)
        self.state[2] += self.state[3] * 0.02
        self.state[3] += -self.state[2] * 0.1 + force * 0.005
        self.steps    += 1

        done   = (abs(self.state[2]) > 0.2095 or
                  abs(self.state[0]) > 2.4 or
                  self.steps >= 200)
        reward = 1.0 if not done else -1.0
        return self.state.copy(), reward, done

# ── 2. DQN Network ─────────────────────────────────────────
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128),       nn.ReLU(),
            nn.Linear(128, 64),        nn.ReLU(),
            nn.Linear(64, action_dim)
        )
    def forward(self, x): return self.net(x)

# ── 3. Replay Buffer ───────────────────────────────────────
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, s_, done):
        self.buffer.append((s, a, r, s_, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s_, d = zip(*batch)
        return (torch.FloatTensor(np.array(s)),
                torch.LongTensor(a),
                torch.FloatTensor(r),
                torch.FloatTensor(np.array(s_)),
                torch.FloatTensor(d))

    def __len__(self): return len(self.buffer)

# ── 4. DQN Agent ───────────────────────────────────────────
class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.action_dim   = action_dim
        self.epsilon      = 1.0
        self.epsilon_min  = 0.01
        self.epsilon_decay= 0.995
        self.gamma        = 0.99
        self.batch_size   = 64
        self.update_freq  = 10

        self.policy_net = DQN(state_dim, action_dim)
        self.target_net = DQN(state_dim, action_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=0.001)
        self.buffer    = ReplayBuffer()
        self.steps     = 0

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        with torch.no_grad():
            q = self.policy_net(torch.FloatTensor(state))
            return q.argmax().item()

    def train_step(self):
        if len(self.buffer) < self.batch_size:
            return 0.0

        s, a, r, s_, d = self.buffer.sample(self.batch_size)

        q_values  = self.policy_net(s).gather(1, a.unsqueeze(1)).squeeze()
        with torch.no_grad():
            next_q = self.target_net(s_).max(1)[0]
            target = r + self.gamma * next_q * (1 - d)

        loss = nn.MSELoss()(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.steps += 1
        if self.steps % self.update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return loss.item()

# ── 5. Training ────────────────────────────────────────────
env    = CartPoleEnv()
agent  = DQNAgent(env.state_dim, env.action_dim)
params = sum(p.numel() for p in agent.policy_net.parameters())

print(f"🧠 DQN Architecture:")
print(f"   State Dim   : {env.state_dim} (position, velocity, angle, angular velocity)")
print(f"   Action Dim  : {env.action_dim} (push left / push right)")
print(f"   Hidden      : 128 → 128 → 64")
print(f"   Parameters  : {params:,}")
print(f"   Replay Buffer: 10,000 transitions\n")

EPISODES = 100
print(f"🔥 Training for {EPISODES} episodes...")
print("-" * 55)
print(f"{'Episode':>8} {'Reward':>8} {'Steps':>8} {'Epsilon':>10} {'Loss':>10}")
print("-" * 55)

rewards_history = []
for ep in range(1, EPISODES+1):
    state      = env.reset()
    total_reward = 0
    total_loss   = 0
    steps        = 0

    while True:
        action         = agent.act(state)
        next_state, r, done = env.step(action)
        agent.buffer.push(state, action, r, next_state, float(done))
        loss           = agent.train_step()
        state          = next_state
        total_reward  += r
        total_loss    += loss
        steps         += 1
        if done: break

    rewards_history.append(total_reward)

    if ep % 10 == 0:
        avg_r = np.mean(rewards_history[-10:])
        print(f"{ep:>8} {avg_r:>8.1f} {steps:>8} {agent.epsilon:>10.3f} "
              f"{total_loss/max(steps,1):>10.4f}")

print("-" * 55)
print(f"\n📈 Training Summary:")
print(f"   First 10 eps avg reward : {np.mean(rewards_history[:10]):.1f}")
print(f"   Last  10 eps avg reward : {np.mean(rewards_history[-10:]):.1f}")
print(f"   Best episode reward     : {max(rewards_history):.1f}")

print("\n💡 RL Concepts Applied:")
print("   ✅ MDP          : States, Actions, Rewards, Transitions")
print("   ✅ Q-Learning   : Q(s,a) = r + γ·max Q(s',a')")
print("   ✅ DQN          : Neural network approximates Q-function")
print("   ✅ Replay Buffer: Break correlation between samples")
print("   ✅ Target Net   : Stable training targets")
print("   ✅ ε-Greedy     : Exploration vs Exploitation")

print("\n✅ Project Complete! — github.com/AtikulBank")
