"""
trajectory_trainer.py — REINFORCE Policy for Data Quality Triage Agent

Lightweight policy network that learns from LLM-collected trajectories.
The LLM acts as an exploration policy — its episodes are saved as
trajectories, which are then used to train a neural policy via REINFORCE.

This is a standard technique for bootstrapping RL from guided exploration.
"""

from __future__ import annotations
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Action space — must match models.py DqTriageAction union order
# ---------------------------------------------------------------------------

ACTION_TYPES = [
    "inspect_column",
    "fill_null",
    "cast_type",
    "drop_duplicates",
    "reject_rows",
    "standardize_values",
    "flag_column",
    "inspect_lineage",
    "cascade_delete",
    "submit",
]

ACTION_TO_IDX = {a: i for i, a in enumerate(ACTION_TYPES)}
IDX_TO_ACTION = {i: a for i, a in enumerate(ACTION_TYPES)}
NUM_ACTIONS   = len(ACTION_TYPES)

# ---------------------------------------------------------------------------
# Observation feature extractor
# Converts raw observation dict → fixed-size float tensor
# ---------------------------------------------------------------------------

OBS_DIM = 26   # total feature vector size

def extract_obs_features(obs: Dict[str, Any]) -> np.ndarray:
    """
    Convert observation dict into a fixed-size feature vector.

    Features (26 total):
        [0-7]  : decomposed DQ scores (6 dimensions + overall + retention)
        [8]    : referential integrity score
        [9]    : orphaned items count (normalized)
        [10]   : estimated remaining issues (normalized)
        [11]   : step progress (step / max_steps)
        [12-19]: per-column health scores (up to 8 orders columns)
        [20-25]: per-column health scores (up to 6 items columns)
    """
    features = []

    # DQ score breakdown
    dq = obs.get("dq_score", {})
    features += [
        float(dq.get("null_score",                  1.0)),
        float(dq.get("type_score",                  1.0)),
        float(dq.get("duplicate_score",             1.0)),
        float(dq.get("range_score",                 1.0)),
        float(dq.get("consistency_score",           1.0)),
        float(dq.get("referential_integrity_score", 1.0)),
        float(dq.get("overall",                     1.0)),
        float(dq.get("row_retention_rate",          1.0)),
    ]

    # lineage state
    features.append(float(obs.get("referential_integrity_score", 1.0)))
    features.append(min(float(obs.get("orphaned_items_count", 0)) / 500.0, 1.0))

    # episode progress
    features.append(min(float(obs.get("estimated_remaining_issues", 0)) / 10.0, 1.0))
    step     = float(obs.get("step", 0))
    max_steps = float(obs.get("max_steps", 18))
    features.append(step / max_steps if max_steps > 0 else 0.0)

    # orders column health scores (up to 8)
    orders_cols = obs.get("columns", [])[:8]
    for col in orders_cols:
        features.append(float(col.get("column_health", 1.0)))
    while len(features) < 20:
        features.append(1.0)   # pad if fewer than 8 columns

    # order_items column health scores (up to 6)
    items_cols = obs.get("order_items_profile", [])[:6]
    for col in items_cols:
        features.append(float(col.get("column_health", 1.0)))
    while len(features) < OBS_DIM:
        features.append(1.0)   # pad if fewer than 6 item columns

    return np.array(features[:OBS_DIM], dtype=np.float32)


# ---------------------------------------------------------------------------
# Policy Network
# ---------------------------------------------------------------------------

class DQTriagePolicy(nn.Module):
    """
    Lightweight policy network for the Data Quality Triage Agent.

    Architecture: 3-layer MLP with ReLU activations.
    Input:  OBS_DIM-dimensional observation feature vector
    Output: Probability distribution over NUM_ACTIONS actions

    Kept small intentionally — must run on 2 vCPU / 8GB RAM.
    """

    def __init__(
        self,
        obs_dim: int    = OBS_DIM,
        action_dim: int = NUM_ACTIONS,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns action probabilities."""
        logits = self.net(x)
        return F.softmax(logits, dim=-1)

    def get_action_prob(
        self,
        obs_features: torch.Tensor,
        action_idx: int,
    ) -> torch.Tensor:
        """Return log probability of a specific action."""
        probs = self.forward(obs_features)
        return torch.log(probs[action_idx] + 1e-8)

    def get_action_distribution(
        self,
        obs: Dict[str, Any],
    ) -> Dict[str, float]:
        """
        Given a raw observation dict, return the policy's
        probability distribution over all actions.
        Useful for inspection and debugging.
        """
        features = torch.tensor(
            extract_obs_features(obs), dtype=torch.float32
        )
        with torch.no_grad():
            probs = self.forward(features)
        return {
            ACTION_TYPES[i]: round(float(probs[i]), 4)
            for i in range(NUM_ACTIONS)
        }


# ---------------------------------------------------------------------------
# Trajectory Storage
# ---------------------------------------------------------------------------

TRAJECTORY_DIR = Path("trajectories")

def save_trajectory(
    trajectory: List[Dict[str, Any]],
    episode_id: str,
    difficulty: str,
) -> Path:
    """
    Save one episode trajectory to disk as JSON.

    Each trajectory is a list of steps:
    [
        {
            "observation": {...},
            "action": {"action_type": "fill_null", ...},
            "action_idx": 1,
            "reward": 0.12,
            "done": false,
        },
        ...
    ]
    """
    TRAJECTORY_DIR.mkdir(exist_ok=True)
    path = TRAJECTORY_DIR / f"{difficulty}_{episode_id}.json"
    with open(path, "w") as f:
        json.dump(trajectory, f, indent=2)
    return path


def load_trajectories(
    difficulty: Optional[str] = None,
) -> List[List[Dict[str, Any]]]:
    """
    Load all saved trajectories from disk.
    Optionally filter by difficulty (easy/medium/hard).
    """
    if not TRAJECTORY_DIR.exists():
        return []

    trajectories = []
    pattern = f"{difficulty}_*.json" if difficulty else "*.json"

    for path in TRAJECTORY_DIR.glob(pattern):
        with open(path) as f:
            traj = json.load(f)
        if len(traj) >= 2:   # skip trivially short trajectories
            trajectories.append(traj)

    return trajectories


# ---------------------------------------------------------------------------
# REINFORCE Training
# ---------------------------------------------------------------------------

GAMMA = 0.99   # discount factor

def compute_discounted_returns(
    rewards: List[float],
    gamma: float = GAMMA,
) -> torch.Tensor:
    """
    Compute discounted cumulative returns for a trajectory.
    G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...
    """
    returns = []
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.tensor(returns, dtype=torch.float32)

    # normalize for training stability
    if len(returns) > 1 and returns.std() > 1e-8:
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

    return returns


def reinforce_update(
    policy: DQTriagePolicy,
    optimizer: torch.optim.Optimizer,
    trajectories: List[List[Dict[str, Any]]],
) -> Tuple[float, Dict[str, float]]:
    """
    Run one REINFORCE update on a batch of trajectories.

    REINFORCE loss = -Σ log π(a|s) · G_t

    Higher return → increase probability of that action.
    Lower return  → decrease probability of that action.

    Returns (total_loss, metrics_dict).
    """
    if not trajectories:
        return 0.0, {}

    total_loss      = torch.tensor(0.0, requires_grad=True)
    total_steps     = 0
    action_counts   = {a: 0 for a in ACTION_TYPES}
    total_return    = 0.0

    for trajectory in trajectories:
        rewards    = [step["reward"] for step in trajectory]
        returns    = compute_discounted_returns(rewards)
        total_return += sum(rewards)

        for step, G in zip(trajectory, returns):
            obs_features = torch.tensor(
                extract_obs_features(step["observation"]),
                dtype=torch.float32,
            )
            action_idx = step.get("action_idx", 9)   # default to submit

            log_prob   = policy.get_action_prob(obs_features, action_idx)
            total_loss = total_loss + (-log_prob * G)
            total_steps += 1

            action_name = IDX_TO_ACTION.get(action_idx, "unknown")
            action_counts[action_name] += 1

    if total_steps > 0:
        total_loss = total_loss / total_steps

    optimizer.zero_grad()
    total_loss.backward()

    # gradient clipping for stability
    nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
    optimizer.step()

    metrics = {
        "loss":            round(float(total_loss.item()), 6),
        "avg_return":      round(total_return / len(trajectories), 4),
        "trajectories":    len(trajectories),
        "total_steps":     total_steps,
        "action_counts":   action_counts,
    }

    return float(total_loss.item()), metrics


def train(
    n_epochs: int       = 10,
    difficulty: str     = None,
    lr: float           = 1e-3,
    save_path: str      = "trained_policy.pt",
) -> DQTriagePolicy:
    """
    Full training loop.
    Loads all saved trajectories and runs REINFORCE for n_epochs.
    """
    policy    = DQTriagePolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    print(f"\nLoading trajectories...")
    trajectories = load_trajectories(difficulty)
    print(f"Found {len(trajectories)} trajectories")

    if not trajectories:
        print("No trajectories to train on. Run inference.py first.")
        return policy

    print(f"\nStarting REINFORCE training ({n_epochs} epochs)...")
    print(f"{'Epoch':<8} {'Loss':<12} {'Avg Return':<14} {'Steps':<8}")
    print("-" * 45)

    loss_history = []

    for epoch in range(1, n_epochs + 1):
        loss, metrics = reinforce_update(policy, optimizer, trajectories)
        loss_history.append(loss)

        print(
            f"{epoch:<8} "
            f"{metrics['loss']:<12.6f} "
            f"{metrics['avg_return']:<14.4f} "
            f"{metrics['total_steps']:<8}"
        )

    # verify loss is actually decreasing
    if len(loss_history) >= 2:
        improved = loss_history[-1] < loss_history[0]
        print(f"\nLoss trend: {'↓ Decreasing ✅' if improved else '→ Flat (need more trajectories)'}")

    # save trained policy
    torch.save({
        "model_state_dict": policy.state_dict(),
        "loss_history":     loss_history,
        "action_types":     ACTION_TYPES,
        "obs_dim":          OBS_DIM,
        "n_epochs":         n_epochs,
    }, save_path)
    print(f"Policy saved to {save_path}")

    return policy


def load_policy(path: str = "trained_policy.pt") -> Optional[DQTriagePolicy]:
    """Load a previously trained policy from disk."""
    if not Path(path).exists():
        return None
    checkpoint = torch.load(path, map_location="cpu")
    policy = DQTriagePolicy()
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    print(f"Loaded policy from {path}")
    print(f"Loss history: {[round(l,4) for l in checkpoint['loss_history']]}")
    return policy