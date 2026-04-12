<<<<<<< Updated upstream
# Data Quality Triage Agent

> An autonomous RL agent that fixes dirty data across linked database tables — not just flags it.

[![OpenEnv](https://img.shields.io/badge/OpenEnv-Compliant-blue)](https://github.com/meta-pytorch/OpenEnv)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Space-yellow)](https://huggingface.co)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-red)](https://fastapi.tiangolo.com)

=======
---
title: Data Quality Triage Agent
emoji: 🧹
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
tags:
  - openenv
>>>>>>> Stashed changes
---

## What It Does

The Data Quality Triage Agent is a reinforcement learning environment where an AI agent acts as an autonomous data engineer. It receives a dirty two-table e-commerce dataset, diagnoses data quality problems column by column, applies the correct sequence of fixes, manages cross-table referential integrity, and submits a cleaned dataset for scoring.

**This is not a report generator. The agent actually mutates the data.**

---

## Why This Task?

In every real data pipeline, raw data ingested from source systems is dirty. Before data moves from a Bronze to Silver layer in a Medallion architecture, a data engineer must triage it — finding nulls in required columns, type mismatches, duplicates, out-of-range values, and inconsistent categories. This environment teaches an AI agent to do that autonomously, including reasoning about cross-table lineage impact.

---

## Architecture

### The Two Tables

| Table | Columns | Role |
|-------|---------|------|
| `orders` | 8 | Primary table — orders placed by customers |
| `order_items` | 7 | Child table — line items linked via `order_id` FK |

The tables are linked by `order_id`. When the agent deletes rows from `orders`, `order_items` rows become orphaned. The agent must check lineage impact before taking destructive actions.

### Project Structure

```
dq_triage_env/
├── inference.py              # LLM agent + trajectory collection + REINFORCE training
├── train.py                  # Standalone training script
├── trajectory_trainer.py     # Policy network (DQTriagePolicy) + REINFORCE
├── environment.py            # Core RL logic — reset() / step() / state()
├── dataset_generator.py      # Synthetic dirty DataFrame generator
├── models.py                 # Pydantic typed models — Observation, Action, Reward
├── client.py                 # HTTP/WebSocket client
├── openenv.yaml              # OpenEnv manifest
└── server/
    ├── app.py                # FastAPI server
    ├── Dockerfile            # Container definition
    └── requirements.txt      # Dependencies
```

---

## Observation Space

At every step the agent receives a `DqTriageObservation` containing:

- **Per-column profiles** — null counts, type scores, range violations, categorical consistency, duplicate counts for every column in both tables
- **Decomposed DQ score** — 6 independent dimensions: null, type, duplicate, range, consistency, referential integrity
- **Referential integrity score** — fraction of `order_items.order_id` with valid parent in `orders`
- **Sequencing warnings** — e.g. "fix type before filling nulls in quantity"
- **Lineage warnings** — fires when a destructive action caused orphaned rows
- **Action history** — last 6 actions with outcomes and rewards
- **Exploration signals** — `estimated_remaining_issues`, `columns_not_yet_inspected`

---

## Action Space

10 typed actions, each a Pydantic model with validated arguments:

| Action | Description |
|--------|-------------|
| `inspect_column` | Deep profile of one column — no data changed |
| `fill_null` | Fill nulls with mean/median/mode/constant/drop_rows |
| `cast_type` | Cast column to correct dtype |
| `drop_duplicates` | Remove duplicate rows on primary key |
| `reject_rows` | Remove rows violating typed condition only |
| `standardize_values` | Fuzzy-match invalid categories to canonical form |
| `flag_column` | Bookmark a column without changing data |
| `inspect_lineage` | Show downstream order_items impact before deletion |
| `cascade_delete` | Remove orphaned order_items after orders deletion |
| `submit` | Trigger terminal grader — episode ends |

---

## Reward Function

### Step Rewards (fire after every action)

| Signal | Value | Condition |
|--------|-------|-----------|
| Dimension improvement | `Δscore × weight × 3` | Action improved a DQ dimension |
| Info gain bonus | `+0.05` | First inspect on a sick column |
| Novel action bonus | `+0.02` | First use of action type this episode |
| Sequencing bonus | `+0.05` | cast_type before fill_null on same column |
| Redundant action | `−0.05` | Action on already-clean column |
| Lineage penalty | `−0.05 × orphan_pct × 10` | Destructive action caused orphans |
| Late step penalty | `−0.01/step` | After step 10 |

### Terminal Reward (on submit)

```
terminal_reward = (final_dq_score² × 2.0) − early_penalty − retention_penalty

early_penalty     = −0.40  if steps_taken < 4
retention_penalty = −1.5 × (0.85 − retention_rate)  if retention < 0.85
```

### Dimension Weights

| Dimension | Weight |
|-----------|--------|
| Null score | 0.25 |
| Type score | 0.20 |
| Referential integrity | 0.20 |
| Duplicate score | 0.15 |
| Range score | 0.12 |
| Consistency score | 0.08 |

---

## Tasks

### Easy — 200 rows, 8 steps
Single null injection in one required orders column. Tests basic problem identification and fix.
- Optimal sequence: `inspect_column → fill_null → submit` (3 steps)
- Passing threshold: DQ ≥ 0.85

### Medium — 300 rows, 12 steps
Three mixed problems in orders (type mismatch, duplicates, out-of-range) + nulls in order_items.
- Agent must match right action to each problem type
- Referential integrity check required after drop_duplicates
- Passing threshold: DQ ≥ 0.85

### Hard — 500 rows, 18 steps
All 5 problem types in orders simultaneously + nulls, out-of-range, and pre-existing invalid FK in order_items.
- RI score starts below 1.0 — orphans exist before agent acts
- Cannot fix everything in budget — must triage by DQ impact
- Passing threshold: DQ ≥ 0.85

---

## Trajectory Learning (REINFORCE)

The environment includes a full RL training loop:

**Phase 1 — Trajectory Collection**
LLM agent runs 3 episodes per difficulty. Each step records `(observation, action, action_idx, reward, done)`.

**Phase 2 — REINFORCE Training**
```
loss = -Σ log π(a|s) · G_t
G_t  = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...  (γ=0.99)
```

**Phase 3 — Policy Evaluation**
Trained `DQTriagePolicy` (MLP: 26→64→64→10) runs without LLM. Samples from learned action distribution.

---

## Setup

### Prerequisites
```bash
pip install openenv-core fastapi uvicorn pandas numpy rapidfuzz openai torch
```

### Run Locally
```bash
# Start server
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload

# Health check
curl http://localhost:8000/health
```

### Run the Agent
```bash
export HF_TOKEN="your-token"
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="meta-llama/Llama-3.3-70B-Instruct"

python3 inference.py
```

### Docker
```bash
docker build -t dq-triage-env:latest -f server/Dockerfile .
docker run -d -p 8001:8000 --name dq-triage dq-triage-env:latest
curl http://localhost:8001/health
```

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/reset` | POST | Start episode — body: `{"difficulty": "easy\|medium\|hard"}` |
| `/step` | POST | Take action — body: `{"difficulty": "...", "action": {...}}` |
| `/state` | GET | Raw debug state — query: `?difficulty=hard` |
| `/tasks` | GET | List all task configs |
| `/docs` | GET | Swagger UI |

### Example Curl
```bash
# Reset
curl -X POST http://localhost:8000/reset \
     -H "Content-Type: application/json" \
     -d '{"difficulty": "hard"}'

# Inspect lineage
curl -X POST http://localhost:8000/step \
     -H "Content-Type: application/json" \
     -d '{"difficulty": "hard", "action": {"action_type": "inspect_lineage", "col_name": "order_id"}}'

# Cascade delete
curl -X POST http://localhost:8000/step \
     -H "Content-Type: application/json" \
     -d '{"difficulty": "hard", "action": {"action_type": "cascade_delete", "key_column": "order_id"}}'
```

---

## Validation

```bash
# OpenEnv validation
openenv validate

# Pre-submission validation
./validate-submission.sh https://your-username-dq-triage-env.hf.space .
```

---

## Baseline Performance

Run `python3 inference.py` to reproduce baseline scores. Results are printed after all three phases complete.

---

## Design Notes

- **Table-agnostic reward** — score calculator operates on DataFrames regardless of source. Extending to N tables requires only schema registry updates.
- **Anti-gaming mechanics** — reject_rows requires typed conditions validated against actual data; retention penalty prevents mass deletion.
- **Sequencing enforcement** — halved reward for wrong action order; explicit warnings in every observation.
- **Gym-compatible** — reset()/step()/state() follow standard RL conventions. PPO/DQN drop-in ready.

---

*Built with FastAPI, Pydantic, pandas, PyTorch · OpenEnv Meta Hackathon*