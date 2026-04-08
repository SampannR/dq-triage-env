"""
inference.py — Data Quality Triage Agent
Baseline inference script using OpenAI-compatible client.

Reads credentials from environment variables:
    API_BASE_URL   The API endpoint for the LLM
    MODEL_NAME     The model identifier
    HF_TOKEN       Your HuggingFace API key

Run:
    python3 inference.py
"""
from trajectory_trainer import (
    DQTriagePolicy,
    extract_obs_features,
    save_trajectory,
    load_policy,
    ACTION_TO_IDX,
    ACTION_TYPES,
)
import torch

import os
import json
import re
import requests
from typing import Optional
from openai import OpenAI


# ---------------------------------------------------------------------------
# Config — reads from environment variables
# ---------------------------------------------------------------------------

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "your-token-here")
MODEL_NAME   = os.getenv("MODEL_NAME", "meta-llama/Llama-3.3-70B-Instruct")
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:8000")

MAX_STEPS    = 15
TEMPERATURE  = 0.2
MAX_TOKENS   = 300
FALLBACK_ACTION = {"action_type": "submit"}


# ---------------------------------------------------------------------------
# System prompt — tells the LLM what it is and what it can do
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """
You are a Data Quality Engineer agent. You are given a dirty dataset and must
fix all data quality problems before submitting it for scoring.

You will receive an observation describing the current state of the dataset,
including per-column health scores, null counts, type mismatches, duplicates,
and out-of-range values.

You must respond with exactly one JSON action object. No explanation, no markdown,
no extra text — just the raw JSON object.

Available actions:

1. Inspect a column (use this first on suspicious columns):
{"action_type": "inspect_column", "col_name": "price"}

2. Fill nulls in a column:
{"action_type": "fill_null", "col_name": "price", "strategy": "median"}
Strategy options: mean | median | mode | constant_zero | drop_rows

3. Cast a column to the correct type:
{"action_type": "cast_type", "col_name": "price", "target_dtype": "float"}
Type options: int | float | str | bool | datetime

4. Drop duplicate rows on the primary key:
{"action_type": "drop_duplicates", "key_column": "order_id"}

5. Reject rows violating a condition:
{"action_type": "reject_rows", "col_name": "rating", "condition": "out_of_range"}
Condition options: out_of_range | null | invalid_category

6. Standardize inconsistent category values:
{"action_type": "standardize_values", "col_name": "status"}

7. Flag a column for later attention:
{"action_type": "flag_column", "col_name": "price", "reason": "has type errors"}

8. Check downstream lineage impact before destructive actions:
{"action_type": "inspect_lineage", "col_name": "order_id"}

9. Remove orphaned order_items after dropping orders rows:
{"action_type": "cascade_delete", "key_column": "order_id"}

10. Submit the dataset when you think it is clean:
{"action_type": "submit"}

Strategy rules:
- ALWAYS fix type errors (cast_type) BEFORE filling nulls in the same column
- ALWAYS call inspect_lineage before drop_duplicates or reject_rows on orders
- ALWAYS call cascade_delete if lineage_warning appears in the observation
- DO NOT apply fixes to columns that are already clean (column_health = 1.0)
- DO NOT submit before taking at least 4 actions
- Focus on columns with the lowest column_health scores first
- Watch sequencing_warnings — they tell you when ordering is wrong
- Watch lineage_warning — it tells you when order_items need cascade_delete
"""


# ---------------------------------------------------------------------------
# Observation formatter
# Converts the raw observation JSON into a compact string for the LLM prompt
# ---------------------------------------------------------------------------

def format_observation(obs: dict) -> str:
    """
    Format the observation into a clear, concise prompt the LLM can reason over.
    We don't dump the full JSON — that's too noisy. We summarize the key signals.
    """
    lines = []

    lines.append(f"Task: {obs.get('task_id', '?').upper()}")
    lines.append(f"Step: {obs.get('step', 0)} / {obs.get('max_steps', '?')}")
    lines.append(f"Rows: {obs.get('total_rows', '?')} (original: {obs.get('original_rows', '?')})")

    dq = obs.get("dq_score", {})
    lines.append(
        f"DQ Score: {dq.get('overall', 0):.3f} | "
        f"null={dq.get('null_score', 1):.2f} "
        f"type={dq.get('type_score', 1):.2f} "
        f"dup={dq.get('duplicate_score', 1):.2f} "
        f"range={dq.get('range_score', 1):.2f} "
        f"consistency={dq.get('consistency_score', 1):.2f}"
    )
    lines.append(f"Estimated remaining issues: {obs.get('estimated_remaining_issues', 0)}")
    lines.append("")

    # per-column summary — only show columns with health < 1.0 prominently
    lines.append("COLUMN HEALTH:")
    for col in obs.get("columns", []):
        health = col.get("column_health", 1.0)
        marker = "⚠️ " if health < 0.9 else "✓  "
        lines.append(
            f"  {marker}{col['name']:<20} "
            f"health={health:.2f} | "
            f"nulls={col.get('null_count', 0)} "
            f"({col.get('null_pct', 0)*100:.1f}%) | "
            f"type: {col.get('current_dtype','?')} "
            f"(expected: {col.get('expected_dtype','?')}) | "
            f"out_of_range={col.get('out_of_range_count', 0)} | "
            f"invalid_cats={col.get('invalid_category_count', 0)} | "
            f"dupes={col.get('duplicate_count', 0)} | "
            f"inspected={col.get('was_inspected', False)}"
        )

    # sequencing warnings
    warnings = obs.get("sequencing_warnings", [])
    if warnings:
        lines.append("")
        lines.append("SEQUENCING WARNINGS:")
        for w in warnings:
            lines.append(f"  ⚡ {w}")

    # lineage / referential integrity section
    ri_score  = obs.get("referential_integrity_score", 1.0)
    orphans   = obs.get("orphaned_items_count", 0)
    li_warn   = obs.get("lineage_warning")
    li_impact = obs.get("lineage_impact")

    lines.append("")
    lines.append(
        f"REFERENTIAL INTEGRITY: {ri_score:.3f} | "
        f"Orphaned order_items: {orphans}"
    )
    if li_warn:
        lines.append(f"  ⚠️  LINEAGE WARNING: {li_warn}")
    if li_impact:
        lines.append(
            f"  📊 LINEAGE IMPACT: {li_impact.get('recommendation', '')}"
        )

    # order_items table summary
    items_profiles = obs.get("order_items_profile", [])
    if items_profiles:
        lines.append("")
        lines.append("ORDER_ITEMS COLUMN HEALTH:")
        for col in items_profiles:
            health = col.get("column_health", 1.0)
            marker = "⚠️ " if health < 0.9 else "✓  "
            lines.append(
                f"  {marker}{col['name']:<22} "
                f"health={health:.2f} | "
                f"nulls={col.get('null_count', 0)} | "
                f"out_of_range={col.get('out_of_range_count', 0)}"
            )        

    # recent action history
    history = obs.get("action_history", [])
    if history:
        lines.append("")
        lines.append("RECENT ACTIONS:")
        for entry in history[-4:]:
            lines.append(
                f"  Step {entry['step']}: {entry['action_type']} "
                f"→ {entry['outcome']} "
                f"(reward={entry['reward_received']:+.3f}) "
                f"— {entry['detail']}"
            )

    # not yet inspected
    not_inspected = obs.get("columns_not_yet_inspected", [])
    if not_inspected:
        lines.append("")
        lines.append(f"Not yet inspected: {', '.join(not_inspected)}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Action parser
# Extracts the JSON action from the LLM's response
# ---------------------------------------------------------------------------

def parse_action(response_text: str) -> dict:
    """
    Extract a JSON action object from the LLM response.
    Handles markdown code blocks, extra text, etc.
    """
    if not response_text:
        return FALLBACK_ACTION

    # strip markdown code fences if present
    text = re.sub(r"```(?:json)?", "", response_text).strip()

    # try to find a JSON object in the text
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match:
        try:
            action = json.loads(match.group(0))
            if "action_type" in action:
                return action
        except json.JSONDecodeError:
            pass

    print(f"  [WARN] Could not parse action from: {response_text[:100]}")
    return FALLBACK_ACTION


# ---------------------------------------------------------------------------
# Environment client — thin wrapper around the HTTP API
# ---------------------------------------------------------------------------

class EnvClient:
    def __init__(self, base_url: str, difficulty: str):
        self.base_url = base_url.rstrip("/")
        self.difficulty = difficulty

    def reset(self) -> dict:
        r = requests.post(
            f"{self.base_url}/reset",
            json={"difficulty": self.difficulty},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()

    def step(self, action: dict) -> dict:
        r = requests.post(
            f"{self.base_url}/step",
            json={"difficulty": self.difficulty, "action": action},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()

    def health(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Single episode runner
# ---------------------------------------------------------------------------

def run_episode(
    client: OpenAI,
    env: EnvClient,
    difficulty: str,
    episode_num: int,
) -> dict:
    """Run one full episode and return the result summary."""
    print(f"\n{'='*60}")
    print(f"  Episode {episode_num} | Difficulty: {difficulty.upper()}")
    print(f"{'='*60}")

    obs = env.reset()
    print(f"  Initial DQ Score: {obs['dq_score']['overall']:.3f}")
    print(f"  Problems to fix : {obs['estimated_remaining_issues']}")

    total_reward = 0.0
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    total_reward = 0.0
    trajectory   = []        # records every step
    messages     = [{"role": "system", "content": SYSTEM_PROMPT}]

    for step in range(1, MAX_STEPS + 1):
        if obs.get("done"):
            break

        # format observation for LLM
        obs_text = format_observation(obs)
        messages.append({"role": "user", "content": obs_text})

        # call LLM
        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            response_text = completion.choices[0].message.content or ""
            messages.append({"role": "assistant", "content": response_text})
        except Exception as e:
            print(f"  [ERROR] LLM call failed: {e}")
            response_text = json.dumps(FALLBACK_ACTION)

        # parse action
        action = parse_action(response_text)
        print(f"\n  Step {step}: {json.dumps(action)}")

        # step environment
        try:
            result = env.step(action)
            # record this step in trajectory
            reward   = result.get("reward", 0.0)
            done     = result.get("done", False)
            next_obs = result.get("observation", obs)

            action_idx = ACTION_TO_IDX.get(
                action.get("action_type", "submit"), 9
            )

            trajectory.append({
                "observation": obs,       # state BEFORE action
                "action":      action,
                "action_idx":  action_idx,
                "reward":      reward,
                "done":        done,
            })

            obs          = next_obs
            total_reward += reward

        except Exception as e:
            print(f"  [ERROR] Step failed: {e}")
            break

        reward    = result.get("reward", 0.0)
        done      = result.get("done", False)
        obs       = result.get("observation", obs)
        info      = result.get("info", {})
        total_reward += reward

        print(f"  Reward: {reward:+.4f} | DQ: {obs['dq_score']['overall']:.3f} | Done: {done}")

        if info.get("grader_result"):
            grader = info["grader_result"]
            print(f"\n  GRADER: {grader.get('summary', '')}")

        if done:
            break

    final_dq = obs["dq_score"]["overall"]
    passed   = final_dq >= 0.85

    print(f"\n  Final DQ Score : {final_dq:.3f}")
    print(f"  Total Reward   : {total_reward:+.4f}")
    print(f"  Result         : {'PASSED ✅' if passed else 'FAILED ❌'}")

    # save trajectory for REINFORCE training
    save_trajectory(trajectory, episode_id=obs.get("episode_id", "unknown"), difficulty=difficulty)
    print(f"  Trajectory saved ({len(trajectory)} steps)")
    
    return {
        "difficulty":    difficulty,
        "episode":       episode_num,
        "final_dq":      final_dq,
        "total_reward":  total_reward,
        "passed":        passed,
        "steps_taken":   step,
    }


# ---------------------------------------------------------------------------
# Main — runs all three tasks
# ---------------------------------------------------------------------------

def main():
    # check server is up
    health_client = EnvClient(ENV_BASE_URL, "easy")
    if not health_client.health():
        print(f"[ERROR] Server not reachable at {ENV_BASE_URL}")
        return

    print(f"Server: OK | Model: {MODEL_NAME}")

    # init LLM client
    llm = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    # -----------------------------------------------------------------------
    # Phase 1 — Collect trajectories using LLM agent
    # Run 3 episodes per difficulty = 9 total trajectories
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  PHASE 1 — Trajectory Collection (LLM Agent)")
    print(f"{'='*60}")

    collection_results = []
    N_EPISODES = 3   # episodes per difficulty for trajectory collection

    for difficulty in ["easy", "medium", "hard"]:
        env = EnvClient(ENV_BASE_URL, difficulty)
        for ep in range(1, N_EPISODES + 1):
            result = run_episode(llm, env, difficulty, episode_num=ep)
            collection_results.append(result)

    # -----------------------------------------------------------------------
    # Phase 2 — Train REINFORCE policy on collected trajectories
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  PHASE 2 — REINFORCE Training")
    print(f"{'='*60}")

    from trajectory_trainer import train as train_policy
    policy = train_policy(
        n_epochs=10,
        difficulty=None,    # train on all difficulties
        lr=1e-3,
        save_path="trained_policy.pt",
    )

    # -----------------------------------------------------------------------
    # Phase 3 — Evaluate trained policy (policy picks actions, no LLM)
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  PHASE 3 — Policy Evaluation (Trained Policy)")
    print(f"{'='*60}")

    policy.eval()
    eval_results = []

    for difficulty in ["easy", "medium", "hard"]:
        env    = EnvClient(ENV_BASE_URL, difficulty)
        result = run_policy_episode(policy, env, difficulty)
        eval_results.append(result)

    # -----------------------------------------------------------------------
    # Final Summary
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  BASELINE RESULTS")
    print(f"{'='*60}")

    print("\n  LLM Agent (Phase 1 — avg across 3 episodes):")
    print(f"  {'Task':<10} {'Avg DQ':<12} {'Avg Reward':<14} Passed")
    print(f"  {'-'*45}")

    for difficulty in ["easy", "medium", "hard"]:
        eps = [r for r in collection_results if r["difficulty"] == difficulty]
        avg_dq     = sum(r["final_dq"] for r in eps) / len(eps)
        avg_reward = sum(r["total_reward"] for r in eps) / len(eps)
        passed     = sum(1 for r in eps if r["passed"])
        print(f"  {difficulty:<10} {avg_dq:<12.3f} {avg_reward:<14.4f} {passed}/{len(eps)}")

    print("\n  Trained Policy (Phase 3):")
    print(f"  {'Task':<10} {'DQ Score':<12} {'Reward':<12} Result")
    print(f"  {'-'*45}")

    for r in eval_results:
        status = "PASSED ✅" if r["passed"] else "FAILED ❌"
        print(
            f"  {r['difficulty']:<10} "
            f"{r['final_dq']:<12.3f} "
            f"{r['total_reward']:<12.4f} "
            f"{status}"
        )

    print(f"\n  Trajectories saved to: ./trajectories/")
    print(f"  Trained policy saved: ./trained_policy.pt")
    print(f"{'='*60}")


def run_policy_episode(
    policy: DQTriagePolicy,
    env: EnvClient,
    difficulty: str,
) -> dict:
    """
    Run one episode where the TRAINED POLICY picks actions
    instead of the LLM. No LLM calls here.
    """
    print(f"\n  Policy episode | {difficulty.upper()}")

    obs          = env.reset()
    total_reward = 0.0
    step         = 0

    for step in range(1, MAX_STEPS + 1):
        if obs.get("done"):
            break

        # policy picks action based on observation features
        obs_features = torch.tensor(
            extract_obs_features(obs), dtype=torch.float32
        )
        with torch.no_grad():
            probs = policy(obs_features)

        # sample from policy distribution
        action_idx  = torch.multinomial(probs, num_samples=1).item()
        action_type = ACTION_TYPES[action_idx]

        # build a minimal valid action dict
        action = _build_policy_action(action_type, obs)
        print(f"    Step {step}: policy → {action_type} (prob={probs[action_idx]:.3f})")

        try:
            result = env.step(action)
        except Exception as e:
            print(f"    [ERROR] Step failed: {e}")
            break

        reward       = result.get("reward", 0.0)
        total_reward += reward
        obs          = result.get("observation", obs)

        if result.get("done"):
            break

    final_dq = obs["dq_score"]["overall"]
    passed   = final_dq >= 0.85

    print(f"    Final DQ: {final_dq:.3f} | Reward: {total_reward:+.4f} | {'PASSED ✅' if passed else 'FAILED ❌'}")

    return {
        "difficulty":   difficulty,
        "final_dq":     final_dq,
        "total_reward": total_reward,
        "passed":        passed,
        "steps_taken":  step,
    }


def _build_policy_action(action_type: str, obs: dict) -> dict:
    """
    Build a minimal valid action dict from the policy's chosen action type.
    Fills in required arguments using the current observation.
    """
    # find the sickest column to target
    columns = obs.get("columns", [])
    sickest = min(columns, key=lambda c: c.get("column_health", 1.0), default=None)
    col_name = sickest["name"] if sickest else "price"

    # find the sickest items column
    items_cols = obs.get("order_items_profile", [])
    sickest_item = min(items_cols, key=lambda c: c.get("column_health", 1.0), default=None)

    pk = obs.get("primary_key_column", "order_id")

    action_map = {
        "inspect_column":     {"action_type": "inspect_column",     "col_name": col_name},
        "fill_null":          {"action_type": "fill_null",          "col_name": col_name, "strategy": "median"},
        "cast_type":          {"action_type": "cast_type",          "col_name": col_name, "target_dtype": "float"},
        "drop_duplicates":    {"action_type": "drop_duplicates",    "key_column": pk},
        "reject_rows":        {"action_type": "reject_rows",        "col_name": col_name, "condition": "out_of_range"},
        "standardize_values": {"action_type": "standardize_values", "col_name": col_name},
        "flag_column":        {"action_type": "flag_column",        "col_name": col_name, "reason": "policy flagged"},
        "inspect_lineage":    {"action_type": "inspect_lineage",    "col_name": pk},
        "cascade_delete":     {"action_type": "cascade_delete",     "key_column": pk},
        "submit":             {"action_type": "submit"},
    }

    return action_map.get(action_type, {"action_type": "submit"})

if __name__ == "__main__":
    main()