"""
demo.py — Data Quality Triage Agent Demo
=========================================
Runs a single hard episode showing the full agent loop:
  - Environment reset
  - Inspect lineage
  - Fix data quality issues
  - Submit for scoring

Usage:
    # Make sure server is running first:
    # uvicorn server.app:app --host 0.0.0.0 --port 8000

    python3 demo.py
    python3 demo.py --difficulty easy
    python3 demo.py --difficulty medium
    python3 demo.py --difficulty hard
    python3 demo.py --url https://your-space.hf.space
"""

import argparse
import json
import requests


def demo(base_url: str = "http://localhost:8000", difficulty: str = "hard"):
    print(f"\n{'='*60}")
    print(f"  Data Quality Triage Agent — Demo ({difficulty.upper()})")
    print(f"{'='*60}")

    # health check
    try:
        r = requests.get(f"{base_url}/health", timeout=10)
        r.raise_for_status()
        print(f"  Server: {base_url} ✅")
    except Exception as e:
        print(f"  [ERROR] Server not reachable: {e}")
        print(f"  Start it with: uvicorn server.app:app --host 0.0.0.0 --port 8000")
        return

    # reset
    print(f"\n--- RESET ---")
    r = requests.post(
        f"{base_url}/reset",
        json={"difficulty": difficulty},
        timeout=30,
    )
    obs = r.json()
    print(f"  Episode ID    : {obs['episode_id']}")
    print(f"  Orders rows   : {obs['total_rows']}")
    print(f"  Items rows    : {len(obs['order_items_profile'])}")
    print(f"  DQ Score      : {obs['dq_score']['overall']:.3f}")
    print(f"  RI Score      : {obs['referential_integrity_score']:.3f}")
    print(f"  Orphans       : {obs['orphaned_items_count']}")
    print(f"  Issues left   : {obs['estimated_remaining_issues']}")

    print(f"\n  Column Health:")
    for col in obs["columns"]:
        health = col["column_health"]
        marker = "⚠️ " if health < 0.9 else "✓  "
        print(f"    {marker}{col['name']:<20} health={health:.2f} "
              f"nulls={col['null_count']} "
              f"type_ok={col['type_score']:.2f}")

    if obs.get("sequencing_warnings"):
        print(f"\n  Sequencing Warnings:")
        for w in obs["sequencing_warnings"]:
            print(f"    ⚡ {w}")

    # demo action sequence
    demo_actions = [
        {"action_type": "inspect_lineage",    "col_name": "order_id"},
        {"action_type": "cascade_delete",     "key_column": "order_id"},
        {"action_type": "drop_duplicates",    "key_column": "order_id"},
        {"action_type": "inspect_column",     "col_name": "customer_id"},
        {"action_type": "cast_type",          "col_name": "customer_id", "target_dtype": "int"},
        {"action_type": "standardize_values", "col_name": "category"},
        {"action_type": "reject_rows",        "col_name": "rating",       "condition": "out_of_range"},
        {"action_type": "submit"},
    ]

    print(f"\n--- AGENT ACTIONS ---")
    total_reward = 0.0

    for i, action in enumerate(demo_actions, 1):
        if obs.get("done"):
            break

        r = requests.post(
            f"{base_url}/step",
            json={"difficulty": difficulty, "action": action},
            timeout=30,
        )

        if r.status_code != 200:
            print(f"  Step {i}: {action['action_type']} → [SKIPPED — {r.status_code}]")
            continue

        result = r.json()
        reward  = result.get("reward", 0.0)
        obs     = result.get("observation", obs)
        done    = result.get("done", False)
        total_reward += reward

        history = obs.get("action_history", [])
        detail  = history[-1]["detail"] if history else ""
        outcome = history[-1]["outcome"] if history else ""

        print(f"\n  Step {i}: {action['action_type']}")
        print(f"    Reward  : {reward:+.4f}  |  outcome: {outcome}")
        print(f"    Detail  : {detail}")
        print(f"    DQ Score: {obs['dq_score']['overall']:.3f}  "
              f"RI: {obs['referential_integrity_score']:.3f}  "
              f"Rows: {obs['total_rows']}")

        if obs.get("lineage_warning"):
            print(f"    ⚠️  LINEAGE: {obs['lineage_warning']}")

        if obs.get("lineage_impact"):
            impact = obs["lineage_impact"]
            print(f"    📊 IMPACT: {impact['recommendation']}")

        # grader result on submit
        info = result.get("info", {})
        if info.get("grader_result"):
            grader = info["grader_result"]
            print(f"\n--- GRADER RESULT ---")
            print(f"  {grader['summary']}")

        if done:
            break

    print(f"\n--- FINAL SUMMARY ---")
    print(f"  Final DQ Score : {obs['dq_score']['overall']:.3f}")
    print(f"  RI Score       : {obs['referential_integrity_score']:.3f}")
    print(f"  Rows retained  : {obs['total_rows']} / {obs['original_rows']}")
    print(f"  Total Reward   : {total_reward:+.4f}")
    passed = obs["dq_score"]["overall"] >= 0.85
    print(f"  Result         : {'PASSED ✅' if passed else 'FAILED ❌'}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data Quality Triage Agent Demo")
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000",
        help="Environment server URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--difficulty",
        type=str,
        default="hard",
        choices=["easy", "medium", "hard"],
        help="Task difficulty (default: hard)",
    )
    args = parser.parse_args()
    demo(base_url=args.url, difficulty=args.difficulty)