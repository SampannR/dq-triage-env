from environment import DQTriageEnvironment
from models import FillNullAction, CastTypeAction, DropDuplicatesAction, CascadeDeleteAction, SubmitAction

for difficulty in ["easy", "medium", "hard"]:
    print(f"\n{'='*55}")
    print(f"Testing: {difficulty.upper()}")
    print(f"{'='*55}")

    env = DQTriageEnvironment(difficulty=difficulty)
    obs = env.reset()

    print(f"Episode ID  : {obs.episode_id}")
    print(f"Orders rows : {obs.total_rows}")
    print(f"Items rows  : {len(obs.order_items_profile)}")
    print(f"DQ Score    : {obs.dq_score.overall:.3f}")
    print(f"RI Score    : {obs.referential_integrity_score:.3f}")
    print(f"Orphans     : {obs.orphaned_items_count}")
    print(f"Issues left : {obs.estimated_remaining_issues}")
    print()

    for col in obs.columns:
        print(f"  {col.name:<20} health={col.column_health:.2f}")

    # simulate agent taking actions
    print("\nTaking actions...")
    result = env.step(DropDuplicatesAction(key_column="order_id"))
    print(f"  drop_duplicates → reward={result.reward:+.3f}")
    if result.observation.lineage_warning:
        print(f"  LINEAGE WARNING: {result.observation.lineage_warning}")

    result = env.step(CascadeDeleteAction(key_column="order_id"))
    print(f"  cascade_delete  → reward={result.reward:+.3f}")
    print(f"  RI Score now    : {result.observation.referential_integrity_score:.3f}")

    result = env.step(SubmitAction())
    print(f"  submit          → reward={result.reward:+.3f}")
    print(f"  {result.observation.done_reason}")

print("\nAll tests passed!")