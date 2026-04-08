"""
environment.py — Data Quality Triage Agent
Core environment logic. Implements reset(), step(), state().
No server here — pure Python. Test this directly before wiring to FastAPI.
"""

from __future__ import annotations
import uuid
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from rapidfuzz import process, fuzz

from dataset_generator import (
    generate_episode,
    TABLE_SCHEMA,
    ORDER_ITEMS_SCHEMA,
    TASK_CONFIGS,
)
from models import (
    ActionHistoryEntry,
    ColumnProfile,
    DqTriageObservation,
    DQScoreBreakdown,
    GraderResult,
    LineageImpact,
    StepResult,
    InspectColumnAction,
    InspectLineageAction,
    FillNullAction,
    CastTypeAction,
    DropDuplicatesAction,
    RejectRowsAction,
    StandardizeValuesAction,
    FlagColumnAction,
    CascadeDeleteAction,
    SubmitAction,
    DqTriageAction,
)

# ---------------------------------------------------------------------------
# Reward weights — updated to include referential integrity dimension
# ---------------------------------------------------------------------------

DIMENSION_WEIGHTS = {
    "null_score":                  0.25,
    "type_score":                  0.20,
    "duplicate_score":             0.15,
    "range_score":                 0.12,
    "consistency_score":           0.08,
    "referential_integrity_score": 0.20,
}

# Reward constants
INFO_GAIN_REWARD        =  0.05
NOVEL_ACTION_BONUS      =  0.02
SEQUENCING_BONUS        =  0.05
REDUNDANT_PENALTY       = -0.05
PRECONDITION_PENALTY    = -0.05
CONDITION_MISMATCH      = -0.10
LATE_STEP_PENALTY       = -0.01
EARLY_SUBMIT_PENALTY    = -0.40
RETENTION_THRESHOLD     =  0.85
RETENTION_PENALTY_SCALE = -1.50
PASSING_THRESHOLD       =  0.85
LINEAGE_ORPHAN_PENALTY  = -0.05   # per pct of items orphaned by a destructive action

# ---------------------------------------------------------------------------
# Score Calculator
# Computes per-column and overall DQ scores from current df state
# ---------------------------------------------------------------------------

class ScoreCalculator:
    """
    Computes DQ scores by comparing the current dirty_df
    against the TABLE_SCHEMA rules.
    All scores are 0.0 (broken) to 1.0 (perfect).
    """

    def compute_column_profile(
        self,
        df: pd.DataFrame,
        col: str,
        schema: Dict,
        original_rows: int,
        col_state: Dict,        # tracks agent interaction state per column
    ) -> ColumnProfile:
        series = df[col]
        total = len(df)
        col_schema = schema[col]

        # --- null stats ---
        null_count = int(series.isna().sum())
        null_pct = null_count / total if total > 0 else 0.0
        null_score = 1.0
        if col_schema["is_required"] and null_count > 0:
            null_score = max(0.0, 1.0 - (null_pct * 2))   # penalize heavily

        # --- type stats ---
        expected_dtype = col_schema["dtype"]
        current_dtype = str(series.dtype)
        type_score = self._compute_type_score(series, expected_dtype, current_dtype)
        has_type_error = type_score < 0.95

        # --- duplicate stats (only meaningful for primary key) ---
        duplicate_count = int(df.duplicated(subset=[col]).sum())
        duplicate_pct = duplicate_count / total if total > 0 else 0.0
        duplicate_score = 1.0 - duplicate_pct if col_schema.get("is_primary_key") else 1.0

        # --- range stats ---
        out_of_range_count = 0
        out_of_range_pct = 0.0
        range_score = 1.0
        min_val = col_schema.get("min_value")
        max_val = col_schema.get("max_value")

        if min_val is not None or max_val is not None:
            numeric_series = pd.to_numeric(series, errors="coerce").dropna()
            if len(numeric_series) > 0:
                violations = 0
                if min_val is not None:
                    violations += int((numeric_series < min_val).sum())
                if max_val is not None:
                    violations += int((numeric_series > max_val).sum())
                out_of_range_count = violations
                out_of_range_pct = violations / total
                range_score = max(0.0, 1.0 - (out_of_range_pct * 2))

        # --- categorical stats ---
        invalid_category_count = 0
        invalid_category_pct = 0.0
        consistency_score = 1.0
        categories = col_schema.get("categories")
        top_values = series.dropna().value_counts().head(5).index.tolist()

        if categories:
            invalid_mask = ~series.isin(categories) & series.notna()
            invalid_category_count = int(invalid_mask.sum())
            invalid_category_pct = invalid_category_count / total
            consistency_score = max(0.0, 1.0 - (invalid_category_pct * 2))

        # --- column health = weighted average ---
        column_health = (
            null_score        * DIMENSION_WEIGHTS["null_score"] +
            type_score        * DIMENSION_WEIGHTS["type_score"] +
            duplicate_score   * DIMENSION_WEIGHTS["duplicate_score"] +
            range_score       * DIMENSION_WEIGHTS["range_score"] +
            consistency_score * DIMENSION_WEIGHTS["consistency_score"]
        )

        return ColumnProfile(
            name=col,
            current_dtype=current_dtype,
            expected_dtype=expected_dtype,
            is_required=col_schema["is_required"],
            null_count=null_count,
            null_pct=round(null_pct, 4),
            duplicate_count=duplicate_count,
            duplicate_pct=round(duplicate_pct, 4),
            min_value=pd.to_numeric(series, errors="coerce").dropna().min()
                if len(series.dropna()) > 0 else None,
            max_value=pd.to_numeric(series, errors="coerce").dropna().max()
                if len(series.dropna()) > 0 else None,
            out_of_range_count=out_of_range_count,
            out_of_range_pct=round(out_of_range_pct, 4),
            unique_count=int(series.nunique()),
            top_values=[str(v) for v in top_values],
            invalid_category_count=invalid_category_count,
            invalid_category_pct=round(invalid_category_pct, 4),
            null_score=round(null_score, 4),
            type_score=round(type_score, 4),
            range_score=round(range_score, 4),
            consistency_score=round(consistency_score, 4),
            duplicate_score=round(duplicate_score, 4),
            column_health=round(column_health, 4),
            has_type_error=has_type_error,
            type_fixed=col_state.get("type_fixed", False),
            is_flagged=col_state.get("is_flagged", False),
            flag_reason=col_state.get("flag_reason", None),
            was_inspected=col_state.get("was_inspected", False),
        )

    def _compute_type_score(
        self, series: pd.Series, expected: str, current: str
        ) -> float:
        dtype_map = {
            "int":      ["int64", "int32", "int16", "int8", "Int64"],
            "float":    ["float64", "float32"],
            "str":      ["object", "str", "string"],
            "bool":     ["bool"],
            "datetime": ["datetime64[ns]"],
        }
        # also normalize current dtype — pandas sometimes reports
        # string columns as "object" and sometimes as "str"
        current_normalized = str(series.dtype)

        expected_dtypes = dtype_map.get(expected, [])
        if current_normalized in expected_dtypes or current in expected_dtypes:
            return 1.0

        # partial credit: numeric stored as object but values are parseable
        if expected in ("int", "float") and current_normalized == "object":
            parseable = pd.to_numeric(series, errors="coerce").notna().mean()
            return round(float(parseable) * 0.7, 4)

        return 0.0

    def compute_dq_breakdown(
        self,
        df: pd.DataFrame,
        schema: Dict,
        original_rows: int,
        col_profiles: List[ColumnProfile],
        ri_score: float = 1.0,
    ) -> DQScoreBreakdown:
        null_scores        = [p.null_score for p in col_profiles
                            if schema[p.name]["is_required"]]
        type_scores        = [p.type_score for p in col_profiles]
        range_scores       = [p.range_score for p in col_profiles
                            if schema[p.name].get("min_value") is not None]
        consistency_scores = [p.consistency_score for p in col_profiles
                            if schema[p.name].get("categories")]
        pk_profiles        = [p for p in col_profiles
                            if schema[p.name].get("is_primary_key")]
        dup_scores         = [p.duplicate_score for p in pk_profiles]

        avg = lambda lst: round(float(np.mean(lst)), 4) if lst else 1.0

        null_score        = avg(null_scores)
        type_score        = avg(type_scores)
        duplicate_score   = avg(dup_scores)
        range_score       = avg(range_scores)
        consistency_score = avg(consistency_scores)
        retention         = round(len(df) / original_rows, 4) if original_rows > 0 else 1.0

        overall = round(
            null_score        * DIMENSION_WEIGHTS["null_score"] +
            type_score        * DIMENSION_WEIGHTS["type_score"] +
            duplicate_score   * DIMENSION_WEIGHTS["duplicate_score"] +
            range_score       * DIMENSION_WEIGHTS["range_score"] +
            consistency_score * DIMENSION_WEIGHTS["consistency_score"] +
            ri_score          * DIMENSION_WEIGHTS["referential_integrity_score"],
            4
        )

        return DQScoreBreakdown(
            null_score=null_score,
            type_score=type_score,
            duplicate_score=duplicate_score,
            range_score=range_score,
            consistency_score=consistency_score,
            referential_integrity_score=round(ri_score, 4),
            overall=overall,
            row_retention_rate=retention,
        )
    
    def compute_referential_integrity(
        self,
        orders_df: pd.DataFrame,
        items_df: pd.DataFrame,
    ) -> Tuple[float, int]:
        if items_df is None or len(items_df) == 0:
            return 1.0, 0

        valid_order_ids = set(orders_df["order_id"].dropna().astype(int).tolist())
        items_order_ids = items_df["order_id"].dropna()

        orphan_mask  = ~items_order_ids.isin(valid_order_ids)
        orphan_count = int(orphan_mask.sum())
        total_items  = len(items_df)

        ri_score = round(
            1.0 - (orphan_count / total_items) if total_items > 0 else 1.0,
            4
        )
        return ri_score, orphan_count


# ---------------------------------------------------------------------------
# Main Environment Class
# ---------------------------------------------------------------------------

class DQTriageEnvironment:
    """
    The Data Quality Triage Environment.

    Implements the three OpenEnv required methods:
        reset()  → starts a fresh episode
        step()   → applies one agent action, returns reward + observation
        state()  → returns current raw state for debugging
    """

    def __init__(self, difficulty: str = "easy"):
        assert difficulty in ("easy", "medium", "hard"), \
            f"difficulty must be easy/medium/hard, got {difficulty}"
        self.difficulty  = difficulty
        self.calculator  = ScoreCalculator()

        # orders table state
        self._df: Optional[pd.DataFrame]              = None
        self._clean_df: Optional[pd.DataFrame]        = None

        # order_items table state — NEW
        self._items_df: Optional[pd.DataFrame]        = None
        self._clean_items_df: Optional[pd.DataFrame]  = None
        self._items_schema: Optional[Dict]            = None
        self._lineage_map: Optional[Dict]             = None

        # episode metadata
        self._problem_manifest: Optional[List[Dict]]  = None
        self._schema: Optional[Dict]                  = None
        self._config: Optional[Dict]                  = None
        self._episode_id: Optional[str]               = None
        self._primary_key: Optional[str]              = None
        self._original_rows: Optional[int]            = None
        self._original_items_rows: Optional[int]      = None

        # episode state
        self._step: int                               = 0
        self._done: bool                              = False
        self._done_reason: Optional[str]              = None
        self._action_history: List[ActionHistoryEntry] = []
        self._actions_used: List[str]                 = []
        self._col_state: Dict[str, Dict]              = {}
        self._initial_col_scores: Dict[str, Dict]     = {}

        # lineage state — NEW
        self._last_lineage_warning: Optional[str]     = None
        self._last_lineage_impact: Optional[LineageImpact] = None

    # -----------------------------------------------------------------------
    # reset()
    # -----------------------------------------------------------------------

    def reset(self) -> DqTriageObservation:
        """Start a fresh episode with two linked tables."""
        episode = generate_episode(self.difficulty)

        self._df                  = episode["dirty_orders_df"].copy()
        self._clean_df            = episode["clean_orders_df"].copy()
        self._items_df            = episode["dirty_items_df"].copy()
        self._clean_items_df      = episode["clean_items_df"].copy()
        self._items_schema        = episode["items_schema"]
        self._lineage_map         = episode["lineage_map"]
        self._problem_manifest    = episode["problem_manifest"]
        self._schema              = episode["orders_schema"]
        self._config              = episode["config"]
        self._episode_id          = episode["episode_id"]
        self._primary_key         = episode["primary_key"]
        self._original_rows       = len(self._df)
        self._original_items_rows = len(self._items_df)
        self._step                = 0
        self._done                = False
        self._done_reason         = None
        self._action_history      = []
        self._actions_used        = []
        self._last_lineage_warning = None
        self._last_lineage_impact  = None

        self._col_state = {
            col: {
                "is_flagged":      False,
                "flag_reason":     None,
                "was_inspected":   False,
                "type_fixed":      False,
            }
            for col in self._schema
        }

        profiles = self._build_all_profiles()
        self._initial_col_scores = {
            p.name: {
                "null_score":        p.null_score,
                "type_score":        p.type_score,
                "range_score":       p.range_score,
                "consistency_score": p.consistency_score,
                "duplicate_score":   p.duplicate_score,
            }
            for p in profiles
        }

        return self._build_observation(profiles)

    # -----------------------------------------------------------------------
    # step()
    # -----------------------------------------------------------------------

    def step(self, action: DqTriageAction) -> StepResult:
        """Apply one action. Return updated observation, reward, done, info."""
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        self._step += 1

        # dispatch to the right handler
        action_type = action.action_type
        handlers = {
            "inspect_column":     self._handle_inspect_column,
            "fill_null":          self._handle_fill_null,
            "cast_type":          self._handle_cast_type,
            "drop_duplicates":    self._handle_drop_duplicates,
            "reject_rows":        self._handle_reject_rows,
            "standardize_values": self._handle_standardize_values,
            "flag_column":        self._handle_flag_column,
            "inspect_lineage":    self._handle_inspect_lineage,     
            "cascade_delete":     self._handle_cascade_delete,       
            "submit":             self._handle_submit,
        }

        handler = handlers.get(action_type)
        if not handler:
            raise ValueError(f"Unknown action type: {action_type}")

        reward, outcome, detail, info = handler(action)

        # late step penalty — discourages infinite inspection loops
        if self._step > 10:
            late_penalty = LATE_STEP_PENALTY
            reward += late_penalty
            info["late_step_penalty"] = late_penalty

        # novel action bonus — first time using this action type
        if action_type not in self._actions_used and action_type != "submit":
            reward += NOVEL_ACTION_BONUS
            info["novel_action_bonus"] = NOVEL_ACTION_BONUS
            self._actions_used.append(action_type)

        # record in history
        target_col = getattr(action, "col_name", None) or getattr(action, "key_column", None)
        self._action_history.append(ActionHistoryEntry(
            step=self._step,
            action_type=action_type,
            target_column=target_col,
            outcome=outcome,
            reward_received=round(reward, 4),
            detail=detail,
        ))

        # check if max steps reached
        if self._step >= self._config["max_steps"] and not self._done:
            self._done = True
            self._done_reason = "max_steps_reached"

        profiles = self._build_all_profiles()
        obs = self._build_observation(profiles)
        info["step"] = self._step
        info["total_reward_this_step"] = round(reward, 4)

        return StepResult(
            observation=obs,
            reward=round(reward, 4),
            done=self._done,
            info=info,
        )

    # -----------------------------------------------------------------------
    # state()
    # -----------------------------------------------------------------------

    def state(self) -> Dict[str, Any]:
        """Return raw internal state for debugging and /state endpoint."""
        if self._df is None:
            return {"status": "not_initialized"}

        ri_score, orphan_count = self.calculator.compute_referential_integrity(
            self._df, self._items_df
        )

        return {
            "episode_id":          self._episode_id,
            "difficulty":          self.difficulty,
            "step":                self._step,
            "done":                self._done,
            "done_reason":         self._done_reason,
            "orders_rows":         len(self._df),
            "original_orders_rows": self._original_rows,
            "items_rows":          len(self._items_df),
            "original_items_rows": self._original_items_rows,
            "referential_integrity_score": ri_score,
            "orphaned_items_count": orphan_count,
            "problem_manifest":    self._problem_manifest,
            "actions_used":        self._actions_used,
            "orders_head":         self._df.head(3).to_dict(),
            "items_head":          self._items_df.head(5).to_dict(),
        }

    # -----------------------------------------------------------------------
    # Action Handlers
    # Each returns: (reward, outcome, detail, info_dict)
    # -----------------------------------------------------------------------

    def _handle_inspect_column(self, action: InspectColumnAction):
        col = action.col_name
        if col not in self._schema:
            return (PRECONDITION_PENALTY, "failed",
                    f"Column '{col}' does not exist", {})

        self._col_state[col]["was_inspected"] = True
        info = {"action": "inspect_column", "column": col}

        # info gain reward — only if column is actually sick
        col_is_sick = self._column_has_problem(col)
        if col_is_sick and not self._col_state[col].get("inspect_rewarded"):
            self._col_state[col]["inspect_rewarded"] = True
            reward = INFO_GAIN_REWARD
            detail = f"Column '{col}' has real problems — good investigation"
        else:
            reward = 0.0
            detail = f"Column '{col}' inspected — no new information gained"

        return (reward, "success", detail, info)

    def _handle_fill_null(self, action: FillNullAction):
        col = action.col_name
        strategy = action.strategy
        info = {"action": "fill_null", "column": col, "strategy": strategy}

        if col not in self._schema:
            return (PRECONDITION_PENALTY, "failed", f"Column '{col}' does not exist", info)

        null_count = int(self._df[col].isna().sum())
        if null_count == 0:
            return (REDUNDANT_PENALTY, "no_effect",
                    f"Column '{col}' has no nulls — wasted action", info)

        # sequencing check — penalize fill_null before cast_type
        if self._col_state[col].get("has_type_error_at_start") and \
           not self._col_state[col].get("type_fixed"):
            # still give partial reward but halved + emit warning
            info["sequencing_warning"] = (
                f"Type errors exist in '{col}' — fix type before filling nulls"
            )
            reward_multiplier = 0.5
        else:
            reward_multiplier = 1.0
            # sequencing bonus — they fixed type first
            if self._col_state[col].get("type_fixed"):
                info["sequencing_bonus"] = SEQUENCING_BONUS

        # score before
        score_before = self._col_null_score(col)

        # apply the fix
        self._apply_fill_null(col, strategy)

        # score after
        score_after = self._col_null_score(col)
        delta = score_after - score_before

        if delta <= 0:
            reward = REDUNDANT_PENALTY
            outcome = "no_effect"
            detail = f"fill_null on '{col}' with {strategy} made no improvement"
        else:
            base_reward = delta * DIMENSION_WEIGHTS["null_score"] * 3
            reward = base_reward * reward_multiplier
            if reward_multiplier < 1.0:
                reward += SEQUENCING_BONUS if self._col_state[col].get("type_fixed") else 0
            else:
                reward += info.get("sequencing_bonus", 0)
            outcome = "success"
            filled = null_count - int(self._df[col].isna().sum())
            detail = f"Filled {filled} nulls in '{col}' using {strategy}"

        info["score_delta"] = round(delta, 4)
        return (round(reward, 4), outcome, detail, info)
    
    def _apply_fill_null(self, col: str, strategy: str):
        """Safely apply a fill_null strategy to a column."""
        series = self._df[col]
        try:
            if strategy == "mean":
                val = pd.to_numeric(series, errors="coerce").mean()
                self._df[col] = pd.to_numeric(series, errors="coerce").fillna(val)

            elif strategy == "median":
                val = pd.to_numeric(series, errors="coerce").median()
                self._df[col] = pd.to_numeric(series, errors="coerce").fillna(val)

            elif strategy == "mode":
                mode_vals = series.mode()
                val = mode_vals.iloc[0] if len(mode_vals) > 0 else "unknown"
                self._df[col] = series.fillna(val)

            elif strategy == "constant_zero":
                # numeric columns → 0, string columns → "unknown"
                if pd.api.types.is_numeric_dtype(series):
                    self._df[col] = series.fillna(0)
                else:
                    self._df[col] = series.fillna("unknown")

            elif strategy == "drop_rows":
                self._df = self._df[self._df[col].notna()].reset_index(drop=True)

        except Exception:
            # safe fallback — mode works on any dtype
            try:
                mode_vals = series.mode()
                val = mode_vals.iloc[0] if len(mode_vals) > 0 else "unknown"
                self._df[col] = series.fillna(val)
            except Exception:
                pass

    def _handle_cast_type(self, action: CastTypeAction):
        col = action.col_name
        target = action.target_dtype
        info = {"action": "cast_type", "column": col, "target_dtype": target}

        if col not in self._schema:
            return (PRECONDITION_PENALTY, "failed", f"Column '{col}' does not exist", info)

        expected = self._schema[col]["dtype"]
        score_before = self._col_type_score(col)

        if score_before >= 0.95:
            return (REDUNDANT_PENALTY, "no_effect",
                    f"Column '{col}' dtype already correct — wasted action", info)

        # attempt the cast
        total_before = len(self._df)
        self._df[col] = pd.to_numeric(
            self._df[col], errors="coerce"
        ) if target in ("int", "float") else self._df[col].astype(str, errors="ignore")

        if target == "int":
            self._df[col] = self._df[col].astype("Int64")   # nullable int
        elif target == "float":
            self._df[col] = self._df[col].astype(float)

        self._col_state[col]["type_fixed"] = True

        score_after = self._col_type_score(col)
        delta = score_after - score_before
        new_nulls = int(self._df[col].isna().sum())

        reward = delta * DIMENSION_WEIGHTS["type_score"] * 4
        outcome = "success" if delta > 0.3 else "partial"
        detail = (
            f"Cast '{col}' to {target}. "
            f"Type score {score_before:.2f} → {score_after:.2f}. "
            f"New nulls introduced: {new_nulls}"
        )

        info["score_delta"] = round(delta, 4)
        info["new_nulls_introduced"] = new_nulls
        return (round(reward, 4), outcome, detail, info)

    def _handle_drop_duplicates(self, action: DropDuplicatesAction):
        key = action.key_column
        info = {"action": "drop_duplicates", "key_column": key}

        if key not in self._schema:
            return (PRECONDITION_PENALTY, "failed", f"Column '{key}' does not exist", info)

        dupe_count = int(self._df.duplicated(subset=[key]).sum())
        if dupe_count == 0:
            return (REDUNDANT_PENALTY, "no_effect",
                    f"No duplicates on '{key}' — wasted action", info)

        before = len(self._df)
        self._df = self._df.drop_duplicates(subset=[key], keep="first").reset_index(drop=True)
        after = len(self._df)
        removed = before - after

        score_delta = removed / before
        reward = score_delta * DIMENSION_WEIGHTS["duplicate_score"] * 4

        detail = f"Removed {removed} duplicate rows on '{key}'"
        info["rows_removed"] = removed
        info["score_delta"] = round(score_delta, 4)

        # lineage impact check — did we orphan any order_items?
        ri_score, orphan_count = self.calculator.compute_referential_integrity(
            self._df, self._items_df
        )
        if orphan_count > 0:
            orphan_pct = orphan_count / len(self._items_df)
            self._last_lineage_warning = (
                f"drop_duplicates on '{key}' orphaned {orphan_count} "
                f"order_items rows ({orphan_pct:.1%}). "
                f"Call cascade_delete to repair referential integrity."
            )
            lineage_penalty = LINEAGE_ORPHAN_PENALTY * orphan_pct * 10
            reward += lineage_penalty
            info["lineage_warning"]  = self._last_lineage_warning
            info["lineage_penalty"]  = round(lineage_penalty, 4)
            info["orphaned_items"]   = orphan_count
        else:
            self._last_lineage_warning = None

        return (round(reward, 4), "success", detail, info)

    def _handle_reject_rows(self, action: RejectRowsAction):
        col = action.col_name
        condition = action.condition
        info = {"action": "reject_rows", "column": col, "condition": condition}

        if col not in self._schema:
            return (CONDITION_MISMATCH, "failed", f"Column '{col}' does not exist", info)

        schema = self._schema[col]
        before = len(self._df)

        # validate condition actually applies — anti-gaming check
        if condition == "out_of_range":
            min_v = schema.get("min_value")
            max_v = schema.get("max_value")
            if min_v is None and max_v is None:
                return (CONDITION_MISMATCH, "failed",
                        f"Column '{col}' has no range constraints — condition invalid", info)
            num = pd.to_numeric(self._df[col], errors="coerce")
            mask = pd.Series(False, index=self._df.index)
            if min_v is not None:
                mask |= (num < min_v)
            if max_v is not None:
                mask |= (num > max_v)
            if mask.sum() == 0:
                return (CONDITION_MISMATCH, "failed",
                        f"No out-of-range values in '{col}' — condition not violated", info)
            score_before = self._col_range_score(col)
            self._df = self._df[~mask].reset_index(drop=True)

        elif condition == "null":
            if self._df[col].isna().sum() == 0:
                return (CONDITION_MISMATCH, "failed",
                        f"No nulls in '{col}' — condition not violated", info)
            if not schema["is_required"]:
                return (CONDITION_MISMATCH, "failed",
                        f"Column '{col}' allows nulls — rejecting null rows is incorrect", info)
            score_before = self._col_null_score(col)
            self._df = self._df[self._df[col].notna()].reset_index(drop=True)

        elif condition == "invalid_category":
            categories = schema.get("categories")
            if not categories:
                return (CONDITION_MISMATCH, "failed",
                        f"Column '{col}' has no category constraints", info)
            invalid_mask = ~self._df[col].isin(categories) & self._df[col].notna()
            if invalid_mask.sum() == 0:
                return (CONDITION_MISMATCH, "failed",
                        f"No invalid categories in '{col}'", info)
            score_before = self._col_consistency_score(col)
            self._df = self._df[~invalid_mask].reset_index(drop=True)

        after = len(self._df)
        removed = before - after
        retention = after / self._original_rows

        # retention penalty — anti-gaming
        retention_penalty = 0.0
        if retention < RETENTION_THRESHOLD:
            retention_penalty = RETENTION_PENALTY_SCALE * (RETENTION_THRESHOLD - retention)
            info["retention_penalty"] = round(retention_penalty, 4)
            info["retention_rate"] = round(retention, 4)

        score_delta = (before - after) / before if before > 0 else 0
        dim_weight = {
            "out_of_range":      DIMENSION_WEIGHTS["range_score"],
            "null":              DIMENSION_WEIGHTS["null_score"],
            "invalid_category":  DIMENSION_WEIGHTS["consistency_score"],
        }[condition]

        reward = (score_delta * dim_weight * 3) + retention_penalty
        detail = (
            f"Rejected {removed} rows from '{col}' where condition='{condition}'. "
            f"Retention: {retention:.1%}"
        )
        info["rows_removed"] = removed

        # lineage impact check
        ri_score, orphan_count = self.calculator.compute_referential_integrity(
            self._df, self._items_df
        )
        if orphan_count > 0:
            orphan_pct = orphan_count / len(self._items_df)
            self._last_lineage_warning = (
                f"reject_rows on '{col}' orphaned {orphan_count} "
                f"order_items rows ({orphan_pct:.1%}). "
                f"Call cascade_delete to repair referential integrity."
            )
            lineage_penalty = LINEAGE_ORPHAN_PENALTY * orphan_pct * 10
            reward += lineage_penalty
            info["lineage_warning"] = self._last_lineage_warning
            info["lineage_penalty"] = round(lineage_penalty, 4)
            info["orphaned_items"]  = orphan_count
        else:
            self._last_lineage_warning = None

        return (round(reward, 4), "success", detail, info)

    def _handle_standardize_values(self, action: StandardizeValuesAction):
        col = action.col_name
        info = {"action": "standardize_values", "column": col}

        if col not in self._schema:
            return (PRECONDITION_PENALTY, "failed", f"Column '{col}' does not exist", info)

        categories = self._schema[col].get("categories")
        if not categories:
            return (PRECONDITION_PENALTY, "failed",
                    f"Column '{col}' has no defined categories — cannot standardize", info)

        invalid_count_before = int(
            (~self._df[col].isin(categories) & self._df[col].notna()).sum()
        )
        if invalid_count_before == 0:
            return (REDUNDANT_PENALTY, "no_effect",
                    f"Column '{col}' categories already clean", info)

        score_before = self._col_consistency_score(col)

        # fuzzy match each invalid value to the nearest canonical category
        def standardize(val):
            if pd.isna(val) or val in categories:
                return val
            match, score, _ = process.extractOne(
                str(val), categories, scorer=fuzz.ratio
            )
            return match if score >= 60 else val   # threshold: 60% similarity

        self._df[col] = self._df[col].apply(standardize)

        score_after = self._col_consistency_score(col)
        delta = score_after - score_before
        fixed = invalid_count_before - int(
            (~self._df[col].isin(categories) & self._df[col].notna()).sum()
        )

        reward = delta * DIMENSION_WEIGHTS["consistency_score"] * 4
        detail = f"Standardized {fixed} values in '{col}' to canonical categories"
        info["score_delta"] = round(delta, 4)
        info["values_fixed"] = fixed
        return (round(reward, 4), "success", detail, info)

    def _handle_flag_column(self, action: FlagColumnAction):
        col = action.col_name
        if col not in self._schema:
            return (PRECONDITION_PENALTY, "failed", f"Column '{col}' does not exist", {})

        self._col_state[col]["is_flagged"] = True
        self._col_state[col]["flag_reason"] = action.reason
        detail = f"Column '{col}' flagged: {action.reason}"
        return (0.0, "success", detail, {"action": "flag_column", "column": col})
    
    def _handle_inspect_lineage(self, action: InspectLineageAction):
        """
        Show the agent how many order_items would be orphaned
        if it took a destructive action on the given orders column.
        """
        col  = action.col_name
        info = {"action": "inspect_lineage", "column": col}

        if col not in self._schema:
            return (PRECONDITION_PENALTY, "failed",
                    f"Column '{col}' does not exist in orders", info)

        # compute current RI state
        ri_score, current_orphans = self.calculator.compute_referential_integrity(
            self._df, self._items_df
        )

        # estimate how many orders rows might be deleted by a future action
        # (duplicates or out-of-range rows on this column)
        dup_count  = int(self._df.duplicated(subset=[col]).sum())
        schema     = self._schema[col]
        min_v      = schema.get("min_value")
        max_v      = schema.get("max_value")
        range_violations = 0
        if min_v is not None or max_v is not None:
            num = pd.to_numeric(self._df[col], errors="coerce")
            if min_v is not None:
                range_violations += int((num < min_v).sum())
            if max_v is not None:
                range_violations += int((num > max_v).sum())

        orders_at_risk = dup_count + range_violations

        # estimate orphans — each at-risk order has items in lineage map
        orphans_if_deleted = 0
        at_risk_order_ids  = []

        if dup_count > 0:
            dupes = self._df[self._df.duplicated(subset=[col], keep="first")]
            at_risk_order_ids += dupes["order_id"].tolist() \
                if "order_id" in dupes.columns else []

        for oid in at_risk_order_ids:
            orphans_if_deleted += len(self._lineage_map.get(oid, []))

        orphan_pct = round(
            orphans_if_deleted / len(self._items_df)
            if len(self._items_df) > 0 else 0.0,
            4
        )

        if orphan_pct > 0.05:
            recommendation = (
                f"WARNING: deleting rows on '{col}' will orphan "
                f"~{orphans_if_deleted} order_items rows ({orphan_pct:.1%}). "
                f"Plan to call cascade_delete after."
            )
        else:
            recommendation = (
                f"Safe to proceed — minimal downstream impact on order_items."
            )

        impact = LineageImpact(
            col_name=col,
            orders_rows_at_risk=orders_at_risk,
            order_items_rows_orphaned=orphans_if_deleted,
            orphan_pct=orphan_pct,
            current_orphan_count=current_orphans,
            recommendation=recommendation,
        )

        self._last_lineage_impact = impact

        # info gain reward if there is real downstream impact
        reward = INFO_GAIN_REWARD if orphans_if_deleted > 0 else 0.0
        detail = recommendation
        info["lineage_impact"] = impact.model_dump()

        return (reward, "success", detail, info)


    def _handle_cascade_delete(self, action: CascadeDeleteAction):
        """
        Remove orphaned order_items rows — those whose order_id
        no longer exists in the current orders table.
        """
        key  = action.key_column
        info = {"action": "cascade_delete", "key_column": key}

        if self._items_df is None or len(self._items_df) == 0:
            return (PRECONDITION_PENALTY, "failed",
                    "No order_items table loaded", info)

        ri_before, orphans_before = self.calculator.compute_referential_integrity(
            self._df, self._items_df
        )

        if orphans_before == 0:
            return (REDUNDANT_PENALTY, "no_effect",
                    "No orphaned order_items to delete — cascade_delete not needed", info)

        # remove orphaned rows
        valid_order_ids = set(self._df["order_id"].dropna().astype(int).tolist())
        before_count    = len(self._items_df)
        self._items_df  = self._items_df[
            self._items_df["order_id"].isin(valid_order_ids)
        ].reset_index(drop=True)
        after_count     = len(self._items_df)
        removed         = before_count - after_count

        ri_after, orphans_after = self.calculator.compute_referential_integrity(
            self._df, self._items_df
        )

        # retention check on items table
        items_retention = after_count / self._original_items_rows \
            if self._original_items_rows > 0 else 1.0
        retention_penalty = 0.0
        if items_retention < RETENTION_THRESHOLD:
            retention_penalty = RETENTION_PENALTY_SCALE * \
                (RETENTION_THRESHOLD - items_retention)
            info["items_retention_penalty"] = round(retention_penalty, 4)

        delta  = ri_after - ri_before
        reward = (delta * DIMENSION_WEIGHTS["referential_integrity_score"] * 4) \
                + retention_penalty

        # clear the lineage warning since orphans are now fixed
        self._last_lineage_warning = None

        detail = (
            f"Cascade deleted {removed} orphaned order_items rows. "
            f"RI score {ri_before:.3f} → {ri_after:.3f}"
        )
        info["rows_removed"]  = removed
        info["ri_score_delta"] = round(delta, 4)

        return (round(reward, 4), "success", detail, info)

    def _handle_submit(self, action: SubmitAction):
        """Run the terminal grader and end the episode."""
        self._done = True
        self._done_reason = "submitted"

        grader_result = self._run_grader()
        terminal_reward = grader_result.terminal_reward

        info = {
            "action":           "submit",
            "grader_result":    grader_result.model_dump(),
            "terminal_reward":  terminal_reward,
        }

        return (terminal_reward, "success", grader_result.summary, info)

    # -----------------------------------------------------------------------
    # Grader
    # -----------------------------------------------------------------------

    def _run_grader(self) -> GraderResult:
        """Compare cleaned data against ground truth. Includes RI dimension."""
        profiles  = self._build_all_profiles()
        ri_score, orphan_count = self.calculator.compute_referential_integrity(
            self._df, self._items_df
        )
        breakdown = self.calculator.compute_dq_breakdown(
            self._df, self._schema, self._original_rows,
            profiles, ri_score=ri_score
        )

        # regression detection
        regression_count = 0
        for col, initial in self._initial_col_scores.items():
            current = next((p for p in profiles if p.name == col), None)
            if current is None:
                continue
            for dim in ("null_score", "type_score", "range_score",
                        "consistency_score", "duplicate_score"):
                if getattr(current, dim) < initial[dim] - 0.1:
                    regression_count += 1
                    break

        final_dq  = breakdown.overall
        retention = breakdown.row_retention_rate

        base_reward       = (final_dq ** 2) * 2.0
        early_penalty     = EARLY_SUBMIT_PENALTY if self._step < 4 else 0.0
        retention_penalty = 0.0
        if retention < RETENTION_THRESHOLD:
            retention_penalty = RETENTION_PENALTY_SCALE * \
                (RETENTION_THRESHOLD - retention)

        terminal_reward = base_reward + early_penalty + retention_penalty
        passed          = final_dq >= PASSING_THRESHOLD

        summary = (
            f"{'PASSED' if passed else 'FAILED'} | "
            f"DQ: {final_dq:.3f} | "
            f"RI: {ri_score:.3f} | "
            f"Orphans: {orphan_count} | "
            f"Reward: {terminal_reward:.3f} | "
            f"Retention: {retention:.1%} | "
            f"Regressions: {regression_count}"
        )

        return GraderResult(
            null_score=breakdown.null_score,
            type_score=breakdown.type_score,
            duplicate_score=breakdown.duplicate_score,
            range_score=breakdown.range_score,
            consistency_score=breakdown.consistency_score,
            row_retention_rate=retention,
            regression_count=regression_count,
            final_dq_score=final_dq,
            terminal_reward=round(terminal_reward, 4),
            passed=passed,
            summary=summary,
        )

    # -----------------------------------------------------------------------
    # Observation Builder
    # -----------------------------------------------------------------------

    def _build_all_profiles(self) -> List[ColumnProfile]:
        return [
            self.calculator.compute_column_profile(
                self._df, col, self._schema,
                self._original_rows, self._col_state[col]
            )
            for col in self._schema
        ]

    def _build_observation(
        self, profiles: List[ColumnProfile]
    ) -> DqTriageObservation:

        # compute RI
        ri_score, orphan_count = self.calculator.compute_referential_integrity(
            self._df, self._items_df
        )

        # build order_items profiles
        items_profiles = [
            self.calculator.compute_column_profile(
                self._items_df, col, self._items_schema,
                self._original_items_rows,
                {"is_flagged": False, "flag_reason": None,
                "was_inspected": False, "type_fixed": False},
            )
            for col in self._items_schema
        ] if self._items_df is not None else []

        # overall DQ breakdown including RI
        breakdown = self.calculator.compute_dq_breakdown(
            self._df, self._schema, self._original_rows,
            profiles, ri_score=ri_score
        )

        remaining_issues = sum(1 for p in profiles if p.column_health < 0.9)
        # also count items table issues
        remaining_issues += sum(1 for p in items_profiles if p.column_health < 0.9)
        # count RI as an issue if broken
        if ri_score < 0.95:
            remaining_issues += 1

        not_inspected = [
            p.name for p in profiles
            if not self._col_state[p.name]["was_inspected"]
        ]

        # sequencing warnings
        warnings = []
        for p in profiles:
            if p.has_type_error and p.null_count > 0 and not p.type_fixed:
                warnings.append(
                    f"'{p.name}' has both type errors AND nulls — "
                    f"run cast_type before fill_null"
                )

        return DqTriageObservation(
            task_id=self.difficulty,
            step=self._step,
            max_steps=self._config["max_steps"],
            episode_id=self._episode_id,
            total_rows=len(self._df),
            original_rows=self._original_rows,
            total_columns=len(self._schema),
            primary_key_column=self._primary_key,
            columns=profiles,
            dq_score=breakdown,
            estimated_remaining_issues=remaining_issues,
            columns_not_yet_inspected=not_inspected,
            sequencing_warnings=warnings,
            action_history=self._action_history[-6:],
            actions_used_this_episode=self._actions_used,
            order_items_profile=items_profiles,
            referential_integrity_score=ri_score,
            orphaned_items_count=orphan_count,
            lineage_warning=self._last_lineage_warning,
            lineage_impact=self._last_lineage_impact,
            done=self._done,
            done_reason=self._done_reason,
        )

    # -----------------------------------------------------------------------
    # Score helpers — fast single-column score lookups
    # -----------------------------------------------------------------------

    def _col_null_score(self, col: str) -> float:
        series = self._df[col]
        if not self._schema[col]["is_required"]:
            return 1.0
        null_pct = series.isna().mean()
        return round(max(0.0, 1.0 - null_pct * 2), 4)

    def _col_type_score(self, col: str) -> float:
        return self.calculator._compute_type_score(
            self._df[col],
            self._schema[col]["dtype"],
            str(self._df[col].dtype),
        )

    def _col_range_score(self, col: str) -> float:
        schema = self._schema[col]
        min_v, max_v = schema.get("min_value"), schema.get("max_value")
        if min_v is None and max_v is None:
            return 1.0
        num = pd.to_numeric(self._df[col], errors="coerce").dropna()
        if len(num) == 0:
            return 1.0
        violations = 0
        if min_v is not None:
            violations += int((num < min_v).sum())
        if max_v is not None:
            violations += int((num > max_v).sum())
        return round(max(0.0, 1.0 - (violations / len(self._df)) * 2), 4)

    def _col_consistency_score(self, col: str) -> float:
        categories = self._schema[col].get("categories")
        if not categories:
            return 1.0
        invalid = (~self._df[col].isin(categories) & self._df[col].notna()).mean()
        return round(max(0.0, 1.0 - invalid * 2), 4)

    def _column_has_problem(self, col: str) -> bool:
        """Check if the problem manifest has any entry for this column."""
        return any(
            p["column"] == col
            for p in (self._problem_manifest or [])
        )