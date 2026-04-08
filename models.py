# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Data Quality Triage Agent Environment.
"""

from __future__ import annotations
from typing import Any, Dict, List, Literal, Optional, Union

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class ColumnProfile(Observation):
    name: str                               = Field(...,  description="Column name")
    current_dtype: str                      = Field(...,  description="Current detected dtype")
    expected_dtype: str                     = Field(...,  description="Expected dtype per table schema")
    is_required: bool                       = Field(...,  description="Whether nulls are allowed")
    null_count: int                         = Field(default=0)
    null_pct: float                         = Field(default=0.0)
    duplicate_count: int                    = Field(default=0)
    duplicate_pct: float                    = Field(default=0.0)
    min_value: Optional[Any]               = Field(default=None)
    max_value: Optional[Any]               = Field(default=None)
    out_of_range_count: int                 = Field(default=0)
    out_of_range_pct: float                 = Field(default=0.0)
    unique_count: int                       = Field(default=0)
    top_values: List[Any]                   = Field(default_factory=list)
    invalid_category_count: int             = Field(default=0)
    invalid_category_pct: float             = Field(default=0.0)
    null_score: float                       = Field(default=1.0, ge=0.0, le=1.0)
    type_score: float                       = Field(default=1.0, ge=0.0, le=1.0)
    range_score: float                      = Field(default=1.0, ge=0.0, le=1.0)
    consistency_score: float                = Field(default=1.0, ge=0.0, le=1.0)
    duplicate_score: float                  = Field(default=1.0, ge=0.0, le=1.0)
    column_health: float                    = Field(default=1.0, ge=0.0, le=1.0)
    has_type_error: bool                    = Field(default=False)
    type_fixed: bool                        = Field(default=False)
    is_flagged: bool                        = Field(default=False)
    flag_reason: Optional[str]             = Field(default=None)
    was_inspected: bool                     = Field(default=False)


class DQScoreBreakdown(Observation):
    null_score: float        = Field(default=1.0, ge=0.0, le=1.0)
    type_score: float        = Field(default=1.0, ge=0.0, le=1.0)
    duplicate_score: float   = Field(default=1.0, ge=0.0, le=1.0)
    range_score: float       = Field(default=1.0, ge=0.0, le=1.0)
    consistency_score: float = Field(default=1.0, ge=0.0, le=1.0)
    referential_integrity_score: float = Field(default=1.0, ge=0.0, le=1.0) 
    overall: float           = Field(default=1.0, ge=0.0, le=1.0)
    row_retention_rate: float = Field(default=1.0, ge=0.0, le=1.0)

class LineageImpact(Observation):
    """
    Shown to the agent when it calls inspect_lineage.
    Tells the agent exactly how many order_items rows would be
    orphaned if it took a destructive action on the orders table.
    This is the 'look before you leap' signal.
    """
    col_name: str                           = Field(..., description="Column being inspected for lineage impact")
    orders_rows_at_risk: int                = Field(..., description="How many orders rows could be deleted")
    order_items_rows_orphaned: int          = Field(..., description="How many order_items rows would become orphaned")
    orphan_pct: float                       = Field(..., description="Fraction of order_items that would be orphaned")
    current_orphan_count: int               = Field(..., description="How many order_items are already orphaned right now")
    recommendation: str                     = Field(..., description="What the agent should do next")


class ActionHistoryEntry(Observation):
    step: int                               = Field(...)
    action_type: str                        = Field(...)
    target_column: Optional[str]           = Field(default=None)
    outcome: Literal["success", "partial", "failed", "no_effect"] = Field(...)
    reward_received: float                  = Field(...)
    detail: str                             = Field(...)


# ---------------------------------------------------------------------------
# Main Observation
# ---------------------------------------------------------------------------

class DqTriageObservation(Observation):
    task_id: str                            = Field(...)
    step: int                               = Field(default=0)
    max_steps: int                          = Field(...)
    episode_id: str                         = Field(...)
    total_rows: int                         = Field(...)
    original_rows: int                      = Field(...)
    total_columns: int                      = Field(...)
    primary_key_column: str                 = Field(...)
    columns: List[ColumnProfile]            = Field(default_factory=list)
    dq_score: DQScoreBreakdown              = Field(default_factory=DQScoreBreakdown)
    estimated_remaining_issues: int         = Field(default=0)
    columns_not_yet_inspected: List[str]    = Field(default_factory=list)
    sequencing_warnings: List[str]          = Field(default_factory=list)
    order_items_profile: List[ColumnProfile]     = Field(default_factory=list, description="Column profiles for order_items table")
    referential_integrity_score: float           = Field(default=1.0, ge=0.0, le=1.0, description="Fraction of order_items with valid order_id FK")
    orphaned_items_count: int                    = Field(default=0, description="order_items rows with no matching order")
    lineage_warning: Optional[str]              = Field(default=None, description="Fires when a destructive action caused orphaned rows")
    lineage_impact: Optional[LineageImpact]     = Field(default=None, description="Populated when agent calls inspect_lineage")
    action_history: List[ActionHistoryEntry] = Field(default_factory=list)
    actions_used_this_episode: List[str]    = Field(default_factory=list)
    done: bool                              = Field(default=False)
    done_reason: Optional[str]             = Field(default=None)


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

class InspectColumnAction(Action):
    action_type: Literal["inspect_column"] = Field(default="inspect_column")
    col_name: str                           = Field(...)


class FillNullAction(Action):
    action_type: Literal["fill_null"]       = Field(default="fill_null")
    col_name: str                           = Field(...)
    strategy: Literal["mean", "median", "mode", "constant_zero", "drop_rows"] = Field(...)


class CastTypeAction(Action):
    action_type: Literal["cast_type"]       = Field(default="cast_type")
    col_name: str                           = Field(...)
    target_dtype: Literal["int", "float", "str", "bool", "datetime"] = Field(...)


class DropDuplicatesAction(Action):
    action_type: Literal["drop_duplicates"] = Field(default="drop_duplicates")
    key_column: str                          = Field(...)


class RejectRowsAction(Action):
    action_type: Literal["reject_rows"]     = Field(default="reject_rows")
    col_name: str                           = Field(...)
    condition: Literal["out_of_range", "null", "invalid_category"] = Field(...)


class StandardizeValuesAction(Action):
    action_type: Literal["standardize_values"] = Field(default="standardize_values")
    col_name: str                              = Field(...)


class FlagColumnAction(Action):
    action_type: Literal["flag_column"]     = Field(default="flag_column")
    col_name: str                           = Field(...)
    reason: str                             = Field(...)

class InspectLineageAction(Action):
    """
    Check downstream impact before taking a destructive action.
    Shows how many order_items rows would be orphaned if the agent
    deletes rows from orders on the given column.

    Reward: +0.05 if column genuinely has downstream impact (info gain).
            0 if no impact detected.

    Always call this before drop_duplicates or reject_rows on orders.
    """
    action_type: Literal["inspect_lineage"] = Field(default="inspect_lineage")
    col_name: str                           = Field(..., description="Orders column to check lineage impact for")


class CascadeDeleteAction(Action):
    """
    Remove orphaned order_items rows — those whose order_id no longer
    exists in the orders table after a destructive action.

    Use this AFTER drop_duplicates or reject_rows caused orphans.
    The lineage_warning in the observation tells you when this is needed.

    Reward: proportional to referential integrity score improvement.
    Retention penalty still applies if too many items rows are deleted.
    """
    action_type: Literal["cascade_delete"]  = Field(default="cascade_delete")
    key_column: str                         = Field(..., description="The foreign key column — always order_id")


class SubmitAction(Action):
    action_type: Literal["submit"]          = Field(default="submit")


DqTriageAction = Union[
    InspectColumnAction,
    FillNullAction,
    CastTypeAction,
    DropDuplicatesAction,
    RejectRowsAction,
    StandardizeValuesAction,
    FlagColumnAction,
    InspectLineageAction,      # NEW
    CascadeDeleteAction,       # NEW
    SubmitAction,
]


# ---------------------------------------------------------------------------
# Step Result & Grader
# ---------------------------------------------------------------------------

class StepResult(Observation):
    observation: DqTriageObservation        = Field(...)
    reward: float                           = Field(...)
    done: bool                              = Field(...)
    info: Dict[str, Any]                    = Field(default_factory=dict)


class GraderResult(Observation):
    null_score: float           = Field(..., ge=0.0, le=1.0)
    type_score: float           = Field(..., ge=0.0, le=1.0)
    duplicate_score: float      = Field(..., ge=0.0, le=1.0)
    range_score: float          = Field(..., ge=0.0, le=1.0)
    consistency_score: float    = Field(..., ge=0.0, le=1.0)
    row_retention_rate: float   = Field(..., ge=0.0, le=1.0)
    regression_count: int       = Field(...)
    final_dq_score: float       = Field(..., ge=0.0, le=1.0)
    terminal_reward: float      = Field(...)
    passed: bool                = Field(...)
    summary: str                = Field(...)


class TaskConfig(Observation):
    task_id: str
    difficulty: Literal["easy", "medium", "hard"]
    description: str
    max_steps: int
    num_rows: int
    num_columns: int
    problems_to_inject: List[str]
    num_problems: int
    passing_threshold: float