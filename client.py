# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Data Quality Triage Agent — Environment Client."""

from typing import Dict, Union

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from models import (
    DqTriageAction,
    DqTriageObservation,
    DQScoreBreakdown,
    ColumnProfile,
    ActionHistoryEntry,
    InspectColumnAction,
    FillNullAction,
    CastTypeAction,
    DropDuplicatesAction,
    RejectRowsAction,
    StandardizeValuesAction,
    FlagColumnAction,
    SubmitAction,
)


class DqTriageEnv(
    EnvClient[DqTriageAction, DqTriageObservation, State]
):
    """
    Client for the Data Quality Triage Agent Environment.

    Maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Basic usage:
        >>> with DqTriageEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     obs = result.observation
        ...     print(f"DQ Score: {obs.dq_score.overall:.3f}")
        ...     print(f"Issues remaining: {obs.estimated_remaining_issues}")
        ...
        ...     result = client.step(FillNullAction(col_name="price", strategy="median"))
        ...     print(f"Reward: {result.reward}")

    Usage with Docker:
        >>> client = DqTriageEnv.from_docker_image("dq_triage_env-env:latest")
        >>> try:
        ...     result = client.reset()
        ...     result = client.step(SubmitAction())
        ... finally:
        ...     client.close()

    Async usage:
        >>> async with DqTriageEnv(base_url="http://localhost:8000") as client:
        ...     result = await client.reset()
        ...     result = await client.step(FillNullAction(col_name="price", strategy="median"))
    """

    def _step_payload(self, action: DqTriageAction) -> Dict:
        """
        Convert any DqTriageAction into a JSON payload for the step message.
        Handles all action types via their model_dump().
        """
        # model_dump() serializes the discriminated union correctly
        # action_type field tells the server which handler to invoke
        return action.model_dump()

    def _parse_result(self, payload: Dict) -> StepResult[DqTriageObservation]:
        """
        Parse the server's step/reset response into a typed StepResult.
        """
        obs_data = payload.get("observation", {})
        observation = self._parse_observation(obs_data)

        return StepResult(
            observation=observation,
            reward=payload.get("reward", 0.0),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse the server's /state response into a State object.
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step", 0),
        )

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _parse_observation(self, obs_data: Dict) -> DqTriageObservation:
        """
        Deserialize the observation dict from the server into
        a fully typed DqTriageObservation.
        """
        # parse per-column profiles
        columns = [
            ColumnProfile(**col)
            for col in obs_data.get("columns", [])
        ]

        # parse DQ score breakdown
        dq_raw = obs_data.get("dq_score", {})
        dq_score = DQScoreBreakdown(**dq_raw) if dq_raw else DQScoreBreakdown()

        # parse action history
        action_history = [
            ActionHistoryEntry(**entry)
            for entry in obs_data.get("action_history", [])
        ]

        return DqTriageObservation(
            task_id=obs_data.get("task_id", "easy"),
            step=obs_data.get("step", 0),
            max_steps=obs_data.get("max_steps", 8),
            episode_id=obs_data.get("episode_id", ""),
            total_rows=obs_data.get("total_rows", 0),
            original_rows=obs_data.get("original_rows", 0),
            total_columns=obs_data.get("total_columns", 0),
            primary_key_column=obs_data.get("primary_key_column", "order_id"),
            columns=columns,
            dq_score=dq_score,
            estimated_remaining_issues=obs_data.get("estimated_remaining_issues", 0),
            columns_not_yet_inspected=obs_data.get("columns_not_yet_inspected", []),
            sequencing_warnings=obs_data.get("sequencing_warnings", []),
            action_history=action_history,
            actions_used_this_episode=obs_data.get("actions_used_this_episode", []),
            done=obs_data.get("done", False),
            done_reason=obs_data.get("done_reason", None),
        )


