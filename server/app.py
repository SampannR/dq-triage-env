from __future__ import annotations
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
server/app.py — Data Quality Triage Agent
FastAPI server. Exposes the environment via HTTP and WebSocket endpoints.
This is what openenv validate, the Docker container, and inference.py talk to.
"""
import json
import numpy as np
import sys
import os

# add project root to path so imports work both locally and in Docker
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

from environment import DQTriageEnvironment
from models import (
    DqTriageObservation,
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
)

class NumpyEncoder(json.JSONEncoder):
    """Converts numpy types and nan/inf to JSON-safe values."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return None if (np.isnan(obj) or np.isinf(obj)) else float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

    def iterencode(self, obj, _one_shot=False):
        """Override to catch nan/inf in plain Python floats too."""
        return super().iterencode(
            self._sanitize(obj), _one_shot=_one_shot
        )

    def _sanitize(self, obj):
        if isinstance(obj, float):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return obj
        if isinstance(obj, dict):
            return {k: self._sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._sanitize(v) for v in obj]
        return obj

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Data Quality Triage Agent",
    description=(
        "An RL environment where an AI agent autonomously inspects a dirty dataset, "
        "diagnoses data quality problems, and applies fixes until the dataset meets "
        "a defined quality standard."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Environment registry
# One environment instance per difficulty level, shared across requests.
# In production this would be per-session — fine for hackathon scope.
# ---------------------------------------------------------------------------

_environments: Dict[str, DQTriageEnvironment] = {
    "easy":   DQTriageEnvironment(difficulty="easy"),
    "medium": DQTriageEnvironment(difficulty="medium"),
    "hard":   DQTriageEnvironment(difficulty="hard"),
}

def _get_env(difficulty: str) -> DQTriageEnvironment:
    if difficulty not in _environments:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid difficulty '{difficulty}'. Must be easy | medium | hard."
        )
    return _environments[difficulty]


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------

class ResetRequest(BaseModel):
    difficulty: str = "easy"


class StepRequest(BaseModel):
    """
    The agent sends an action as a dict with an action_type field.
    We parse it into the right Action model here.
    """
    difficulty: str = "easy"
    action: Dict[str, Any]


# ---------------------------------------------------------------------------
# Action parser
# Routes the raw action dict to the correct typed Action model
# ---------------------------------------------------------------------------

ACTION_MAP = {
    "inspect_column":     InspectColumnAction,
    "fill_null":          FillNullAction,
    "cast_type":          CastTypeAction,
    "drop_duplicates":    DropDuplicatesAction,
    "reject_rows":        RejectRowsAction,
    "standardize_values": StandardizeValuesAction,
    "flag_column":        FlagColumnAction,
    "inspect_lineage":    InspectLineageAction,      
    "cascade_delete":     CascadeDeleteAction, 
    "submit":             SubmitAction,
}

def _parse_action(action_dict: Dict[str, Any]):
    action_type = action_dict.get("action_type")
    if not action_type:
        raise HTTPException(
            status_code=400,
            detail="Action must include an 'action_type' field."
        )
    model_class = ACTION_MAP.get(action_type)
    if not model_class:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown action_type '{action_type}'. "
                f"Valid types: {list(ACTION_MAP.keys())}"
            )
        )
    try:
        return model_class(**action_dict)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    """Health check — validator pings this first."""
    return {"status": "healthy"}


@app.post("/reset")
def reset(request: ResetRequest = None):
    """
    Start a fresh episode.
    Returns the initial observation.

    Example:
        curl -X POST http://localhost:8000/reset \
             -H "Content-Type: application/json" \
             -d '{"difficulty": "easy"}'
    """
    if request is None:
        request = ResetRequest()

    env = _get_env(request.difficulty)
    obs = env.reset()
    return JSONResponse(content=json.loads(json.dumps(obs.model_dump(), cls=NumpyEncoder)))


@app.post("/step")
def step(request: StepRequest):
    """
    Apply one action to the environment.
    Returns updated observation, reward, done flag, and info dict.

    Example:
        curl -X POST http://localhost:8000/step \
             -H "Content-Type: application/json" \
             -d '{
               "difficulty": "easy",
               "action": {
                 "action_type": "fill_null",
                 "col_name": "price",
                 "strategy": "median"
               }
             }'
    """
    env = _get_env(request.difficulty)

    if env._df is None:
        raise HTTPException(
            status_code=400,
            detail="Environment not initialized. Call /reset first."
        )

    if env._done:
        raise HTTPException(
            status_code=400,
            detail="Episode is done. Call /reset to start a new episode."
        )

    action = _parse_action(request.action)

    try:
        result = env.step(action)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return JSONResponse(content=json.loads(json.dumps({
        "observation": result.observation.model_dump(),
        "reward":      result.reward,
        "done":        result.done,
        "info":        result.info,
    },cls=NumpyEncoder)))


@app.get("/state")
def state(difficulty: str = Query(default="easy")):
    """
    Return the current raw state of the environment.
    Useful for debugging — shows the internal df and problem manifest.

    Example:
        curl http://localhost:8000/state?difficulty=easy
    """
    env = _get_env(difficulty)
    return JSONResponse(content=json.loads(json.dumps(env.state(), cls=NumpyEncoder)))


@app.get("/tasks")
def list_tasks():
    """
    List all available tasks with their configs.
    Used by the grader to enumerate tasks.
    """
    return JSONResponse(content=json.loads(json.dumps({
        "tasks": [
            {
                "task_id":    "easy",
                "difficulty": "easy",
                "description": (
                    "Single column null fix. "
                    "One non-nullable column has nulls injected. "
                    "Agent must identify and fill them."
                ),
                "max_steps":         8,
                "passing_threshold": 0.85,
            },
            {
                "task_id":    "medium",
                "difficulty": "medium",
                "description": (
                    "Three columns, mixed problem types. "
                    "Dtype mismatch, duplicates, and out-of-range values "
                    "across three different columns."
                ),
                "max_steps":         12,
                "passing_threshold": 0.85,
            },
            {
                "task_id":    "hard",
                "difficulty": "hard",
                "description": (
                    "Full triage. Five to six problems across the dataset — "
                    "nulls, type errors, duplicates, range violations, and "
                    "categorical inconsistency. Step budget forces prioritization."
                ),
                "max_steps":         18,
                "passing_threshold": 0.85,
            },
        ]
    }, cls=NumpyEncoder)))


@app.get("/web")
def web_ui():
    """
    Simple human-readable status page.
    Shows current state of all three environments.
    """
    lines = ["<h2>Data Quality Triage Agent</h2>"]
    for difficulty, env in _environments.items():
        s = env.state()
        lines.append(f"<h3>{difficulty.upper()}</h3><pre>{s}</pre>")
    html = "\n".join(lines)
    from fastapi.responses import HTMLResponse
    return HTMLResponse(content=html)

def main():
    import uvicorn
    uvicorn.run(
        "server.app:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        workers=int(os.getenv("WORKERS", "1")),
    )


if __name__ == "__main__":
    main()