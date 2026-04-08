"""
dataset_generator.py — Data Quality Triage Agent
Generates synthetic dirty DataFrames for each episode.
No server, no environment logic — just data creation.

Three modes:
    easy   → 1 problem injected into 1 column
    medium → 3 problems across 3 columns
    hard   → 5-6 problems across multiple columns, some columns have 2 problems
"""

from __future__ import annotations
import random
import uuid
import numpy as np
import pandas as pd
from typing import Any, Dict, List, Tuple
from copy import deepcopy


# ---------------------------------------------------------------------------
# Table Schema Definition
# The schema defines what a CLEAN table looks like.
# The generator uses this to know what to inject and what to validate against.
# ---------------------------------------------------------------------------

TABLE_SCHEMA = {
    "order_id": {
        "dtype": "int",
        "is_required": True,
        "is_primary_key": True,
        "min_value": None,
        "max_value": None,
        "categories": None,
    },
    "customer_id": {
        "dtype": "int",
        "is_required": True,
        "is_primary_key": False,
        "min_value": 1000,
        "max_value": 9999,
        "categories": None,
    },
    "product_name": {
        "dtype": "str",
        "is_required": True,
        "is_primary_key": False,
        "min_value": None,
        "max_value": None,
        "categories": None,
    },
    "category": {
        "dtype": "str",
        "is_required": True,
        "is_primary_key": False,
        "min_value": None,
        "max_value": None,
        "categories": ["electronics", "clothing", "food", "books", "furniture"],
    },
    "price": {
        "dtype": "float",
        "is_required": True,
        "is_primary_key": False,
        "min_value": 0.01,
        "max_value": 9999.99,
        "categories": None,
    },
    "quantity": {
        "dtype": "int",
        "is_required": True,
        "is_primary_key": False,
        "min_value": 1,
        "max_value": 100,
        "categories": None,
    },
    "status": {
        "dtype": "str",
        "is_required": True,
        "is_primary_key": False,
        "min_value": None,
        "max_value": None,
        "categories": ["pending", "shipped", "delivered", "cancelled"],
    },
    "rating": {
        "dtype": "float",
        "is_required": False,          # nullable — ratings are optional
        "is_primary_key": False,
        "min_value": 1.0,
        "max_value": 5.0,
        "categories": None,
    },
}

# Schema for the order_items table — child table linked to orders via order_id
ORDER_ITEMS_SCHEMA = {
    "item_id": {
        "dtype": "int",
        "is_required": True,
        "is_primary_key": True,
        "min_value": None,
        "max_value": None,
        "categories": None,
    },
    "order_id": {
        "dtype": "int",
        "is_required": True,
        "is_primary_key": False,
        "min_value": None,
        "max_value": None,
        "categories": None,        # FK — valid values come from orders.order_id
    },
    "product_id": {
        "dtype": "int",
        "is_required": True,
        "is_primary_key": False,
        "min_value": 1,
        "max_value": 999,
        "categories": None,
    },
    "unit_price": {
        "dtype": "float",
        "is_required": True,
        "is_primary_key": False,
        "min_value": 0.01,
        "max_value": 9999.99,
        "categories": None,
    },
    "quantity_ordered": {
        "dtype": "int",
        "is_required": True,
        "is_primary_key": False,
        "min_value": 1,
        "max_value": 50,
        "categories": None,
    },
    "discount_pct": {
        "dtype": "float",
        "is_required": False,       # nullable — not all items have discounts
        "is_primary_key": False,
        "min_value": 0.0,
        "max_value": 0.75,
        "categories": None,
    },
    "item_status": {
        "dtype": "str",
        "is_required": True,
        "is_primary_key": False,
        "min_value": None,
        "max_value": None,
        "categories": ["pending", "packed", "shipped", "returned", "cancelled"],
    },
}

# Problem types that can be injected into order_items
ORDER_ITEMS_PROBLEM_TYPES = [
    "nulls",
    "out_of_range",
    "inconsistent_categories",
]

# Problem types the injector knows how to create
PROBLEM_TYPES = [
    "nulls",
    "type_error",
    "duplicates",
    "out_of_range",
    "inconsistent_categories",
]

# Difficulty configs
TASK_CONFIGS = {
    "easy": {
        "num_rows": 200,
        "num_problems": 1,
        "problem_types": ["nulls"],          # always just one null problem
        "max_steps": 8,
        "passing_threshold": 0.85,
    },
    "medium": {
        "num_rows": 300,
        "num_problems": 3,
        "problem_types": ["nulls", "type_error", "duplicates"],
        "max_steps": 12,
        "passing_threshold": 0.85,
    },
    "hard": {
        "num_rows": 500,
        "num_problems": 6,
        "problem_types": PROBLEM_TYPES,     # all problem types in play
        "max_steps": 18,
        "passing_threshold": 0.85,
    },
}


# ---------------------------------------------------------------------------
# Clean Data Generator
# ---------------------------------------------------------------------------

def _generate_clean_df(num_rows: int) -> pd.DataFrame:
    """
    Generate a fully clean DataFrame that conforms to TABLE_SCHEMA.
    This becomes the hidden ground truth for the episode.
    """
    np.random.seed(None)    # fresh seed every episode

    order_ids = random.sample(range(100000, 999999), num_rows)  # unique order IDs

    df = pd.DataFrame({
        "order_id":     order_ids,
        "customer_id":  np.random.randint(1000, 9999, size=num_rows),
        "product_name": [
            random.choice([
                "Laptop", "T-Shirt", "Coffee Beans", "Python Book",
                "Office Chair", "Headphones", "Running Shoes", "Notebook",
                "Desk Lamp", "Wireless Mouse"
            ])
            for _ in range(num_rows)
        ],
        "category":     [
            random.choice(["electronics", "clothing", "food", "books", "furniture"])
            for _ in range(num_rows)
        ],
        "price":        np.round(np.random.uniform(0.01, 9999.99, size=num_rows), 2),
        "quantity":     np.random.randint(1, 100, size=num_rows),
        "status":       [
            random.choice(["pending", "shipped", "delivered", "cancelled"])
            for _ in range(num_rows)
        ],
        "rating":       np.where(
            np.random.random(num_rows) < 0.15,   # 15% have no rating (nullable)
            np.nan,
            np.round(np.random.uniform(1.0, 5.0, size=num_rows), 1)
        ),
    })

    return df


def _generate_clean_order_items_df(
    orders_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate a clean order_items DataFrame linked to orders via order_id.
    Every order gets 1-3 line items. item_id is globally unique.
    """
    order_ids = orders_df["order_id"].tolist()
    rows = []
    item_id = 100001

    for order_id in order_ids:
        num_items = random.randint(1, 3)
        for _ in range(num_items):
            discount = round(random.uniform(0.0, 0.75), 2) \
                if random.random() < 0.3 else None   # 30% have a discount

            rows.append({
                "item_id":          item_id,
                "order_id":         order_id,
                "product_id":       random.randint(1, 999),
                "unit_price":       round(random.uniform(0.01, 9999.99), 2),
                "quantity_ordered": random.randint(1, 50),
                "discount_pct":     discount,
                "item_status":      random.choice([
                    "pending", "packed", "shipped", "returned", "cancelled"
                ]),
            })
            item_id += 1

    return pd.DataFrame(rows)
# ---------------------------------------------------------------------------
# Problem Injectors — one function per problem type
# Each returns the modified df and a manifest entry describing what was done
# ---------------------------------------------------------------------------

def _inject_nulls(
    df: pd.DataFrame,
    col: str,
    severity: str,          # "low" | "medium" | "high"
) -> Tuple[pd.DataFrame, Dict]:
    """Inject nulls into a required column."""
    pct_map = {"low": 0.05, "medium": 0.20, "high": 0.40}
    pct = pct_map[severity]
    null_indices = df.sample(frac=pct).index
    df.loc[null_indices, col] = np.nan

    return df, {
        "problem_type": "nulls",
        "column": col,
        "severity": severity,
        "affected_count": len(null_indices),
        "affected_pct": pct,
    }


def _inject_type_error(
    df: pd.DataFrame,
    col: str,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Convert a numeric column to string, mixing in bad string values.
    E.g. price becomes "19.99", "N/A", "unknown", "19.99" — a mess.
    """
    bad_values = ["N/A", "unknown", "--", "null", "n/a"]
    df[col] = df[col].astype(str)

    # inject some truly bad string values
    bad_indices = df.sample(frac=0.10).index
    df.loc[bad_indices, col] = [
        random.choice(bad_values) for _ in range(len(bad_indices))
    ]

    return df, {
        "problem_type": "type_error",
        "column": col,
        "original_dtype": TABLE_SCHEMA[col]["dtype"],
        "injected_dtype": "str",
        "bad_string_values": bad_values,
        "bad_value_count": len(bad_indices),
    }


def _inject_duplicates(
    df: pd.DataFrame,
    col: str,
    pct: float = 0.10,
) -> Tuple[pd.DataFrame, Dict]:
    """Duplicate a percentage of rows."""
    dupe_rows = df.sample(frac=pct)
    df = pd.concat([df, dupe_rows], ignore_index=True)
    df = df.sample(frac=1).reset_index(drop=True)   # shuffle so dupes aren't bunched

    return df, {
        "problem_type": "duplicates",
        "column": col,
        "duplicate_count": len(dupe_rows),
        "duplicate_pct": pct,
    }


def _inject_out_of_range(
    df: pd.DataFrame,
    col: str,
) -> Tuple[pd.DataFrame, Dict]:
    """Inject values outside the column's allowed min/max range."""
    schema = TABLE_SCHEMA[col]
    min_val = schema["min_value"]
    max_val = schema["max_value"]

    if min_val is None or max_val is None:
        return df, {}       # can't inject range errors without bounds

    bad_indices = df.sample(frac=0.12).index
    bad_values = []
    for _ in range(len(bad_indices)):
        # randomly go below min or above max
        if random.random() < 0.5:
            val = min_val - random.uniform(1, 100)
        else:
            val = max_val + random.uniform(1, 100)
        bad_values.append(round(val, 2))

    df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[bad_indices, col] = bad_values

    return df, {
        "problem_type": "out_of_range",
        "column": col,
        "allowed_min": min_val,
        "allowed_max": max_val,
        "bad_value_count": len(bad_indices),
        "bad_value_pct": 0.12,
    }


def _inject_inconsistent_categories(
    df: pd.DataFrame,
    col: str,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Replace valid category values with dirty variants:
    typos, wrong case, extra spaces.
    E.g. 'shipped' -> 'Shipped', 'SHIPPED', 'shiped', ' shipped'
    """
    schema = TABLE_SCHEMA[col]
    if not schema["categories"]:
        return df, {}

    # build a dirty variant map for each canonical value
    dirty_variants = {
        "pending":      ["Pending", "PENDING", "pendingg", "pnding"],
        "shipped":      ["Shipped", "SHIPPED", "shiped", " shipped"],
        "delivered":    ["Delivered", "DELIVERED", "deliverd", "Delivered "],
        "cancelled":    ["Cancelled", "CANCELLED", "cancled", "canceled"],
        "electronics":  ["Electronics", "ELECTRONICS", "electronis"],
        "clothing":     ["Clothing", "CLOTHING", "clothng"],
        "food":         ["Food", "FOOD", "foood"],
        "books":        ["Books", "BOOKS", "boooks"],
        "furniture":    ["Furniture", "FURNITURE", "furnitre"],
    }

    bad_indices = df.sample(frac=0.15).index
    for idx in bad_indices:
        original = df.loc[idx, col]
        variants = dirty_variants.get(str(original), [])
        if variants:
            df.loc[idx, col] = random.choice(variants)

    return df, {
        "problem_type": "inconsistent_categories",
        "column": col,
        "canonical_values": schema["categories"],
        "bad_value_count": len(bad_indices),
        "bad_value_pct": 0.15,
    }

def _inject_order_items_nulls(
    df: pd.DataFrame,
    col: str,
    severity: str,
) -> Tuple[pd.DataFrame, Dict]:
    """Inject nulls into a required order_items column."""
    pct_map = {"low": 0.05, "medium": 0.15, "high": 0.30}
    pct = pct_map[severity]
    null_indices = df.sample(frac=pct).index
    df.loc[null_indices, col] = np.nan

    return df, {
        "table": "order_items",
        "problem_type": "nulls",
        "column": col,
        "severity": severity,
        "affected_count": len(null_indices),
        "affected_pct": pct,
    }


def _inject_order_items_out_of_range(
    df: pd.DataFrame,
    col: str,
) -> Tuple[pd.DataFrame, Dict]:
    """Inject out-of-range values into an order_items numeric column."""
    schema = ORDER_ITEMS_SCHEMA[col]
    min_val = schema.get("min_value")
    max_val = schema.get("max_value")

    if min_val is None or max_val is None:
        return df, {}

    bad_indices = df.sample(frac=0.10).index
    bad_values = []
    for _ in range(len(bad_indices)):
        if random.random() < 0.5:
            val = min_val - random.uniform(1, 50)
        else:
            val = max_val + random.uniform(1, 50)
        bad_values.append(round(val, 2))

    df[col] = df[col].astype(float, errors="ignore")
    df.loc[bad_indices, col] = [float(v) for v in bad_values]

    return df, {
        "table": "order_items",
        "problem_type": "out_of_range",
        "column": col,
        "allowed_min": min_val,
        "allowed_max": max_val,
        "bad_value_count": len(bad_indices),
    }


def _inject_invalid_fk(
    df: pd.DataFrame,
    valid_order_ids: List[int],
    pct: float = 0.08,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Inject invalid order_id values into order_items — simulating
    referential integrity violations that exist BEFORE the agent acts.
    Only used in hard mode.
    """
    bad_indices = df.sample(frac=pct).index
    # use order_ids that definitely don't exist in orders
    fake_ids = [999999900 + i for i in range(len(bad_indices))]
    df.loc[bad_indices, "order_id"] = fake_ids

    return df, {
        "table": "order_items",
        "problem_type": "invalid_fk",
        "column": "order_id",
        "bad_value_count": len(bad_indices),
        "bad_value_pct": pct,
    }


# ---------------------------------------------------------------------------
# Problem Manifest Builder
# Decides which columns get which problems for this episode
# ---------------------------------------------------------------------------

def _build_problem_plan(difficulty: str) -> Tuple[List[Dict], List[Dict]]:
    """
    Returns two problem plans:
        orders_plan     → problems to inject into orders table
        items_plan      → problems to inject into order_items table

    Easy:   1 orders problem, 0 items problems
    Medium: 3 orders problems, 1 items problem
    Hard:   5-6 orders problems, 2 items problems + possible invalid FK
    """
    config = TASK_CONFIGS[difficulty]

    # --- orders problems ---
    eligible_orders = {
        "nulls":                    ["customer_id", "price", "quantity", "status"],
        "type_error":               ["price", "quantity", "customer_id"],
        "duplicates":               ["order_id"],
        "out_of_range":             ["price", "quantity", "rating", "customer_id"],
        "inconsistent_categories":  ["category", "status"],
    }

    orders_plan = []
    used_columns = set()
    problem_types = config["problem_types"]
    num_problems  = config["num_problems"]

    for problem_type in random.sample(
        problem_types, min(num_problems, len(problem_types))
    ):
        candidates = [
            c for c in eligible_orders.get(problem_type, [])
            if c not in used_columns
        ]
        if not candidates:
            continue
        col = random.choice(candidates)
        used_columns.add(col)
        orders_plan.append({
            "problem_type": problem_type,
            "column": col,
            "severity": random.choice(["low", "medium", "high"])
            if problem_type == "nulls" else "standard",
        })

    # hard mode extra orders problems
    if difficulty == "hard" and len(orders_plan) < num_problems:
        for problem_type in ["out_of_range", "inconsistent_categories"]:
            if len(orders_plan) >= num_problems:
                break
            candidates = eligible_orders.get(problem_type, [])
            if candidates:
                col = random.choice(candidates)
                orders_plan.append({
                    "problem_type": problem_type,
                    "column": col,
                    "severity": "standard",
                })

    # --- order_items problems ---
    items_plan = []

    if difficulty == "medium":
        # one null problem in order_items
        col = random.choice(["unit_price", "quantity_ordered"])
        items_plan.append({
            "problem_type": "nulls",
            "column": col,
            "severity": "medium",
        })

    elif difficulty == "hard":
        # null problem in unit_price
        items_plan.append({
            "problem_type": "nulls",
            "column": "unit_price",
            "severity": "high",
        })
        # out of range in quantity_ordered
        items_plan.append({
            "problem_type": "out_of_range",
            "column": "quantity_ordered",
        })
        # pre-existing FK violations — agent sees broken RI from the start
        items_plan.append({
            "problem_type": "invalid_fk",
            "column": "order_id",
        })

    return orders_plan, items_plan


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def generate_episode(
    difficulty: str,
    seed: int = None,
) -> Dict[str, Any]:
    """
    Generate one complete episode with two linked tables.

    Returns:
        dirty_orders_df         → what the agent works on (orders)
        dirty_items_df          → what the agent works on (order_items)
        clean_orders_df         → hidden ground truth (orders)
        clean_items_df          → hidden ground truth (order_items)
        problem_manifest        → all injected problems across both tables
        orders_schema           → TABLE_SCHEMA
        items_schema            → ORDER_ITEMS_SCHEMA
        config                  → task config
        episode_id              → unique ID
        primary_key             → "order_id"
        difficulty              → difficulty level
        lineage_map             → order_id → [item_ids] mapping
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    config     = TASK_CONFIGS[difficulty]
    episode_id = str(uuid.uuid4())[:8]

    # 1. generate clean orders ground truth
    clean_orders = _generate_clean_df(config["num_rows"])

    # 2. generate clean order_items linked to orders
    clean_items = _generate_clean_order_items_df(clean_orders)

    # 3. build problem plans for both tables
    orders_plan, items_plan = _build_problem_plan(difficulty)

    # 4. inject problems into orders
    dirty_orders = deepcopy(clean_orders)
    problem_manifest = []

    for spec in orders_plan:
        problem_type = spec["problem_type"]
        col          = spec["column"]

        if problem_type == "nulls":
            dirty_orders, entry = _inject_nulls(
                dirty_orders, col, spec["severity"]
            )
        elif problem_type == "type_error":
            dirty_orders, entry = _inject_type_error(dirty_orders, col)
        elif problem_type == "duplicates":
            dirty_orders, entry = _inject_duplicates(dirty_orders, col)
        elif problem_type == "out_of_range":
            dirty_orders, entry = _inject_out_of_range(dirty_orders, col)
        elif problem_type == "inconsistent_categories":
            dirty_orders, entry = _inject_inconsistent_categories(
                dirty_orders, col
            )

        if entry:
            entry["table"] = "orders"
            problem_manifest.append(entry)

    # 5. inject problems into order_items
    dirty_items = deepcopy(clean_items)
    valid_order_ids = clean_orders["order_id"].tolist()

    for spec in items_plan:
        problem_type = spec["problem_type"]
        col          = spec.get("column", "")

        if problem_type == "nulls":
            dirty_items, entry = _inject_order_items_nulls(
                dirty_items, col, spec["severity"]
            )
        elif problem_type == "out_of_range":
            dirty_items, entry = _inject_order_items_out_of_range(
                dirty_items, col
            )
        elif problem_type == "invalid_fk":
            dirty_items, entry = _inject_invalid_fk(
                dirty_items, valid_order_ids
            )

        if entry:
            problem_manifest.append(entry)

    # 6. build lineage map — order_id → list of item_ids
    lineage_map = (
        clean_items.groupby("order_id")["item_id"]
        .apply(list)
        .to_dict()
    )

    return {
        "dirty_orders_df":  dirty_orders,
        "dirty_items_df":   dirty_items,
        "clean_orders_df":  clean_orders,
        "clean_items_df":   clean_items,
        "problem_manifest": problem_manifest,
        "orders_schema":    TABLE_SCHEMA,
        "items_schema":     ORDER_ITEMS_SCHEMA,
        "config":           config,
        "episode_id":       episode_id,
        "primary_key":      "order_id",
        "difficulty":       difficulty,
        "lineage_map":      lineage_map,
    }


# ---------------------------------------------------------------------------
# Quick test — run this file directly to verify it works
# python3 dataset_generator.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    for difficulty in ["easy", "medium", "hard"]:
        print(f"\n{'='*55}")
        print(f"  Difficulty: {difficulty.upper()}")
        print(f"{'='*55}")

        episode = generate_episode(difficulty)

        print(f"Episode ID       : {episode['episode_id']}")
        print(f"Orders rows      : {len(episode['dirty_orders_df'])}")
        print(f"Order items rows : {len(episode['dirty_items_df'])}")
        print(f"Problems injected: {len(episode['problem_manifest'])}")
        print()

        for i, p in enumerate(episode["problem_manifest"], 1):
            table = p.get("table", "orders")
            print(
                f"  Problem {i}: [{table}] "
                f"{p['problem_type']} → column '{p['column']}'"
            )

        print()
        print("Orders sample:")
        print(episode["dirty_orders_df"].head(3).to_string())
        print()
        print("Order items sample:")
        print(episode["dirty_items_df"].head(5).to_string())
        print()
        print(f"Lineage map sample (first 3 orders):")
        sample_keys = list(episode["lineage_map"].keys())[:3]
        for k in sample_keys:
            print(f"  order_id {k} → items {episode['lineage_map'][k]}")