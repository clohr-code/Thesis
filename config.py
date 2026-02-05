"""
config.py

Purpose:
- Load and validate the CASREP-derived dataset (Excel)
- Define the active ship subset (Top10, Top2, etc.)
- Define the time discretization: step_days, horizon_days, T = {1..|T|}
- Create df_debug filtered to the active subset and valid categories
- Build part arrivals c_jt by (NIIN, period) using CREATED_ON as the period anchor

No side effects on import. Use run_setup(cfg) from main_thesis.ipynb.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SetupConfig:
    # Data file + columns
    excel_file: str = "San_Diego_DDG_Data.xlsx"
    ship_col: str = "ENDUSER"
    cat_col: str = "CASREP_CATEGORY"
    part_col: str = "NIIN_PARTNBR"
    req_col: str = "REQUISITION"
    qty_col: str = "QUANTITY"
    created_col: str = "CREATED_ON"

    # Time + throughput
    step_days: int = 5
    horizon_days: int = 90
    fleet_parts_per_day: int = 10  # cap per day

    # Output + subset selection
    outdir: str = "run_outputs"
    topN: int = 10
    active_subset_name: str = "Top10"

    # Categories + readiness
    valid_categories: Tuple[float, ...] = (2.0, 3.0, 4.0)
    milestones: Optional[List[int]] = None
    score_map: Optional[Dict[int, int]] = None

    def __post_init__(self):
        object.__setattr__(self, "milestones", self.milestones or [1, 2, 3])
        object.__setattr__(self, "score_map", self.score_map or {0: 0, 1: 10, 2: 50, 3: 100})


def run_setup(cfg: SetupConfig) -> Dict[str, Any]:
    os.makedirs(cfg.outdir, exist_ok=True)

    # -----------------------------
    # Load data
    # -----------------------------
    df_raw = pd.read_excel(cfg.excel_file)

    # -----------------------------
    # Validate columns
    # -----------------------------
    required_cols = {
        cfg.ship_col, cfg.cat_col, cfg.part_col, cfg.req_col,
        cfg.created_col, cfg.qty_col
    }
    missing = sorted(list(required_cols - set(df_raw.columns)))
    if missing:
        raise ValueError(f"Missing required columns in Excel: {missing}")

    # -----------------------------
    # Basic typing
    # -----------------------------
    df_raw[cfg.ship_col] = df_raw[cfg.ship_col].astype(str)
    df_raw[cfg.part_col] = df_raw[cfg.part_col].astype(str)
    df_raw[cfg.cat_col]  = pd.to_numeric(df_raw[cfg.cat_col], errors="coerce")

    df_raw[cfg.created_col] = pd.to_datetime(df_raw[cfg.created_col], errors="coerce")
    df_raw[cfg.qty_col]     = pd.to_numeric(df_raw[cfg.qty_col], errors="coerce")

    # -----------------------------
    # Top-N ranking by requisition count
    # -----------------------------
    topN_series = (
        df_raw.groupby(cfg.ship_col)[cfg.req_col]
        .count()
        .sort_values(ascending=False)
        .head(cfg.topN)
    )
    top_list = list(topN_series.index)

    subsets = {
        "Top2":       top_list[:2],
        "Ranks3to5":  top_list[2:5],
        "Ranks6to10": top_list[5:10],
        "Top10":      top_list[:],
    }
    if cfg.active_subset_name not in subsets:
        raise ValueError(
            f"active_subset_name='{cfg.active_subset_name}' not in {list(subsets.keys())}"
        )
    ships_to_use = subsets[cfg.active_subset_name]

    # -----------------------------
    # Time periods
    # -----------------------------
    n_periods = int(np.ceil(cfg.horizon_days / cfg.step_days))
    T = list(range(1, n_periods + 1))

    period_days = {}
    for t in T:
        start_day = (t - 1) * cfg.step_days + 1
        end_day = min(t * cfg.step_days, cfg.horizon_days)
        period_days[t] = (start_day, end_day)

    # -----------------------------
    # Filter to active subset + valid categories + valid CREATED_ON/QUANTITY
    # -----------------------------
    df_debug = df_raw[
        (df_raw[cfg.ship_col].isin(ships_to_use)) &
        (df_raw[cfg.cat_col].isin(cfg.valid_categories)) &
        (df_raw[cfg.part_col].notna()) &
        (df_raw[cfg.created_col].notna()) &
        (df_raw[cfg.qty_col].notna()) &
        (df_raw[cfg.qty_col] > 0)
    ].copy()

    if df_debug.empty:
        raise ValueError("df_debug is empty after filtering. Check CREATED_ON/QUANTITY.")

    # -----------------------------
    # Anchor horizon start
    # -----------------------------
    start_date = df_debug[cfg.created_col].min().normalize()
    end_date = start_date + pd.Timedelta(days=cfg.horizon_days - 1)

    day_index = (df_debug[cfg.created_col].dt.normalize() - start_date).dt.days + 1
    df_debug["day_index"] = day_index
    df_debug["t"] = np.ceil(df_debug["day_index"] / cfg.step_days).astype(int)
    df_debug = df_debug[(df_debug["t"] >= 1) & (df_debug["t"] <= n_periods)].copy()

    # -----------------------------
    # c_jt: part arrivals per period
    # -----------------------------
    cjt_series = df_debug.groupby([cfg.part_col, "t"])[cfg.qty_col].sum()
    c_jt = {(str(j), int(t)): float(q) for (j, t), q in cjt_series.items() if float(q) > 0}

    # Output folders for this run
    outdir_run = os.path.join(cfg.outdir, cfg.active_subset_name)
    os.makedirs(outdir_run, exist_ok=True)

    outdir_baseline = os.path.join(outdir_run, "baseline_vs_optimized")
    os.makedirs(outdir_baseline, exist_ok=True)
    # -----------------------------
    # Diagnostics: CAT4 presence (optional but helpful)
    # -----------------------------
    cat4_presence = (
        df_debug[df_debug[cfg.cat_col] == 4.0]
        .groupby(cfg.ship_col)[cfg.req_col]
        .count()
        .reindex(ships_to_use, fill_value=0)
        .rename("CAT4_Requisition_Count")
    )

    diagnostics = {
        "df_raw_shape": df_raw.shape,
        "unique_ships": df_raw[cfg.ship_col].nunique(),
        "df_debug_shape": df_debug.shape,
        "category_counts": df_debug[cfg.cat_col].value_counts(dropna=False),

        "topN_series": topN_series,
        "subsets": subsets,
        "active_subset": cfg.active_subset_name,
        "ships_to_use": ships_to_use,

        "T": T,
        "period_days": period_days,
        "start_date": start_date,
        "end_date": end_date,

        "c_jt_nonzero": len(c_jt),
        "c_jt_example": list(c_jt.items())[:10],

        "cat4_presence": cat4_presence,
    }

    return {
        "config": cfg,
        "df_raw": df_raw,
        "df_debug": df_debug,
        "subsets": subsets,
        "ships_to_use": ships_to_use,
        "T": T,
        "period_days": period_days,
        "start_date": start_date,
        "end_date": end_date,
        "c_jt": c_jt,
        "diagnostics": diagnostics,
        "outdir_run": outdir_run,
        "outdir_baseline": outdir_baseline,
    }
