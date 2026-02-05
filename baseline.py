"""baseline.py

Purpose:
- Compare BASELINE (historical completions by lead time: CREATED_ON -> COMPDATE)
  vs OPTIMIZED (mdl.x allocations)

Key outputs:
- compare_df_raw: ship-level milestone times + score deltas (baseline RAW vs optimized)
- compare_df_capped: same, but baseline per-period throughput capped (optional)
- throughput_summary_df: quick summary of baseline vs optimized total + max-per-period

Assumptions:
- setup contains setup["df_debug"], setup["config"] and setup["T"]
- df_debug contains CREATED_ON, COMPDATE, QUANTITY, ship_col, part_col
- a_req is dict (ship, niin, m)->required qty (from requirements.py)
- Optimized allocations available either via:
    (a) opt_out from outputs_opt.export_optimized_outputs() (preferred)
    (b) mdl.x and mdl.IJ

Design:
- No side effects on import.
- File writing is optional and OFF by default for debugging.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyomo.environ import value


def _safe_value(obj, default: float = 0.0) -> float:
    """Return a numeric value for a Pyomo object, even if it's not in the solution."""
    try:
        v = value(obj, exception=False)
        return float(default if v is None else v)
    except Exception:
        return float(default)


def _build_opt_ship_cp_from_model(mdl, checkpoints: List[int]):
    """Extract optimized allocations from mdl.x over sparse mdl.IJ."""
    opt_ship_cp = defaultdict(lambda: defaultdict(float))
    opt_total_by_ship = defaultdict(float)
    opt_period_total = defaultdict(float)

    for (i, j) in mdl.IJ:
        i_str = str(i)
        j_str = str(j)
        for t in checkpoints:
            q = _safe_value(mdl.x[i, j, t], default=0.0)
            if q > 0:
                opt_ship_cp[(i_str, int(t))][j_str] += q
                opt_total_by_ship[i_str] += q
                opt_period_total[int(t)] += q

    return opt_ship_cp, dict(opt_total_by_ship), dict(opt_period_total)


def _implied_times_from_alloc(
    ship_cp: Dict[Tuple[str, int], Dict[str, float]],
    ship: str,
    checkpoints: List[int],
    a_req: Dict[Tuple[str, str, int], float],
    parts_list: List[str],
) -> Dict[int, Optional[int]]:
    """Earliest period tau when each milestone is satisfied given allocations."""
    cum = defaultdict(float)
    reached: Dict[int, Optional[int]] = {1: None, 2: None, 3: None}

    # Special rule: no CAT4 requirement => M1 at 0
    total_req_m1 = sum(float(a_req.get((ship, j, 1), 0.0)) for j in parts_list)
    if total_req_m1 == 0:
        reached[1] = 0

    for tau in checkpoints:
        for j, q in ship_cp.get((ship, int(tau)), {}).items():
            cum[j] += float(q)

        for m in (1, 2, 3):
            if reached[m] is not None:
                continue

            total_req_m = sum(float(a_req.get((ship, j, m), 0.0)) for j in parts_list)
            if total_req_m == 0:
                reached[m] = 0
                continue

            ok = True
            for j in parts_list:
                req = float(a_req.get((ship, j, m), 0.0))
                if req > 0 and cum.get(j, 0.0) + 1e-9 < req:
                    ok = False
                    break

            if ok:
                reached[m] = int(tau)

    return reached


def _periodize_day(day: float, step_days: int, n_periods: int) -> int:
    """Map positive day count to a period index in {1..n_periods}."""
    tau = int(np.ceil(float(day) / float(step_days)))
    if tau < 1:
        tau = 1
    if tau > n_periods:
        tau = n_periods
    return tau


def _cap_baseline_throughput(
    dfb: pd.DataFrame,
    cap_per_period: float,
    period_col: str,
    qty_col: str,
) -> pd.DataFrame:
    """Scale quantities within each period so period totals do not exceed cap_per_period."""
    df = dfb.copy()
    df["QUANTITY_CAPPED"] = df[qty_col].astype(float)

    for tau, idx in df.groupby(period_col).groups.items():
        total = float(df.loc[idx, "QUANTITY_CAPPED"].sum())
        if total > cap_per_period + 1e-9:
            scale = cap_per_period / total
            df.loc[idx, "QUANTITY_CAPPED"] = df.loc[idx, "QUANTITY_CAPPED"] * scale

    return df


def compare_baseline_vs_optimized(
    *,
    setup: Dict[str, Any],
    mdl,
    results=None,
    a_req: Dict[Tuple[str, str, int], float],
    score_map: Dict[int, int],
    opt_out: Optional[Dict[str, Any]] = None,
    enforce_cap: bool = True,
    cap_mode: str = "optimized",  # "optimized" or "fixed"
    cap_per_period_fixed: Optional[float] = None,
    show_plots: bool = False,
    save_outputs: bool = False,
    outdir: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Compare baseline vs optimized readiness.

    cap_mode:
      - "optimized": cap_per_period = optimized max-per-period throughput
      - "fixed":     cap_per_period = cap_per_period_fixed
    """
    cfg = setup["config"]
    df_debug: pd.DataFrame = setup["df_debug"]

    step_days = int(cfg.step_days)
    horizon_days = int(cfg.horizon_days)
    checkpoints = sorted(int(t) for t in setup["T"])
    n_periods = len(checkpoints)

    ship_col = cfg.ship_col
    part_col = cfg.part_col
    qty_col = cfg.qty_col

    # universe for evaluation
    ships_list = sorted({str(i) for (i, _, _) in a_req.keys()})
    parts_list = sorted({str(j) for (_, j, _) in a_req.keys()})

    # ----------------------------
    # Optimized allocations
    # ----------------------------
    if opt_out is not None:
        opt_ship_cp = opt_out["opt_ship_cp"]
        opt_total_by_ship = opt_out.get("ship_totals", {})
        opt_period_total = opt_out.get("fleet_bucket_total", {})
    else:
        opt_ship_cp, opt_total_by_ship, opt_period_total = _build_opt_ship_cp_from_model(mdl, checkpoints)

    opt_total_sum = float(sum(opt_total_by_ship.values())) if opt_total_by_ship else 0.0
    opt_max_per_period = float(max(opt_period_total.values())) if opt_period_total else 0.0

    # ----------------------------
    # Baseline RAW
    # ----------------------------
    dfb = df_debug.copy()

    if "CREATED_ON" not in dfb.columns or "COMPDATE" not in dfb.columns:
        raise ValueError("df_debug must contain CREATED_ON and COMPDATE for baseline.")

    dfb["CREATED_ON"] = pd.to_datetime(dfb["CREATED_ON"], errors="coerce")
    dfb["COMPDATE"] = pd.to_datetime(dfb["COMPDATE"], errors="coerce")
    dfb[qty_col] = pd.to_numeric(dfb[qty_col], errors="coerce").fillna(0.0)

    dfb = dfb.dropna(subset=["CREATED_ON", "COMPDATE"]).copy()
    dfb["days_to_complete"] = (dfb["COMPDATE"] - dfb["CREATED_ON"]).dt.days

    # keep within horizon; require at least 1 day
    dfb = dfb[(dfb["days_to_complete"] >= 1) & (dfb["days_to_complete"] <= horizon_days)].copy()
    dfb["period"] = dfb["days_to_complete"].apply(lambda d: _periodize_day(d, step_days, n_periods))

    base_ship_cp_raw = defaultdict(lambda: defaultdict(float))
    base_total_by_ship_raw = defaultdict(float)
    base_period_total_raw = defaultdict(float)

    for _, r in dfb.iterrows():
        i = str(r[ship_col])
        j = str(r[part_col])
        tau = int(r["period"])
        q = float(r[qty_col])

        if (i in ships_list) and (j in parts_list) and (q > 0):
            base_ship_cp_raw[(i, tau)][j] += q
            base_total_by_ship_raw[i] += q
            base_period_total_raw[tau] += q

    base_raw_total_sum = float(sum(base_total_by_ship_raw.values()))
    base_raw_max_per_period = float(max(base_period_total_raw.values())) if base_period_total_raw else 0.0

    # ----------------------------
    # Baseline CAPPED
    # ----------------------------
    compare_df_capped = None
    base_total_by_ship_capped = None
    base_period_total_capped = None

    cap_per_period = None
    if enforce_cap:
        if cap_mode not in ("optimized", "fixed"):
            raise ValueError("cap_mode must be 'optimized' or 'fixed'.")

        if cap_mode == "optimized":
            cap_per_period = opt_max_per_period
        else:
            if cap_per_period_fixed is None:
                raise ValueError("cap_per_period_fixed must be provided when cap_mode='fixed'.")
            cap_per_period = float(cap_per_period_fixed)

        dfb_cap = _cap_baseline_throughput(
            dfb,
            cap_per_period=cap_per_period,
            period_col="period",
            qty_col=qty_col,
        )

        base_ship_cp_capped = defaultdict(lambda: defaultdict(float))
        base_total_by_ship_capped = defaultdict(float)
        base_period_total_capped = defaultdict(float)

        for _, r in dfb_cap.iterrows():
            i = str(r[ship_col])
            j = str(r[part_col])
            tau = int(r["period"])
            q = float(r["QUANTITY_CAPPED"])

            if (i in ships_list) and (j in parts_list) and (q > 0):
                base_ship_cp_capped[(i, tau)][j] += q
                base_total_by_ship_capped[i] += q
                base_period_total_capped[tau] += q

        base_total_by_ship_capped = dict(base_total_by_ship_capped)
        base_period_total_capped = dict(base_period_total_capped)

    # ----------------------------
    # Milestone evaluation
    # ----------------------------
    def _final_level_from_times(times: Dict[int, Optional[int]]) -> int:
        lvl = 0
        for m in (1, 2, 3):
            if times.get(m, None) is not None:
                lvl = max(lvl, m)
        return lvl

    def _to_day(tau: Optional[int]) -> float:
        if tau is None:
            return float("nan")
        if tau == 0:
            return 0.0
        return float(tau) * step_days

    rows_raw = []
    for ship in ships_list:
        base_times = _implied_times_from_alloc(base_ship_cp_raw, ship, checkpoints, a_req, parts_list, step_days)
        opt_times  = _implied_times_from_alloc(opt_ship_cp,      ship, checkpoints, a_req, parts_list, step_days)


        base_final = _final_level_from_times(base_times)
        opt_final = _final_level_from_times(opt_times)

        rows_raw.append({
            "Ship": ship,
            "BaselineRAW_FinalMilestone": base_final,
            "Optimized_FinalMilestone": opt_final,

            "BaselineRAW_M1_day": _to_day(base_times[1]),
            "BaselineRAW_M2_day": _to_day(base_times[2]),
            "BaselineRAW_M3_day": _to_day(base_times[3]),

            "Optimized_M1_day": _to_day(opt_times[1]),
            "Optimized_M2_day": _to_day(opt_times[2]),
            "Optimized_M3_day": _to_day(opt_times[3]),

            "BaselineRAW_TotalCompletedQty": float(base_total_by_ship_raw.get(ship, 0.0)),
            "Optimized_TotalAllocatedQty": float(opt_total_by_ship.get(ship, 0.0)),

            "BaselineRAW_Score": int(score_map.get(base_final, 0)),
            "Optimized_Score": int(score_map.get(opt_final, 0)),
            "Score_Delta": int(score_map.get(opt_final, 0) - score_map.get(base_final, 0)),
        })

    compare_df_raw = pd.DataFrame(rows_raw).set_index("Ship").sort_index()

    if enforce_cap:
        rows_cap = []
        for ship in ships_list:
            base_times = _implied_times_from_alloc(base_ship_cp_capped, ship, checkpoints, a_req, parts_list, step_days)
            opt_times  = _implied_times_from_alloc(opt_ship_cp,        ship, checkpoints, a_req, parts_list, step_days)


            base_final = _final_level_from_times(base_times)
            opt_final = _final_level_from_times(opt_times)

            rows_cap.append({
                "Ship": ship,
                "BaselineCAP_FinalMilestone": base_final,
                "Optimized_FinalMilestone": opt_final,

                "BaselineCAP_M1_day": _to_day(base_times[1]),
                "BaselineCAP_M2_day": _to_day(base_times[2]),
                "BaselineCAP_M3_day": _to_day(base_times[3]),

                "Optimized_M1_day": _to_day(opt_times[1]),
                "Optimized_M2_day": _to_day(opt_times[2]),
                "Optimized_M3_day": _to_day(opt_times[3]),

                "BaselineCAP_TotalCompletedQty": float(base_total_by_ship_capped.get(ship, 0.0)),
                "Optimized_TotalAllocatedQty": float(opt_total_by_ship.get(ship, 0.0)),

                "BaselineCAP_Score": int(score_map.get(base_final, 0)),
                "Optimized_Score": int(score_map.get(opt_final, 0)),
                "Score_Delta": int(score_map.get(opt_final, 0) - score_map.get(base_final, 0)),
            })

        compare_df_capped = pd.DataFrame(rows_cap).set_index("Ship").sort_index()

    # ----------------------------
    # Throughput summary
    # ----------------------------
    summary_rows = [{
        "RUN_TAG": cfg.active_subset_name,
        "STEP_DAYS": step_days,
        "HORIZON_DAYS": horizon_days,
        "NUM_PERIODS": n_periods,

        "Optimized_TotalAllocatedQty": opt_total_sum,
        "Optimized_MaxPerPeriod": opt_max_per_period,

        "BaselineRAW_TotalCompletedQty": base_raw_total_sum,
        "BaselineRAW_MaxPerPeriod": base_raw_max_per_period,

        "BaselineCAP_CapPerPeriod": cap_per_period if enforce_cap else np.nan,
        "BaselineCAP_TotalCompletedQty": float(sum(base_total_by_ship_capped.values())) if enforce_cap else np.nan,
        "BaselineCAP_MaxPerPeriod": float(max(base_period_total_capped.values())) if (enforce_cap and base_period_total_capped) else np.nan,
    }]
    throughput_summary_df = pd.DataFrame(summary_rows)

    # ----------------------------
    # Optional plots (debug)
    # ----------------------------
    if show_plots:
        # line up period indices for plotting
        xs = checkpoints
        y_opt = [float(opt_period_total.get(t, 0.0)) for t in xs]
        y_raw = [float(base_period_total_raw.get(t, 0.0)) for t in xs]

        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(xs, y_raw, marker="o", label="Baseline RAW")
        ax.plot(xs, y_opt, marker="o", label="Optimized")
        if enforce_cap:
            y_cap = [float(base_period_total_capped.get(t, 0.0)) for t in xs]
            ax.plot(xs, y_cap, marker="o", label="Baseline CAPPED")
            ax.axhline(cap_per_period, linestyle=":", label=f"Cap={cap_per_period:.1f}")
        ax.set_title(f"Throughput per Period — {cfg.active_subset_name}")
        ax.set_xlabel("Period")
        ax.set_ylabel("Qty")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend()
        fig.tight_layout()
        plt.show()
        plt.close(fig)

    # ----------------------------
    # Prints
    # ----------------------------
    if verbose:
        print("\n=== BASELINE vs OPTIMIZED ===")
        print(f"RUN_TAG: {cfg.active_subset_name} | STEP_DAYS: {step_days} | HORIZON_DAYS: {horizon_days} | periods: {n_periods}")

        print("\nOptimized totals:")
        print("  Total allocated:", opt_total_sum)
        print("  Max per period:", opt_max_per_period)

        print("\nBaseline totals (RAW historical completions inside horizon):")
        print("  Rows used:", int(dfb.shape[0]))
        print("  Total completed qty:", base_raw_total_sum)
        print("  Max per period:", base_raw_max_per_period)

        if enforce_cap:
            print("\nCAPPED baseline cap-per-period set to:", cap_per_period)
            print("\nBaseline totals (CAPPED):")
            print("  Total completed qty (capped):", float(sum(base_total_by_ship_capped.values())))
            print("  Max per period (capped):", float(max(base_period_total_capped.values())) if base_period_total_capped else 0.0)

        print("\n=== Comparison preview (RAW) ===")
        print(compare_df_raw)

        if enforce_cap:
            print("\n=== Comparison preview (CAPPED) ===")
            print(compare_df_capped)

        print("\n=== Sanity checks (Baseline module) ===")
        print("Optimized total allocated qty:", opt_total_sum)
        print("Optimized max per period:", opt_max_per_period)
        print("Baseline RAW total completed qty:", base_raw_total_sum)
        print("Baseline RAW max per period:", base_raw_max_per_period)
        if enforce_cap:
            print("Baseline CAPPED cap-per-period:", cap_per_period)
            print("Baseline CAPPED total completed qty:", float(sum(base_total_by_ship_capped.values())))
            print("Baseline CAPPED max per period:", float(max(base_period_total_capped.values())) if base_period_total_capped else 0.0)

    # ----------------------------
    # Optional file writing
    # ----------------------------
    out_csv_raw = None
    out_csv_capped = None
    out_csv_summary = None

    if save_outputs:
        if outdir is None:
            outdir = os.path.join(setup.get("outdir_run", "."), "baseline_vs_optimized")
        os.makedirs(outdir, exist_ok=True)

        out_csv_raw = os.path.join(outdir, f"{cfg.active_subset_name}_compare_RAW.csv")
        compare_df_raw.to_csv(out_csv_raw)

        if enforce_cap and compare_df_capped is not None:
            out_csv_capped = os.path.join(outdir, f"{cfg.active_subset_name}_compare_CAPPED.csv")
            compare_df_capped.to_csv(out_csv_capped)

        out_csv_summary = os.path.join(outdir, f"{cfg.active_subset_name}_throughput_summary.csv")
        throughput_summary_df.to_csv(out_csv_summary, index=False)

    return {
        "compare_df_raw": compare_df_raw,
        "compare_df_capped": compare_df_capped,
        "throughput_summary_df": throughput_summary_df,

        "baseline_raw_period_total": dict(base_period_total_raw),
        "baseline_capped_period_total": dict(base_period_total_capped) if enforce_cap else None,
        "optimized_period_total": dict(opt_period_total),

        "cap_per_period": cap_per_period,

        "files": {
            "raw_csv": out_csv_raw,
            "capped_csv": out_csv_capped,
            "summary_csv": out_csv_summary,
        },
    }
