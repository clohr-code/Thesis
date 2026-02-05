"""outputs_opt.py

Purpose:
- Extract optimized allocations from mdl.x (sparse over mdl.IJ)
- Compute implied milestone reach times from cumulative deliveries vs a_req
- Build a ship-level readiness table + basic throughput sanity checks

Design:
- No side effects on import.
- File writing (CSV/PDF/PNGs) is optional and OFF by default for debugging.

Assumptions:
- mdl.x[i,j,t] exists for (i,j) in mdl.IJ and t in mdl.T
- a_req is a dict keyed by (ship, niin, m) -> required qty
- setup contains setup["config"] (step_days, horizon_days) and setup["T"] (periods)
"""
import os
from collections import defaultdict
from typing import Dict, Tuple, Optional, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pyomo.environ import value
from pyomo.opt import TerminationCondition


def _safe_value(obj, default: float = 0.0) -> float:
    """Return a numeric value for a Pyomo object, even if it's not in the solution."""
    try:
        v = value(obj, exception=False)
        return float(default if v is None else v)
    except Exception:
        return float(default)


def _implied_times_from_x(
    ship: str,
    ship_cp_parts: Dict[Tuple[str, int], Dict[str, float]],
    checkpoints: list,
    a_req: Dict[Tuple[str, str, int], float],
    parts_list: list,
) -> Dict[int, Optional[int]]:
    """
    CUMULATIVE milestone logic:
      - Must reach M1 before M2
      - Must reach M2 before M3

    Special rule preserved:
      If total CAT4 requirement is zero => milestone 1 achieved at day 0 (tau=0).
    """
    cum = defaultdict(float)
    reached: Dict[int, Optional[int]] = {1: None, 2: None, 3: None}

    def total_req(m: int) -> float:
        return sum(float(a_req.get((ship, j, m), 0.0)) for j in parts_list)

    # Milestone 1 special rule (no CAT4 demand)
    if total_req(1) == 0:
        reached[1] = 0

    for tau in checkpoints:
        # add deliveries in period tau
        for j, q in ship_cp_parts.get((ship, int(tau)), {}).items():
            cum[j] += float(q)

        for m in (1, 2, 3):
            if reached[m] is not None:
                continue

            # Cumulative gating: must have previous milestone first
            if m > 1 and reached[m - 1] is None:
                continue

            tr = total_req(m)

            # If no requirement for milestone m, treat as achieved when previous achieved
            if tr == 0:
                reached[m] = 0 if m == 1 else reached[m - 1]
                continue

            ok = True
            for j in parts_list:
                req = float(a_req.get((ship, j, m), 0.0))
                if req > 0 and cum.get(j, 0.0) + 1e-9 < req:
                    ok = False
                    break

            if ok:
                reached[m] = int(tau)

    # Belt-and-suspenders monotonicity
    if reached[2] is not None and reached[1] is not None:
        reached[2] = max(reached[2], reached[1])
    if reached[3] is not None and reached[2] is not None:
        reached[3] = max(reached[3], reached[2])

    return reached


def export_optimized_outputs(
    *,
    mdl,
    results,
    setup: Dict[str, Any],
    a_req: Dict[Tuple[str, str, int], float],
    outdir: str,
    run_tag: str,
    write_files: bool = False,
    make_pngs: bool = False,
    make_pdf: bool = False,
    show_plots: bool = False,
    max_ships_show: int = 3,
    verbose: bool = True,
) -> Dict[str, Any]:

    term = results.solver.termination_condition
    if term not in (TerminationCondition.optimal, TerminationCondition.feasible):
        raise RuntimeError(f"Need feasible/optimal solution before exporting outputs. Termination={term}")

    cfg = setup["config"]
    step_days = int(cfg.step_days)
    horizon_days = int(cfg.horizon_days)

    checkpoints = sorted(int(t) for t in setup["T"])

    ships_list = sorted(str(i) for i in mdl.I)
    parts_list = sorted(str(j) for j in mdl.J)

    # ----------------------------
    # 1) Extract allocations (SPARSE over mdl.IJ)
    # ----------------------------
    ship_cp_parts: Dict[Tuple[str, int], Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    ship_totals: Dict[str, float] = defaultdict(float)
    fleet_bucket_total: Dict[int, float] = defaultdict(float)

    for (i, j) in mdl.IJ:
        i_str = str(i)
        j_str = str(j)
        for tau in mdl.T:
            tau_int = int(tau)
            q = _safe_value(mdl.x[i, j, tau], default=0.0)
            if q > 0:
                ship_cp_parts[(i_str, tau_int)][j_str] += q
                ship_totals[i_str] += q
                fleet_bucket_total[tau_int] += q

    opt_ship_cp = ship_cp_parts

    # ----------------------------
    # 2) Implied milestone times from allocations (CUMULATIVE)
    # ----------------------------
    milestone_time = {
        ship: _implied_times_from_x(ship, ship_cp_parts, checkpoints, a_req, parts_list)
        for ship in ships_list
    }

    ships_with_cat4 = {
        str(i) for (i, j, m), req in a_req.items()
        if int(m) == 1 and float(req) > 0
    }

    req_m1 = {ship: sum(float(a_req.get((ship, j, 1), 0.0)) for j in parts_list) for ship in ships_list}
    req_m2 = {ship: sum(float(a_req.get((ship, j, 2), 0.0)) for j in parts_list) for ship in ships_list}
    req_m3 = {ship: sum(float(a_req.get((ship, j, 3), 0.0)) for j in parts_list) for ship in ships_list}

    # ----------------------------
    # 3) Readiness table
    # ----------------------------
    rows = []
    for ship in ships_list:
        m1p, m2p, m3p = milestone_time[ship][1], milestone_time[ship][2], milestone_time[ship][3]

        rows.append({
            "Ship": ship,
            "Has_CAT4_Demand": ship in ships_with_cat4,

            "M1_period": np.nan if m1p is None else float(m1p),
            "M1_day": 0 if (m1p is None or m1p == 0) else int(m1p) * step_days,

            "M2_period": np.nan if m2p is None else float(m2p),
            "M2_day": 0 if (m2p is None or m2p == 0) else int(m2p) * step_days,

            "M3_period": np.nan if m3p is None else float(m3p),
            "M3_day": 0 if (m3p is None or m3p == 0) else int(m3p) * step_days,

            "TotalPartsAllocated": float(ship_totals.get(ship, 0.0)),

            "Req_M1_Total": float(req_m1[ship]),
            "Req_M2_Total": float(req_m2[ship]),
            "Req_M3_Total": float(req_m3[ship]),
            "Slack_vs_M2": float(ship_totals.get(ship, 0.0) - req_m2[ship]),
            "Slack_vs_M3": float(ship_totals.get(ship, 0.0) - req_m3[ship]),
        })

    readiness_df = pd.DataFrame(rows).set_index("Ship").sort_index()

    # ----------------------------
    # 4) Plotting helpers
    # ----------------------------
    def _step_points_from_times(times_dict: Dict[int, Optional[int]]):
        x = [0.0]
        y = [0.0]
        for m in (1, 2, 3):
            tau = times_dict.get(m, None)
            if tau is None:
                continue
            x.append(float(tau) * step_days)
            y.append(float(m))
        return x, y

    def _plot_ship(ax, ship_id: str, times_dict: Dict[int, Optional[int]]):
        x, y = _step_points_from_times(times_dict)
        ax.step(x, y, where="post", linewidth=3, label="Optimized (implied from x)")
        ax.set_title(f"Ship {ship_id} — Readiness Timeline")
        ax.set_xlabel("Days")
        ax.set_ylabel("Readiness Level")
        ax.set_yticks([0, 1, 2, 3])
        ax.set_yticklabels(["Start", "M1", "M2", "M3"])
        ax.invert_yaxis()
        ax.set_xlim(0, horizon_days * 1.05)
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax.axvline(horizon_days, linestyle=":", alpha=0.8)

    readiness_csv = None
    pdf_path = None
    png_dir = None

    if write_files:
        os.makedirs(outdir, exist_ok=True)

        readiness_csv = os.path.join(outdir, f"{run_tag}_readiness_table.csv")
        readiness_df.to_csv(readiness_csv)

        pdf_path = os.path.join(outdir, f"{run_tag}_readiness_timelines.pdf")
        png_dir = os.path.join(outdir, "ship_readiness_pngs")
        if make_pngs:
            os.makedirs(png_dir, exist_ok=True)

        if make_pdf:
            with PdfPages(pdf_path) as pdf:
                for ship in ships_list:
                    fig, ax = plt.subplots(figsize=(11, 4.5))
                    _plot_ship(ax, ship, milestone_time[ship])
                    fig.tight_layout()
                    pdf.savefig(fig)
                    plt.close(fig)

        if make_pngs:
            for ship in ships_list:
                fig, ax = plt.subplots(figsize=(11, 4.5))
                _plot_ship(ax, ship, milestone_time[ship])
                fig.tight_layout()
                fig.savefig(os.path.join(png_dir, f"ship_{ship}_readiness.png"), dpi=200)
                plt.close(fig)

    if show_plots:
        for ship in ships_list[: max(0, int(max_ships_show))]:
            fig, ax = plt.subplots(figsize=(11, 4.5))
            _plot_ship(ax, ship, milestone_time[ship])
            fig.tight_layout()
            plt.show()
            plt.close(fig)

    fleet_total_alloc = float(sum(ship_totals.values()))
    max_per_period = float(max(fleet_bucket_total.values())) if fleet_bucket_total else 0.0
    argmax_period = int(max(fleet_bucket_total, key=fleet_bucket_total.get)) if fleet_bucket_total else None

    if verbose:
        print(f"\n=== OPT OUTPUTS ({run_tag}) ===")
        print("Readiness table (head):")
        print(readiness_df.head(10))
        print("\n=== Sanity checks ===")
        print("Total allocated:", fleet_total_alloc)
        print("Max per period:", max_per_period, "| Period argmax:", argmax_period)
        print("Periods:", checkpoints)

    return {
        "readiness_df": readiness_df,
        "opt_ship_cp": opt_ship_cp,
        "ship_totals": dict(ship_totals),
        "fleet_bucket_total": dict(fleet_bucket_total),
        "readiness_csv": readiness_csv,
        "pdf_path": pdf_path if (write_files and make_pdf) else None,
        "png_dir": png_dir if (write_files and make_pngs) else None,
        "sanity": {
            "fleet_total_alloc": fleet_total_alloc,
            "max_per_period": max_per_period,
            "argmax_period": argmax_period,
        },
    }
