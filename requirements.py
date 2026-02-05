"""
requirements.py

Purpose:
- Build milestone part requirements from df_debug using CASREP category logic.

Outputs:
- a_cat[(ship, part, cat)]  : total quantity by category
- a_req[(ship, part, m)]    : milestone requirement quantities by milestone m
- K                         : sparse index list of nonzero (ship, part, m)
- IJ                        : sparse index list of nonzero (ship, part)
- ships, parts              : unique ship and part lists appearing in a_req
- ships_with_cat4           : ships that have any CAT4 demand (used for M1 rule)
- diagnostics               : summary stats and checks

Milestones:
  m=1: CAT4 only  (but ONLY for ships that have any CAT4 demand overall)
  m=2: CAT4 + CAT3
  m=3: CAT4 + CAT3 + CAT2

Rule preserved:
- If a ship has NO CAT4 demand overall, treat Milestone 1 as achieved at Day 0.
  => M1 requires 0 parts for that ship (no (ship,*,1) entries).
"""
from typing import Dict, Any, List, Optional
import pandas as pd
from collections import defaultdict
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np

from collections import defaultdict
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np

def build_requirements_aijm(
    df_debug: pd.DataFrame,
    ship_col: str,
    part_col: str,
    cat_col: str,
    ships_to_use: List[str],
    qty_col: str = "QUANTITY",              # kept for compatibility; not used in requisition mode
    milestones: Optional[List[int]] = None,
    cat_count_mode: str = "requisitions",   # "requisitions" or "quantity"
    requisition_col: str = "REQUISITION",
    verbose: bool = True,
) -> Dict[str, Any]:
    if milestones is None:
        milestones = [1, 2, 3]
    milestones = sorted({int(m) for m in milestones})

    df = df_debug.copy()
    df[ship_col] = df[ship_col].astype(str)
    df[part_col] = df[part_col].astype(str)
    df[cat_col] = pd.to_numeric(df[cat_col], errors="coerce")

    ships_to_use = list(map(str, ships_to_use))
    df = df[df[ship_col].isin(ships_to_use)].copy()

    # -----------------------------
    # Milestone thresholds (INCLUSIVE / NESTED)
    # -----------------------------
    threshold_by_m = {1: 4, 2: 3, 3: 2}
    for m in milestones:
        if m not in threshold_by_m:
            raise ValueError(f"Unsupported milestone m={m}. threshold_by_m only has {list(threshold_by_m.keys())}")

    # -----------------------------
    # Build a_req
    # -----------------------------
    a_req = defaultdict(float)

    if cat_count_mode not in ("requisitions", "quantity"):
        raise ValueError("cat_count_mode must be 'requisitions' or 'quantity'")

    if cat_count_mode == "requisitions":
        if requisition_col not in df.columns:
            raise ValueError(f"cat_count_mode='requisitions' requires column '{requisition_col}'")

        # Keep ONE row per (Ship, NIIN, Requisition) so each requisition counts once
        df["_REQ_KEY_"] = (
            df[ship_col].astype(str) + "||" +
            df[part_col].astype(str) + "||" +
            df[requisition_col].astype(str)
        )
        df_u = df.drop_duplicates(subset=["_REQ_KEY_"]).copy()

        # Count requisitions into milestones using nested thresholds
        for _, r in df_u.iterrows():
            ship = str(r[ship_col])
            niin = str(r[part_col])
            cat = r[cat_col]
            if pd.isna(cat):
                continue
            cat = int(cat)

            for m in milestones:
                if cat >= threshold_by_m[m]:
                    a_req[(ship, niin, m)] += 1.0

    else:
        # quantity mode (original behavior, but nested)
        df[qty_col] = pd.to_numeric(df[qty_col], errors="coerce").fillna(0.0)
        for _, r in df.iterrows():
            ship = str(r[ship_col])
            niin = str(r[part_col])
            cat = r[cat_col]
            if pd.isna(cat):
                continue
            cat = int(cat)
            q = float(r[qty_col])
            if q <= 0:
                continue

            for m in milestones:
                if cat >= threshold_by_m[m]:
                    a_req[(ship, niin, m)] += q

    # -----------------------------
    # Build sets K and IJ from a_req
    # -----------------------------
    ships = sorted({s for (s, j, m) in a_req.keys()})
    parts = sorted({j for (s, j, m) in a_req.keys()})
    K = sorted({(s, j, int(m)) for (s, j, m), v in a_req.items() if float(v) > 0})
    IJ = sorted({(s, j) for (s, j, m), v in a_req.items() if float(v) > 0})

    if verbose:
        total_by_m = {m: 0.0 for m in milestones}
        for (s, j, m), v in a_req.items():
            total_by_m[int(m)] += float(v)

        for m in milestones:
            print(f"Total milestone requirements (sum of a_req) by m={m}: {total_by_m[m]}")

        ok_nested = True
        for m_prev, m_next in zip(milestones[:-1], milestones[1:]):
            if total_by_m[m_next] + 1e-9 < total_by_m[m_prev]:
                ok_nested = False
        print("Nested milestone totals nondecreasing:", ok_nested)

        if cat_count_mode == "requisitions":
            # helpful sanity: how many unique requisitions per ship overall
            uniq_reqs = df_u.groupby(ship_col)["_REQ_KEY_"].nunique().sort_index()
            print("Unique requisitions per ship (all cats):")
            print(uniq_reqs)

    return {
        "a_req": dict(a_req),
        "ships": ships,
        "parts": parts,
        "K": K,
        "IJ": IJ,
    }
