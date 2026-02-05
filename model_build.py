"""
model_build.py

Purpose:
- Build the parts-only Pyomo MILP (bucketed time) for your thesis.
- This module ONLY builds the optimization model (no solving, no file I/O).
- Inputs are produced by:
    config.py        -> setup["T"], setup["c_jt"], etc.
    requirements.py  -> a_req, ships, parts, K, IJ

Model (as in your Chapter 2):
- Decision variables:
    x[i,j,t] : integer qty of part j allocated to ship i in period t
    q[i,m,t] : binary indicator that ship i achieves milestone m by end of period t
- Constraints:
    (C1) Part availability by part type and time (cumulative inventory optional)
    (C2) Milestone implication: if q[i,m,t]=1 then allocations meet a_req up to time t
- Objective:
    maximize sum_{i,m,t} q[i,m,t] * (v_m - v_{m-1})
"""

from typing import Dict, Tuple, List, Any

from pyomo.environ import (
    ConcreteModel, Set, Param, Var, Constraint, Objective,
    NonNegativeIntegers, Binary, maximize
)


def build_parts_only_model_bucket_time(
    ships: List[str],
    parts: List[str],
    IJ: List[Tuple[str, str]],
    K: List[Tuple[str, str, int]],
    a_req: Dict[Tuple[str, str, int], float],    # (i,j,m) -> required qty
    c_jt: Dict[Tuple[str, int], float],          # (j,t) -> arrivals in period t
    T_periods: List[int],                        # [1..N]
    score_map: Dict[int, float],                 # {0:0,1:10,2:50,3:100}
    step_days: int = 5,
    use_cumulative_inventory: bool = True,       # unused arrivals carry forward if True
) -> ConcreteModel:
    """
    Parts-only MILP aligned with your original code.

    Sets: I, J, T, M={1,2,3}
    Params:
      a[i,j,m] on sparse K
      c[j,t]   arrivals by (part,time)
      vdelta[m] incremental readiness weights
    Vars:
      x[i,j,t] integer allocations
      q[i,m,t] binary achievement indicators
    Constraints:
      (C1) part availability
      (C2) milestone implication on sparse K
    Objective:
      reward early readiness via sum_{i,m,t} q[i,m,t] * (v_m - v_{m-1})
    """

    mdl = ConcreteModel(name="PartsOnly_ILP_BucketTime")

    # -----------------------------
    # Sets
    # -----------------------------
    mdl.I = Set(initialize=list(ships), ordered=True)
    mdl.J = Set(initialize=list(parts), ordered=True)
    mdl.T = Set(initialize=list(T_periods), ordered=True)
    mdl.M = Set(initialize=[1, 2, 3], ordered=True)

    mdl.IJ = Set(dimen=2, initialize=list(IJ))   # sparse ship-part pairs
    mdl.K  = Set(dimen=3, initialize=list(K))    # sparse (i,j,m) where a_req>0

    # -----------------------------
    # Params
    # -----------------------------
    def a_init(model, i, j, m):
        return float(a_req.get((i, j, int(m)), 0.0))
    mdl.a = Param(mdl.K, initialize=a_init, within=None)

    def c_init(model, j, t):
        return float(c_jt.get((j, int(t)), 0.0))
    mdl.c = Param(mdl.J, mdl.T, initialize=c_init, within=None)

    # objective weights: incremental readiness delta
    v_level = {m: float(score_map[m]) for m in [0, 1, 2, 3]}
    v_delta = {
        1: v_level[1] - v_level[0],
        2: v_level[2] - v_level[1],
        3: v_level[3] - v_level[2],
    }

    def vdelta_init(model, m):
        return float(v_delta[int(m)])
    mdl.vdelta = Param(mdl.M, initialize=vdelta_init, within=None)

    # -----------------------------
    # Vars
    # -----------------------------
    mdl.x = Var(mdl.IJ, mdl.T, within=NonNegativeIntegers)  # x_ijt
    mdl.q = Var(mdl.I, mdl.M, mdl.T, within=Binary)         # q_imt

    # -----------------------------
    # Objective
    # -----------------------------
    mdl.Obj = Objective(
        expr=sum(mdl.q[i, m, t] * mdl.vdelta[m] for i in mdl.I for m in mdl.M for t in mdl.T),
        sense=maximize
    )

    # -----------------------------
    # Constraints
    # -----------------------------

    # (C1) Part availability per type j and period t
    if use_cumulative_inventory:
        # cumulative: allocations up to t cannot exceed cumulative arrivals up to t
        def part_avail_rule(model, j, t):
            return (
                sum(model.x[i, j, tt]
                    for (i, jj) in model.IJ if jj == j
                    for tt in model.T if tt <= t)
                <=
                sum(model.c[j, tt] for tt in model.T if tt <= t)
            )
        mdl.PartAvailability = Constraint(mdl.J, mdl.T, rule=part_avail_rule)
    else:
        # non-cumulative: allocations in period t cannot exceed arrivals in period t
        def part_avail_rule(model, j, t):
            return sum(model.x[i, j, t] for (i, jj) in model.IJ if jj == j) <= model.c[j, t]
        mdl.PartAvailability = Constraint(mdl.J, mdl.T, rule=part_avail_rule)

    # (C2) Milestone implication:
    # If q_imt=1 then cumulative deliveries up to t must satisfy a_ijm
    def milestone_rule(model, i, j, m, t):
        return (
            sum(model.x[i, j, tt] for tt in model.T if tt <= t)
            >=
            model.a[i, j, m] * model.q[i, m, t]
        )
    mdl.MilestoneImplication = Constraint(mdl.K, mdl.T, rule=milestone_rule)
    # Convenience: store for reporting
    mdl._step_days = int(step_days)
    
    # (C3) Milestone nesting: cannot achieve higher milestone without lower milestone
# q[i,1,t] >= q[i,2,t] >= q[i,3,t] -- Might need to remove
    def milestone_nesting_12(model, i, t):
        return model.q[i, 1, t] >= model.q[i, 2, t]

    def milestone_nesting_23(model, i, t):
        return model.q[i, 2, t] >= model.q[i, 3, t]

    mdl.MilestoneNesting12 = Constraint(mdl.I, mdl.T, rule=milestone_nesting_12)
    mdl.MilestoneNesting23 = Constraint(mdl.I, mdl.T, rule=milestone_nesting_23)

    return mdl

