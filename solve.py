"""
solve.py

Purpose:
- Solve a built Pyomo model using a specified MILP solver (default: GLPK).
- Keep solving logic isolated from data prep (config.py) and model construction (model_build.py).
- Return the Pyomo solver results object and print a short solver summary.
"""

from typing import Optional, Any, Dict

from pyomo.environ import value
from pyomo.opt import SolverFactory, TerminationCondition


def solve_model(
    mdl,
    solver_name: str = "glpk",
    time_limit_sec: int = 600,
    tee: bool = True,
    solver_options: Optional[Dict[str, Any]] = None,
):
    """
    Solve a Pyomo model.

    Parameters
    ----------
    mdl : pyomo.environ.ConcreteModel
        Model created by model_build.py.
    solver_name : str
        Solver to use ("glpk" by default).
    time_limit_sec : int
        Time limit for solver (best-effort; depends on solver support).
    tee : bool
        If True, print solver output during solve.
    solver_options : dict
        Optional additional solver options (merged with time limit option when possible).

    Returns
    -------
    results : SolverResults
        Results object returned by Pyomo.
    """

    opt = SolverFactory(solver_name)
    if opt is None:
        raise RuntimeError(f"Could not create solver '{solver_name}'. Is it installed and on PATH?")

    # Apply options (best-effort; different solvers support different keys)
    if solver_options:
        for k, v in solver_options.items():
            try:
                opt.options[k] = v
            except Exception:
                pass

    # Time limit: try common patterns
    try:
        # GLPK (often uses tmlim)
        opt.options["tmlim"] = int(time_limit_sec)
    except Exception:
        pass

    # Solve
    results = opt.solve(mdl, tee=tee)

    # Summary
    term = results.solver.termination_condition
    ok = term in (TerminationCondition.optimal, TerminationCondition.feasible)

    print("\n=== Solver summary ===")
    print("Solver:", solver_name)
    print("Status:", results.solver.status)
    print("Termination:", term)

    if ok:
        try:
            print("Objective value:", float(value(mdl.Obj)))
        except Exception:
            print("Objective value: (unable to evaluate)")
    else:
        print("No feasible/optimal solution.")

    return results
