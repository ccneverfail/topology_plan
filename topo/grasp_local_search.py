"""Bounded feasible neighborhoods for the GRASP-style topology baseline.

The caller supplies the real snapshot reward and an independent feasibility
auditor. A sampled neighborhood budget is not a local/global optimality proof.
"""
from dataclasses import dataclass, field
from itertools import combinations
import math


DEFAULT_GRASP_PARAMETERS = {
    "HEURISTIC_GRASP_RESTARTS": 10,
    "HEURISTIC_GRASP_JITTER": 0.25,
    "HEURISTIC_GRASP_KEEP_BONUS": 0.08,
    "HEURISTIC_GRASP_LOCAL_SEARCH": True,
    "HEURISTIC_GRASP_LOCAL_PASSES": 2,
    "HEURISTIC_GRASP_LOCAL_MAX_EVALS": 8,
    "HEURISTIC_GRASP_LOCAL_POOL": 24,
    "HEURISTIC_GRASP_LOCAL_TRIALS": 128,
    "HEURISTIC_GRASP_IMPROVE_TOL": 1e-9,
}


@dataclass
class LocalSearchResult:
    edges: set
    value: float
    trials: int = 0
    evaluations: int = 0
    accepted: list = field(default_factory=list)
    stop_reason: str = "sample_exhausted"


def _pool(ordered, size, rng):
    """Include promising moves and a seeded sample of the remaining domain."""
    if len(ordered) <= size:
        return ordered
    head = max(1, size // 2)
    return ordered[:head] + rng.sample(ordered[head:], size - head)


def neighborhood(edges, candidates, protected, scores, rng, pool_size):
    remove = _pool(sorted(edges - protected, key=lambda e: (scores.get(e, 0.0), e)), pool_size, rng)
    add = _pool(sorted(candidates - edges, key=lambda e: (-scores.get(e, 0.0), e)), pool_size, rng)
    moves = {((), (e,)) for e in add} | {((e,), ()) for e in remove}
    moves.update(((a,), (b,)) for a in remove for b in add)
    # Degree-preserving rewiring can escape a saturated single-edge budget.
    for (a, b), (c, d) in combinations(remove, 2):
        if len({a, b, c, d}) != 4:
            continue
        for new in (((a, c), (b, d)), ((a, d), (b, c))):
            added = tuple(sorted((min(u, v), max(u, v)) for u, v in new))
            if set(added) <= candidates and not (set(added) & edges):
                moves.add((tuple(sorted(((a, b), (c, d)))), added))
    # Sorting before shuffle makes hash randomization irrelevant to move order.
    ordered = sorted(moves)
    rng.shuffle(ordered)
    return ordered


def improve_topology(initial, initial_value, candidates, protected, scores,
                     objective, feasible, rng, *, max_passes=2, max_evals=8,
                     max_trials=128, pool_size=24, tolerance=1e-9):
    """Accept strict real-reward improvements only; budgets are per restart.

    Fixed core/retained edges cannot be removed. Candidate links, typed degree
    budgets and all lower quotas are checked BEFORE an objective evaluation.
    """
    if any(int(v) != v or v < 1 for v in (max_passes, max_evals, max_trials, pool_size)):
        raise ValueError("Local-search budgets must be positive integers")
    if not math.isfinite(initial_value) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Local-search reward/tolerance must be finite")
    current = set(initial)
    protected, candidates = set(protected), set(candidates)
    if not protected <= current or not feasible(current):
        raise ValueError("Local search requires a feasible initial topology containing its protected core")
    result = LocalSearchResult(current, float(initial_value))
    for _ in range(max_passes):
        improved = False
        for removed, added in neighborhood(current, candidates, protected, scores, rng, pool_size):
            if result.trials >= max_trials or result.evaluations >= max_evals:
                result.stop_reason = "trial_budget" if result.trials >= max_trials else "evaluation_budget"
                return result
            result.trials += 1
            proposed = (current - set(removed)) | set(added)
            if not feasible(proposed):
                continue
            value = float(objective(proposed))
            result.evaluations += 1
            if not math.isfinite(value):
                raise ValueError("Nonfinite local-search objective")
            if value > result.value + tolerance:
                result.accepted.append(dict(removed=removed, added=added,
                                            before=result.value, after=value))
                current = proposed
                result.edges, result.value = current, value
                improved = True
                break
        if not improved:
            return result
    result.stop_reason = "pass_budget"
    return result
