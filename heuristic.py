# -*- coding: utf-8 -*-
"""
Traditional topology planning baselines for inter-layer + SGL planning.

Reference task flow:
  eval/eval_window_gs_isl_score_interlayer_sgl_dqn_attnctx.py

Outputs:
  ./runs_heuristic_norm/<method>/
    - eval_step.csv
    - steps/edges_static.json
    - steps/edges_txxxxx.json
"""

import argparse
import csv
import json
import logging
import math
import os
import random
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import networkx as nx
import numpy as np
from tqdm import tqdm

from config.config import cfg
from utils.revision_audit import (save_run_manifest, finish_run_manifest, append_step_audit, metric_columns, metric_record)
from data.loader_adapter import EdgeCand, load_everything
from data.state import StateInterLayer, make_state_interlayer
from topo.bmatch import (
    bmatch_with_requirements_interlayer_sgl,
    safe_greedy_bmatch,
    two_opt_placeholder,
)
from topo.conn_gain import conn_gain_A
from topo.graph_utils import (
    C_LIGHT,
    avg_hop_delay,
    build_keep_graph,
    largest_component_ratio,
    llh_to_ecef_distance_m,
    remove_E_core_graph,
    switch_count,
)
from topo.intra_backbone import build_intra_backbone
from topo.grasp_local_search import DEFAULT_GRASP_PARAMETERS, improve_topology
from utils.revision_audit import state_audit

RemVisType = Union[Dict[Tuple[int, int], float], Callable[[int, int], float]]

ROBUSTNESS_COLS = [
    "min_degree",
    "avg_degree",
    "degree_q25",
    "degree_q50",
    "degree_q75",
    "edge_connectivity_lambda",
    "edge_connectivity_algo",
    "bridges_fraction",
    "articulation_fraction",
    "largest_2edge_component_fraction",
    "largest_biconnected_component_fraction",
    "algebraic_connectivity",
    "global_efficiency",
    "avg_shortest_path_on_giant",
    "robustness_random_R",
    "robustness_targeted_by_degree_R",
]

HEURISTIC_TIMING_COLS = [
    "graph_s", "nn_s", "heuristic_score_s", "decode_s", "audit_s",
    "online_objective_s", "planner_wall_s", "offline_eval_s", "decoder_calls",
]

GRASP_COLS = ["grasp_local_enabled", "grasp_restarts", "grasp_objective_evaluations",
              "grasp_neighbor_trials", "grasp_neighbors_evaluated", "grasp_accepted_moves",
              "grasp_initial_best_reward", "grasp_final_reward", "grasp_local_gain"]


def grasp_parameters():
    return {name: getattr(cfg, name, value) for name, value in DEFAULT_GRASP_PARAMETERS.items()}

# Evaluation uses explicit t_begin/t_end, defaulting to cfg.TEST_T_START/END.


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def make_max_deg(layer_map: Dict[int, str]) -> List[int]:
    out = []
    for i in range(len(layer_map)):
        L = layer_map[i]
        if L == "LEO":
            out.append(cfg.MAX_DEG_LEO)
        elif L == "MEO":
            out.append(cfg.MAX_DEG_MEO)
        elif L == "GEO":
            out.append(cfg.MAX_DEG_GEO)
        elif L == "GS":
            out.append(cfg.MAX_DEG_GS)
        else:
            out.append(cfg.MAX_LINK)
    return out


def _max_deg_isl(layer_map: Dict[int, str]) -> List[int]:
    out = []
    for i in range(len(layer_map)):
        L = layer_map[i]
        if L == "LEO":
            out.append(int(getattr(cfg, "MAX_DEG_ISL_LEO", cfg.MAX_DEG_LEO)))
        elif L == "MEO":
            out.append(int(getattr(cfg, "MAX_DEG_ISL_MEO", cfg.MAX_DEG_MEO)))
        elif L == "GEO":
            out.append(int(getattr(cfg, "MAX_DEG_ISL_GEO", cfg.MAX_DEG_GEO)))
        else:
            out.append(0)
    return out


def _max_deg_sgl(layer_map: Dict[int, str]) -> List[int]:
    out = []
    for i in range(len(layer_map)):
        L = layer_map[i]
        if L == "LEO":
            out.append(int(getattr(cfg, "MAX_DEG_SGL_LEO", 0)))
        elif L == "MEO":
            out.append(int(getattr(cfg, "MAX_DEG_SGL_MEO", 0)))
        elif L == "GEO":
            out.append(int(getattr(cfg, "MAX_DEG_SGL_GEO", 0)))
        elif L == "GS":
            out.append(int(getattr(cfg, "MAX_DEG_SGL_GS", cfg.MAX_DEG_GS)))
        else:
            out.append(0)
    return out


def _is_sgl(u: int, v: int, layer_map: Dict[int, str]) -> bool:
    return (layer_map[u] == "GS") or (layer_map[v] == "GS")


def _normalize_scores(x: Dict[Tuple[int, int], float]) -> Dict[Tuple[int, int], float]:
    if not x:
        return {}
    vals = list(x.values())
    lo, hi = min(vals), max(vals)
    if hi - lo <= 1e-12:
        return {k: 0.0 for k in x}
    inv = 1.0 / (hi - lo)
    return {k: (v - lo) * inv for k, v in x.items()}


def _normalize_edge_scalars(inv_delay: float, rem_vis: float, cg: float) -> Tuple[float, float, float]:
    """
    Keep heuristic scalar preprocessing aligned with train_tvg.edge_features.
    """
    if not bool(getattr(cfg, "EDGE_FEAT_NORM", True)):
        return float(inv_delay), float(rem_vis), float(cg)

    inv_cap = max(1e-6, float(getattr(cfg, "EDGE_INV_DELAY_CAP", 1000.0)))
    vis_cap = max(1e-6, float(getattr(cfg, "EDGE_REM_VIS_CAP_MIN", 60.0)))
    cg_scale = max(1e-6, float(getattr(cfg, "EDGE_CONN_GAIN_SCALE", 2.0)))

    inv_delay_c = min(max(float(inv_delay), 0.0), inv_cap)
    inv_norm = float(np.log1p(inv_delay_c) / np.log1p(inv_cap))

    rem_vis_c = min(max(float(rem_vis), 0.0), vis_cap)
    vis_norm = float(rem_vis_c / vis_cap)

    cg_norm = float(np.tanh(float(cg) / cg_scale))
    return inv_norm, vis_norm, cg_norm


def _build_edge_feature_maps(
    state: StateInterLayer,
) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], float], Dict[Tuple[int, int], float], Dict[Tuple[int, int], float]]:
    inv_delay: Dict[Tuple[int, int], float] = {}
    rem_vis: Dict[Tuple[int, int], float] = {}
    conn_gain: Dict[Tuple[int, int], float] = {}
    keep_flag: Dict[Tuple[int, int], float] = {}

    prev_norm = {(min(u, v), max(u, v)) for (u, v) in state.E_prev}

    for e in state.cand_edges:
        u, v = (e.u, e.v) if e.u < e.v else (e.v, e.u)
        key = (u, v)
        if not math.isfinite(e.dist_m) or e.dist_m <= 0:
            raise ValueError(f"Missing/invalid distance for candidate {key}: {e.dist_m}")
        inv_delay_val = C_LIGHT / e.dist_m
        rem_vis_val = max(float(e.rem_vis_min), 0.0)
        conn_gain_val = conn_gain_A(
            u,
            v,
            state.deg_base,
            state.comp_id,
            state.layer_map,
            state.plane_map,
            b1=cfg.CG_B1,
            b2=cfg.CG_B2,
            b3=cfg.CG_B3,
            b4=cfg.CG_B4,
            eps=cfg.CG_EPS,
        )
        inv_delay_val, rem_vis_val, conn_gain_val = _normalize_edge_scalars(
            inv_delay_val,
            rem_vis_val,
            conn_gain_val,
        )
        inv_delay[key] = inv_delay_val
        rem_vis[key] = rem_vis_val
        conn_gain[key] = conn_gain_val
        keep_flag[key] = 1.0 if key in prev_norm else 0.0
    return inv_delay, rem_vis, conn_gain, keep_flag


def _score_delay_greedy(
    state: StateInterLayer,
) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], float]]:
    inv_delay, rem_vis, _, _ = _build_edge_feature_maps(state)
    return _normalize_scores(inv_delay), rem_vis


def _score_stability_greedy(
    state: StateInterLayer,
) -> Tuple[Dict[Tuple[int, int], float], Dict[Tuple[int, int], float]]:
    inv_delay, rem_vis, conn_gain, keep_flag = _build_edge_feature_maps(state)
    s_inv = _normalize_scores(inv_delay)
    s_vis = _normalize_scores(rem_vis)
    s_cg = _normalize_scores(conn_gain)
    scores: Dict[Tuple[int, int], float] = {}
    w_inv = float(getattr(cfg, "HEURISTIC_W_INV_DELAY", 0.45))
    w_vis = float(getattr(cfg, "HEURISTIC_W_REM_VIS", 0.20))
    w_cg = float(getattr(cfg, "HEURISTIC_W_CONN_GAIN", 0.20))
    w_keep = float(getattr(cfg, "HEURISTIC_W_KEEP", 0.35))
    for e in s_inv.keys():
        # weighted traditional heuristic (distance + visibility + structure + switch stability)
        scores[e] = (
            w_inv * s_inv[e]
            + w_vis * s_vis[e]
            + w_cg * s_cg[e]
            + w_keep * keep_flag[e]
        )
    return scores, rem_vis


def _decode_with_bmatch(
    state: StateInterLayer, scores: Dict[Tuple[int, int], float]
) -> Set[Tuple[int, int]]:
    max_deg = make_max_deg(state.layer_map)
    deg_isl_used = list(state.deg_isl_used)
    result = bmatch_with_requirements_interlayer_sgl(
        scores=scores,
        max_deg=max_deg,
        E_core=state.E_core,
        visible_pairs=state.visible_pairs, E_prev=state.E_prev,
        layer_map=state.layer_map,
        plane_map=state.plane_map,
        deg_isl_used=deg_isl_used,
        N=len(state.nodes),
        require_gs_per_layer=True,
        max_repair_steps=int(getattr(cfg, "MAX_REPAIR_STEPS", 256)),
        return_result=True,
    )
    timings = getattr(state, "heuristic_timings", None)
    if timings is not None:
        timings["decode_s"] += result.decode_s
        timings["audit_s"] += result.audit_s
        timings["decoder_calls"] += 1
    return result.edges


def _iterative_max_weight_matching(
    state: StateInterLayer, scores: Dict[Tuple[int, int], float]
) -> Set[Tuple[int, int]]:
    N = len(state.nodes)
    max_isl = _max_deg_isl(state.layer_map)
    max_sgl = _max_deg_sgl(state.layer_map)
    used_isl = list(state.deg_isl_used)
    used_sgl = [0] * N
    picked: Set[Tuple[int, int]] = set()

    rounds = int(max(max(max_isl), max(max_sgl), 1))

    def feasible(u: int, v: int) -> bool:
        if (u, v) in picked:
            return False
        if _is_sgl(u, v, state.layer_map):
            return (used_sgl[u] < max_sgl[u]) and (used_sgl[v] < max_sgl[v])
        return (used_isl[u] < max_isl[u]) and (used_isl[v] < max_isl[v])

    for _ in range(rounds):
        G = nx.Graph()
        G.add_nodes_from(range(N))
        for (u, v), s in scores.items():
            if feasible(u, v):
                G.add_edge(u, v, weight=float(s))
        if G.number_of_edges() == 0:
            break
        M = nx.algorithms.matching.max_weight_matching(
            G, maxcardinality=False, weight="weight"
        )
        if not M:
            break

        add_cnt = 0
        for a, b in M:
            u, v = (a, b) if a < b else (b, a)
            if not feasible(u, v):
                continue
            picked.add((u, v))
            if _is_sgl(u, v, state.layer_map):
                used_sgl[u] += 1
                used_sgl[v] += 1
            else:
                used_isl[u] += 1
                used_isl[v] += 1
            add_cnt += 1
        if add_cnt == 0:
            break
    return picked


def _plan_delay_greedy(
    state: StateInterLayer, db, rng: random.Random
) -> Tuple[Set[Tuple[int, int]], Dict[Tuple[int, int], float]]:
    scores, rem_vis = _score_delay_greedy(state)
    E_t = _decode_with_bmatch(state, scores)
    return E_t, rem_vis


def _plan_stability_greedy(
    state: StateInterLayer, db, rng: random.Random
) -> Tuple[Set[Tuple[int, int]], Dict[Tuple[int, int], float]]:
    scores, rem_vis = _score_stability_greedy(state)
    E_t = _decode_with_bmatch(state, scores)
    return E_t, rem_vis


def _plan_graph_matching(
    state: StateInterLayer, db, rng: random.Random
) -> Tuple[Set[Tuple[int, int]], Dict[Tuple[int, int], float]]:
    base_scores, rem_vis = _score_stability_greedy(state)
    picked = _iterative_max_weight_matching(state, base_scores)
    scores = dict(base_scores)
    boost = float(getattr(cfg, "HEURISTIC_MATCHING_BOOST", 5.0))
    for e in picked:
        scores[e] = scores.get(e, 0.0) + boost
    E_t = _decode_with_bmatch(state, scores)
    return E_t, rem_vis


def _plan_local_search_2opt(
    state: StateInterLayer, db, rng: random.Random
) -> Tuple[Set[Tuple[int, int]], Dict[Tuple[int, int], float]]:
    base_scores, rem_vis = _score_stability_greedy(state)
    E_init = _decode_with_bmatch(state, base_scores)
    E_dyn = remove_E_core_graph(state.E_core, E_init)

    if len(E_dyn) >= 2:
        E_dyn_opt = two_opt_placeholder(
            E_sel=set(E_dyn),
            scores=base_scores,
            max_deg=make_max_deg(state.layer_map),
            max_swaps=int(getattr(cfg, "HEURISTIC_2OPT_MAX_SWAPS", 80)),
        )
    else:
        E_dyn_opt = set(E_dyn)

    scores = dict(base_scores)
    boost = float(getattr(cfg, "HEURISTIC_2OPT_BOOST", 4.0))
    for e in E_dyn_opt:
        scores[e] = scores.get(e, 0.0) + boost
    E_t = _decode_with_bmatch(state, scores)
    return E_t, rem_vis


def _plan_grasp_multistart(
    state: StateInterLayer, db, rng: random.Random
) -> Tuple[Set[Tuple[int, int]], Dict[Tuple[int, int], float]]:
    base_scores, rem_vis = _score_stability_greedy(state)
    parameters = grasp_parameters()
    restarts = int(parameters["HEURISTIC_GRASP_RESTARTS"])
    jitter = float(parameters["HEURISTIC_GRASP_JITTER"])
    if restarts < 1 or not math.isfinite(jitter) or jitter < 0:
        raise ValueError("GRASP-style multistart requires restarts >= 1 and finite jitter >= 0")
    dist_m_t = _true_dist_map_for_t(db, state.t)
    # Always consume the same two parent draws, even when local search is OFF.
    # Local probing therefore cannot perturb future construction randomness.
    construction_rng = random.Random(rng.getrandbits(64))
    local_seed = rng.getrandbits(64)
    timings = getattr(state, "heuristic_timings", None)
    cache = {}
    evaluations = 0

    def objective(edges):
        nonlocal evaluations
        key = frozenset(edges)
        if key not in cache:
            from train_tvg import compute_step_metrics
            started = time.perf_counter()
            value = float(compute_step_metrics(edges, state.E_prev, db, state.t, dist_m_t)[-1])
            if timings is not None:
                timings["online_objective_s"] += time.perf_counter() - started
            if not math.isfinite(value):
                raise ValueError("Nonfinite GRASP selection objective")
            cache[key] = value
            evaluations += 1
        return cache[key]

    constructions = []
    for restart in range(restarts):
        noisy = {}
        use_base_scores = restart == 0 and not bool(getattr(cfg, "HEURISTIC_GRASP_PERTURB_FIRST", False))
        # Stable edge order makes the random stream independent of dict insertion.
        for e, s in sorted(base_scores.items()):
            keep_bonus = float(parameters["HEURISTIC_GRASP_KEEP_BONUS"]) if e in state.E_prev else 0.0
            noisy[e] = s if use_base_scores else s + keep_bonus + construction_rng.uniform(-jitter, jitter)
        E_try = _decode_with_bmatch(state, noisy)
        constructions.append((set(E_try), objective(E_try)))
    best_E, initial_best = max(constructions, key=lambda item: item[1])
    best_val = initial_best
    enabled = bool(parameters["HEURISTIC_GRASP_LOCAL_SEARCH"])
    protected = set(state.E_core)
    if cfg.HARD_RETAIN:
        protected |= state.E_prev & state.visible_pairs
    candidates = {e for e, q in base_scores.items()
                  if cfg.FILL_OPTIONAL_TO_CAPACITY or q >= cfg.OPTIONAL_SCORE_THRESHOLD}
    trace = []
    for restart, (initial, value) in enumerate(constructions):
        if not enabled:
            break

        def feasible(edges):
            started = time.perf_counter()
            valid = state_audit(edges, state)["feasible"]
            if timings is not None:
                timings["audit_s"] += time.perf_counter() - started
            return valid

        result = improve_topology(
            initial, value, candidates, protected, base_scores, objective, feasible,
            random.Random(local_seed ^ restart),
            max_passes=parameters["HEURISTIC_GRASP_LOCAL_PASSES"],
            max_evals=parameters["HEURISTIC_GRASP_LOCAL_MAX_EVALS"],
            max_trials=parameters["HEURISTIC_GRASP_LOCAL_TRIALS"],
            pool_size=parameters["HEURISTIC_GRASP_LOCAL_POOL"],
            tolerance=parameters["HEURISTIC_GRASP_IMPROVE_TOL"],
        )
        trace.append(dict(restart=restart, initial_reward=value, final_reward=result.value,
                          trials=result.trials, evaluations=result.evaluations,
                          accepted=result.accepted, stop_reason=result.stop_reason))
        if result.value > best_val:
            best_E, best_val = result.edges, result.value
    state.grasp_stats = dict(
        grasp_local_enabled=int(enabled), grasp_restarts=restarts,
        grasp_objective_evaluations=evaluations,
        grasp_neighbor_trials=sum(item["trials"] for item in trace),
        grasp_neighbors_evaluated=sum(item["evaluations"] for item in trace),
        grasp_accepted_moves=sum(len(item["accepted"]) for item in trace),
        grasp_initial_best_reward=initial_best, grasp_final_reward=best_val,
        grasp_local_gain=best_val-initial_best)
    state.grasp_trace = dict(parameters=parameters, restarts=trace, summary=state.grasp_stats)
    return best_E, rem_vis


PLANNERS: Dict[
    str, Callable[[StateInterLayer, Any, random.Random], Tuple[Set[Tuple[int, int]], Dict[Tuple[int, int], float]]]
] = {
    "delay_greedy": _plan_delay_greedy,
    "stability_greedy": _plan_stability_greedy,
    "graph_matching": _plan_graph_matching,
    "local_search_2opt": _plan_local_search_2opt,
    "grasp_multistart": _plan_grasp_multistart,
}

METHOD_ALIASES = {
    "heuristic": "stability_greedy",
    "delay": "delay_greedy",
    "matching": "graph_matching",
    "graph_match": "graph_matching",
    "2opt": "local_search_2opt",
    "grasp": "grasp_multistart",
}


def _true_dist_map_for_t(db, t: int) -> Dict[Tuple[int, int], float]:
    # The same candidate-distance geometry/cache as learned-model evaluation.
    from train_tvg import build_true_dist_map_for_t
    return build_true_dist_map_for_t(db, t)


def _lookahead_score_true(
    E0: Set[Tuple[int, int]], db, t0: int, window_w: int
) -> float:
    t1 = min(t0 + window_w, db.time_steps - 1)
    E_prev = set()
    E = set(E0)
    total = 0.0
    for tau, tt in enumerate(range(t0, t1 + 1)):
        V = db.vis_matrix[tt]
        E = {(u, v) for (u, v) in E if V[min(u, v), max(u, v)] == 1}
        dist_m = _true_dist_map_for_t(db, tt)
        N = len(db.nodes_by_t[tt])
        conn = largest_component_ratio(E, N)
        hop, delay = avg_hop_delay(
            E,
            N,
            dist_m,
            num_anchors=int(getattr(cfg, "EVAL_NUM_ANCHORS", 80)),
        )
        sw = switch_count(E, E_prev) if tau > 0 else 0
        r = (
            cfg.R_A1_CONN * (conn - 1)
            - cfg.R_A2_DELAY * delay
            - cfg.R_A3_HOP * hop
            - cfg.R_A4_SWITCH * sw
        )
        total += (cfg.GAMMA ** tau) * r
        E_prev = set(E)
    return total


def _node_label(local_idx: int, state: StateInterLayer, db) -> str:
    node = state.nodes[local_idx]
    oid = int(node.id)
    layer = state.layer_map[local_idx]
    name = None
    if getattr(db, "sat_id_map", None) is not None:
        name = db.sat_id_map.get(oid, None)

    if layer == "GS":
        if name is None:
            name = f"GS{oid}"
        return f"Facility/{name}"
    if name is None:
        name = f"{layer}{oid}"
    return f"Satellite/{name}"


def _is_gs(local_idx: int, state: StateInterLayer) -> bool:
    return state.layer_map[local_idx] == "GS"


def _get_rem_vis(u: int, v: int, rem_vis: RemVisType) -> Any:
    try:
        if callable(rem_vis):
            val = float(rem_vis(u, v))
        else:
            key = (min(u, v), max(u, v))
            if key in rem_vis:
                val = float(rem_vis[key])
            else:
                val = float(rem_vis.get((u, v), rem_vis.get((v, u), float("nan"))))
    except Exception:
        val = float("nan")
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def _save_dynamic_topology_json(
    E_t: Set[Tuple[int, int]],
    state: StateInterLayer,
    db,
    rem_vis: RemVisType,
    out_path: str,
) -> None:
    E_t_remove_core = remove_E_core_graph(E_core=state.E_core, E_t=E_t)
    arr = []
    for (u, v) in sorted({(min(a, b), max(a, b)) for (a, b) in E_t}):
        edge_type = "2" if (u,v) in state.E_core else ("0" if (_is_gs(u, state) or _is_gs(v, state)) else "1")
        edge_rem_vis = _get_rem_vis(u, v, rem_vis)
        arr.append(
            {
                "src": _node_label(u, state, db),
                "dst": _node_label(v, state, db),
                "type": edge_type,
                "edge_rem_vis": edge_rem_vis,
            }
        )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(arr, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())


def _save_static_topology_json(state: StateInterLayer, db, out_path: str) -> None:
    arr = []
    for (u, v) in sorted({(min(a, b), max(a, b)) for (a, b) in state.E_core}):
        arr.append(
            {
                "src": _node_label(u, state, db),
                "dst": _node_label(v, state, db),
                "type": "2",
                "edge_rem_vis": "null",
            }
        )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(arr, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())


def robustness_curve(
    G: nx.Graph, order: List[int], steps: Optional[int] = None
) -> Tuple[List[float], List[float]]:
    if steps is None:
        steps = int(getattr(cfg, "ROBUSTNESS_STEPS", 120))
    Gc = G.copy()
    n = Gc.number_of_nodes()
    if n == 0:
        return [0.0], [0.0]
    step = max(1, math.ceil(n / steps))
    q: List[float] = []
    S: List[float] = []
    removed = 0
    for _ in range(0, n + 1, step):
        if Gc.number_of_nodes() > 0:
            sizes = [len(c) for c in nx.connected_components(Gc)]
            s = (max(sizes) / n) if sizes else 0.0
        else:
            s = 0.0
        q.append(removed / n)
        S.append(s)
        if removed >= n:
            break
        batch = order[removed : removed + step]
        Gc.remove_nodes_from(batch)
        removed += len(batch)
    return q, S


def robustness_index(q: List[float], S: List[float]) -> float:
    area = 0.0
    for i in range(1, len(q)):
        dq = q[i] - q[i - 1]
        area += 0.5 * (S[i] + S[i - 1]) * dq
    return float(area)


def nx_from_edge_set(
    E_t: Set[Tuple[int, int]], N: Optional[int] = None, nodes: Optional[List[int]] = None
) -> nx.Graph:
    G = nx.Graph()
    if nodes is not None:
        G.add_nodes_from(nodes)
    elif N is not None:
        G.add_nodes_from(range(N))
    else:
        inferred = set()
        for u, v in E_t:
            inferred.add(u)
            inferred.add(v)
        G.add_nodes_from(inferred)
    G.add_edges_from([(u, v) for (u, v) in E_t if u != v])
    return G


def compute_metrics_for_graph(
    G: nx.Graph, steps: Optional[int] = None, seed: int = 42
) -> Tuple[Dict[str, Any], Tuple[List[float], List[float], List[float], List[float]]]:
    if steps is None:
        steps = int(getattr(cfg, "ROBUSTNESS_STEPS", 120))
    n, m = G.number_of_nodes(), G.number_of_edges()
    comps = list(nx.connected_components(G))
    is_conn = len(comps) == 1
    giant = max(comps, key=len) if comps else set()

    deg_vals = [d for _, d in G.degree()]
    delta = min(deg_vals) if deg_vals else 0
    avg_deg = (sum(deg_vals) / n) if n else 0.0
    if deg_vals:
        q25, q50, q75 = np.percentile(deg_vals, [25, 50, 75]).tolist()
    else:
        q25 = q50 = q75 = 0.0

    bridges = list(nx.bridges(G))
    arts = list(nx.articulation_points(G))
    bridge_frac = (len(bridges) / m) if m else 0.0
    art_frac = (len(arts) / n) if n else 0.0

    two_ec = list(nx.k_edge_components(G, k=2))
    largest_2ec_frac = (max((len(s) for s in two_ec), default=0) / n) if n else 0.0

    try:
        bcc_sets = list(nx.biconnected_components(G))
    except Exception:
        bcc_sets = []
    largest_bcc_frac = (max((len(s) for s in bcc_sets), default=0) / n) if n else 0.0

    if is_conn:
        try:
            from networkx.algorithms.connectivity import stoer_wagner

            lam_value, _ = stoer_wagner(G, weight=None)
            lam_algo = "Stoer-Wagner"
        except Exception:
            from networkx.algorithms.flow import shortest_augmenting_path

            lam_value = nx.edge_connectivity(G, flow_func=shortest_augmenting_path)
            lam_algo = "edge_connectivity(flow)"
    else:
        lam_value, lam_algo = 0, "n/a (disconnected)"

    try:
        fiedler = float(nx.algebraic_connectivity(G)) if is_conn else 0.0
    except Exception:
        fiedler = "N/A"

    global_eff = float(nx.global_efficiency(G))
    avg_spl_giant = (
        float(nx.average_shortest_path_length(G.subgraph(giant))) if len(giant) > 1 else 0.0
    )

    nodes_all = list(G.nodes())
    random.seed(seed)
    rand_order = nodes_all[:]
    random.shuffle(rand_order)
    q_r, S_r = robustness_curve(G, rand_order, steps=steps)
    deg_map = dict(G.degree())
    deg_sorted = sorted(nodes_all, key=lambda x: deg_map[x], reverse=True)
    q_t, S_t = robustness_curve(G, deg_sorted, steps=steps)
    R_random = robustness_index(q_r, S_r)
    R_target = robustness_index(q_t, S_t)

    metrics = {
        "min_degree": int(delta),
        "avg_degree": float(avg_deg),
        "degree_q25": float(q25),
        "degree_q50": float(q50),
        "degree_q75": float(q75),
        "edge_connectivity_lambda": int(lam_value)
        if isinstance(lam_value, (int, np.integer))
        else lam_value,
        "edge_connectivity_algo": lam_algo,
        "bridges_fraction": float(bridge_frac),
        "articulation_fraction": float(art_frac),
        "largest_2edge_component_fraction": float(largest_2ec_frac),
        "largest_biconnected_component_fraction": float(largest_bcc_frac),
        "algebraic_connectivity": fiedler,
        "global_efficiency": float(global_eff),
        "avg_shortest_path_on_giant": float(avg_spl_giant),
        "robustness_random_R": float(R_random),
        "robustness_targeted_by_degree_R": float(R_target),
    }
    return metrics, (q_r, S_r, q_t, S_t)


def compute_robustness_metrics_from_E_t(
    E_t: Set[Tuple[int, int]],
    N: Optional[int] = None,
    nodes: Optional[List[int]] = None,
    steps: Optional[int] = None,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Tuple[List[float], List[float], List[float], List[float]]]:
    G = nx_from_edge_set(E_t, N=N, nodes=nodes)
    metrics, curves = compute_metrics_for_graph(G, steps=steps, seed=seed)
    return metrics, curves


def _run_one_method(
    method_name: str,
    db,
    tb: int,
    te: int,
    use_lookahead: bool,
    window_w: int,
    out_root: str,
    seed: int,
    flat_output: bool = False,
    include_robustness: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    planner = PLANNERS[method_name]
    out_dir = out_root if flat_output else os.path.join(out_root, method_name)
    topo_dir = os.path.join(out_dir, "steps")
    if any(os.path.exists(os.path.join(out_dir, name)) for name in
           ("revision_manifest.json", "eval_step.csv", "constraint_steps.jsonl", "eval_runtime.log")):
        raise FileExistsError(f"Refusing to overwrite an existing heuristic run: {out_dir}")
    os.makedirs(topo_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "eval_step.csv")
    base_cols = ["t", "num_edges", "conn", "hop", "delay_s", "switch", "reward"]
    extra_cols = ["step_runtime_s", "method_total_runtime_s"]
    if "scenario_id" in db.source_manifest:
        extra_cols.append("candidate_edges")
    cols = base_cols + ROBUSTNESS_COLS + extra_cols + HEURISTIC_TIMING_COLS + metric_columns()
    if method_name == "grasp_multistart":
        cols += GRASP_COLS
    manifest = save_run_manifest(out_dir,db,"heuristic:"+method_name,device="cpu")
    if "scenario_id" in db.source_manifest or not include_robustness:
        finish_run_manifest(manifest, status="started", execution_device="cpu",
                            robustness_evaluated=include_robustness)
    finish_run_manifest(manifest, status="started", algorithm=method_name,
                        algorithm_label=(("GRASP-style perturbed greedy construction + bounded feasible local improvement"
                                          if grasp_parameters()["HEURISTIC_GRASP_LOCAL_SEARCH"] else
                                          "Randomized multistart; local improvement OFF")
                                         if method_name == "grasp_multistart" else method_name),
                        planner_seed=seed, robustness_seed=seed,
                        statistical_unit=("randomized search run" if method_name == "grasp_multistart"
                                          else "deterministic trajectory; not an independent training seed"),
                        timing_definition={
                            "planner_wall_s": "state construction + scoring/search + all decodes/audits + online objective evaluations",
                            "nn_s": "zero: no neural inference",
                            "offline_eval_s": "report-only paths/reward/robustness; excludes online search objectives and output serialization",
                            "setup": "data loading, initial nominal skeleton, manifests and output I/O excluded from planner wall",
                            "cache": "bounded per-process caches, no discarded warm-up decisions"})
    if method_name == "grasp_multistart":
        finish_run_manifest(manifest, status="started", grasp_parameters=grasp_parameters(),
                            grasp_neighborhood="add/drop/one-edge replacement/two-edge rewiring; strict immediate-reward improvement; sampled budgets")
    logger = logging.getLogger("heuristic:" + os.path.abspath(out_dir))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(os.path.join(out_dir, "eval_runtime.log"), encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.info("start method=%s seed=%d absolute_interval=[%d,%d)", method_name,seed,
                db.t_start_abs,db.t_end_abs_exclusive)

    E_prev: Set[Tuple[int, int]] = set()
    E_core = build_intra_backbone(
        nodes=db.nodes_by_t[tb], layer_map=db.layer_map, plane_map=db.plane_map
    )
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    method_start_ts = time.perf_counter()
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=cols).writeheader()

    for t in tqdm(range(tb, te), desc=f"heuristic:{method_name}"):
        step_start_ts = time.perf_counter()
        s_t = make_state_interlayer(db,t,E_prev=set(E_prev),E_core=set(E_core))
        graph_s = time.perf_counter() - step_start_ts
        s_t.heuristic_timings = dict(decode_s=0.0,audit_s=0.0,online_objective_s=0.0,decoder_calls=0)

        try:
            E_t_plan, rem_vis = planner(s_t, db, rng)
        except Exception:
            if "scenario_id" in db.source_manifest:
                finish_run_manifest(manifest, status="started", failed_at_absolute=db.to_absolute(t))
            raise
        E_t = set(E_t_plan)

        if use_lookahead and window_w > 0:
            candidates: List[Set[Tuple[int, int]]] = [E_t]
            E_keep = build_keep_graph(
                N=len(s_t.nodes),
                E_core=s_t.E_core,
                E_prev=E_prev,
                visible=s_t.visible_pairs,
            )
            if E_keep:
                candidates.append(E_keep)

            scored = [(_lookahead_score_true(E0, db, s_t.t, window_w), E0) for E0 in candidates]
            scored.sort(key=lambda x: x[0], reverse=True)
            E_t = scored[0][1]

        planner_wall_s = time.perf_counter() - step_start_ts
        offline_start = time.perf_counter()
        dist_m_t = _true_dist_map_for_t(db, t)
        from train_tvg import compute_step_metrics
        conn, delay, hop, sw, r = compute_step_metrics(E_t, E_prev, db, t, dist_m_t)

        robust_metrics = {}
        if include_robustness:
            robust_metrics, _ = compute_robustness_metrics_from_E_t(
                E_t=E_t,
                N=len(s_t.nodes),
                steps=int(getattr(cfg, "ROBUSTNESS_STEPS", 120)),
                seed=seed,
            )
        offline_eval_s = time.perf_counter() - offline_start

        row = {
            "t": db.to_absolute(t),
            "num_edges": len(E_t),
            "conn": float(conn),
            "hop": float(hop),
            "delay_s": float(delay),
            "switch": int(sw),
            "reward": float(r),
        }
        row.update(robust_metrics)
        if "scenario_id" in db.source_manifest:
            row["candidate_edges"] = len(s_t.cand_edges)
        audit=append_step_audit(out_dir,db,s_t,E_t)
        row.update(metric_record(db,audit,t))
        row.update(s_t.heuristic_timings)
        if method_name == "grasp_multistart":
            row.update(s_t.grasp_stats)
            with open(os.path.join(out_dir, "grasp_trace.jsonl"), "a", encoding="utf-8") as trace_file:
                trace_file.write(json.dumps(dict(t_abs=db.to_absolute(t), **s_t.grasp_trace), allow_nan=False)+"\n")
        row.update(graph_s=graph_s, nn_s=0.0, planner_wall_s=planner_wall_s,
                   heuristic_score_s=max(0.0,planner_wall_s-graph_s-
                       sum(s_t.heuristic_timings[k] for k in ("decode_s","audit_s","online_objective_s"))),
                   offline_eval_s=offline_eval_s)
        row["step_runtime_s"] = float(time.perf_counter() - step_start_ts)
        row["method_total_runtime_s"] = 0.0  # filled after method loop ends
        rows.append(row)
        # Preserve completed decisions even if a later time step fails.
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=cols).writerow(row)
        logger.info("t=%d edges=%d reward=%.9f planner_wall_s=%.6f offline_eval_s=%.6f",
                    db.to_absolute(t),len(E_t),r,planner_wall_s,offline_eval_s)

        if t == tb:
            _save_static_topology_json(state=s_t, db=db, out_path=os.path.join(topo_dir,"edges_static.json"))

        _save_dynamic_topology_json(
            E_t=E_t,
            state=s_t,
            db=db,
            rem_vis=rem_vis,
            out_path=os.path.join(topo_dir, f"edges_t{db.to_absolute(t):05d}.json"),
        )

        E_prev = set(E_t)

    method_total_runtime_s = float(time.perf_counter() - method_start_ts)
    for row in rows:
        row["method_total_runtime_s"] = method_total_runtime_s

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    steps_cnt = max(0, te - tb)
    avg_step_runtime_s = method_total_runtime_s / steps_cnt if steps_cnt > 0 else 0.0
    summary = {
        "method": method_name,
        "num_steps": steps_cnt,
        "t_begin": db.t_start_abs,
        "t_end_exclusive": db.t_end_abs_exclusive,
        "total_runtime_s": method_total_runtime_s,
        "avg_step_runtime_s": float(avg_step_runtime_s),
    }

    method_summary_csv = os.path.join(out_dir, "runtime_summary.csv")
    with open(method_summary_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "num_steps",
                "t_begin",
                "t_end_exclusive",
                "total_runtime_s",
                "avg_step_runtime_s",
            ],
        )
        w.writeheader()
        w.writerow(summary)

    finish_run_manifest(manifest,steps=steps_cnt)
    logger.info("eval done: metrics=%s; steps=%d",csv_path,steps_cnt)
    handler.close()
    logger.removeHandler(handler)
    return out_dir, summary


def run_all_methods(
    methods: List[str],
    use_lookahead: Optional[bool] = None,
    window_w: Optional[int] = None,
    out_dir: str = "./runs_heuristic_norm",
    seed: Optional[int] = None,
    t_begin: Optional[int] = None,
    t_end: Optional[int] = None,
    flat_output: bool = False,
    expected_data: Optional[Dict[str, Any]] = None,
    scenario: Optional[Dict[str, Any]] = None,
    include_robustness: bool = True,
) -> List[str]:
    if seed is None:
        seed = int(getattr(cfg, "SEED", 42))
    _set_seed(seed)
    cfg.SEED = seed  # Manifest and actual search/robustness RNG must agree.

    normalized_methods = [METHOD_ALIASES.get(raw.strip().lower(),raw.strip().lower()) for raw in methods]
    if not normalized_methods or len(set(normalized_methods)) != len(normalized_methods):
        raise ValueError("Provide distinct, nonempty method names")
    if flat_output and len(normalized_methods) != 1:
        raise ValueError("flat_output requires exactly one method")
    for method in normalized_methods:
        if method not in PLANNERS:
            raise ValueError(f"Unknown method: {method}; available: {list(PLANNERS)}")

    if use_lookahead is not None:
        setattr(cfg, "USE_LOOKAHEAD", bool(use_lookahead))
    if window_w is not None:
        setattr(cfg, "WINDOW_W", int(window_w))
    cfg.DATA_T_START = cfg.TEST_T_START if t_begin is None else t_begin
    cfg.DATA_T_END = cfg.TEST_T_END if t_end is None else t_end
    db = load_everything(
        t_start=cfg.TEST_T_START if t_begin is None else t_begin,
        t_end_exclusive=cfg.TEST_T_END if t_end is None else t_end,
        **({"scenario": scenario} if scenario is not None else {}),
    )
    if expected_data is not None:
        for key in ("position_sha256", "visibility_shape", "forecast_horizon_frames",
                    "time_step_s", "epoch", "node_names"):
            if db.source_manifest.get(key) != expected_data.get(key):
                db.close()
                raise ValueError(f"Heuristic data differs from matched learning reference: {key}")

    T_all = db.time_steps
    tb = 0
    te = T_all
    if te - tb < 1:
        raise ValueError(f"Invalid time window: t_begin={tb}, t_end={te}, time_steps={T_all}")
    print(f"[heuristic] absolute eval window: [{db.t_start_abs}, {db.t_end_abs_exclusive}) steps={te - tb}")

    use_la = bool(getattr(cfg, "USE_LOOKAHEAD", False)) if use_lookahead is None else bool(use_lookahead)
    W = int(getattr(cfg, "WINDOW_W", 0)) if window_w is None else int(window_w)

    if use_la:
        raise NotImplementedError("Audited main policy requires lookahead disabled")
    os.makedirs(out_dir, exist_ok=True)
    done_dirs: List[str] = []
    runtime_rows: List[Dict[str, Any]] = []
    for i, method in enumerate(normalized_methods):
        if method not in PLANNERS:
            raise ValueError(
                f"Unknown method: {method}. Available: {list(PLANNERS.keys())}. Aliases: {METHOD_ALIASES}"
            )
        # A method's RNG must not depend on which other methods precede it.
        md_seed = seed
        method_out, method_summary = _run_one_method(
            method_name=method,
            db=db,
            tb=tb,
            te=te,
            use_lookahead=use_la,
            window_w=W,
            out_root=out_dir,
            seed=md_seed,
            flat_output=flat_output,
            include_robustness=include_robustness,
        )
        done_dirs.append(method_out)
        runtime_rows.append(method_summary)

    runtime_csv = os.path.join(out_dir, "runtime_summary.csv")
    with open(runtime_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "num_steps",
                "t_begin",
                "t_end_exclusive",
                "total_runtime_s",
                "avg_step_runtime_s",
            ],
        )
        w.writeheader()
        w.writerows(runtime_rows)
    db.close()
    return done_dirs


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run traditional topology planning baselines.")
    ap.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["all"],
        help=f"Methods to run. Available: {list(PLANNERS.keys())}, or 'all'.",
    )
    ap.add_argument("--use_lookahead", type=int, default=None, help="1/0. Default follows config.")
    ap.add_argument("--window_w", type=int, default=None)
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--t_begin", type=int, default=cfg.TEST_T_START)
    ap.add_argument("--t_end", type=int, default=cfg.TEST_T_END)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    methods = list(PLANNERS.keys()) if any(m.lower() == "all" for m in args.methods) else args.methods
    out_dirs = run_all_methods(
        methods=methods,
        use_lookahead=(None if args.use_lookahead is None else bool(args.use_lookahead)),
        window_w=args.window_w,
        out_dir=args.out_dir,
        seed=args.seed,
        t_begin=args.t_begin,
        t_end=args.t_end,
    )
    print("[DONE] heuristic runs:")
    for p in out_dirs:
        print(" -", p)
