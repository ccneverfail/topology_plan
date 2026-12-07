# -*- coding: utf-8 -*-
"""
TVG evaluation script for train_tvg.py checkpoints.

Key features:
- Reuses train_tvg.py inference pipeline (TVG inputs + action selection).
- Supports checkpoint config override (use_ckpt_params=True).
- Writes:
  1) eval_step.csv
  2) steps/edges_static.json
  3) steps/edges_txxxxx.json
"""

import argparse
import csv
import datetime
import json
import logging
import math
import os
import random
import sys
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import networkx as nx
import numpy as np
import torch
from tqdm import tqdm

try:
    from torch.serialization import add_safe_globals
except Exception:
    # torch versions before exposing add_safe_globals.
    def add_safe_globals(_):
        return None

from config.config import cfg
from data.loader_adapter import load_everything
from data.state import StateInterLayer, make_state_interlayer
from models.edge_q import EdgeDQNet, EdgeGNNQNet, EdgePyGTransformerQNet, EdgeQAttnCtx, EdgeAttnGNNQNet
from topo.bmatch import safe_greedy_bmatch
from topo.graph_utils import (
    build_keep_graph,
    remove_E_core_graph,
)
from topo.intra_backbone import build_intra_backbone
import train_tvg as base
from utils.revision_audit import (save_run_manifest, finish_run_manifest, metric_columns, metric_record, append_step_audit)


# For torch>=2.6 safe loading when checkpoint contains datetime.timedelta.
add_safe_globals([datetime.timedelta])


def _apply_cfg_from_ckpt(ckpt_cfg: Dict[str, Any]) -> None:
    for k, v in ckpt_cfg.items():
        if not k.startswith("_"):
            setattr(cfg, k, v)


def _load_checkpoint(path: str, map_location: torch.device) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)
    except Exception:
        # Fallback for legacy/non-standard checkpoints.
        return torch.load(path, map_location=map_location, weights_only=False)


def _build_eval_logger(out_dir: str) -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    logger_name = f"eval_tvg_{os.path.abspath(out_dir)}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(os.path.join(out_dir, "eval_runtime.log"), mode="w", encoding="utf-8")
    fh.setFormatter(fmt)

    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def _extract_model_state_dict(ckpt_obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt_obj, dict) and "model" in ckpt_obj and isinstance(ckpt_obj["model"], dict):
        return ckpt_obj["model"]
    if _is_state_dict_like(ckpt_obj):
        return ckpt_obj
    return {}


def _infer_model_signature_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    if not state_dict:
        return {"q_model": None, "node_dim": None, "edge_dim": None, "use_recursive_mem": None}

    keys = list(state_dict.keys())
    q_model = None
    if any(k.startswith("q_mlp.") for k in keys):
        q_model = "mlp"
    elif any(k.startswith("enc.") for k in keys) and any(k.startswith("score.") for k in keys) and any(k.startswith("head.") for k in keys):
        q_model = "attn"
    elif any(k.startswith("cand_attn.") for k in keys) and any(k.startswith("pair_encoder.") for k in keys):
        q_model = "attn_gnn"
    elif any(k.startswith("rel_layers.") for k in keys):
        q_model = "pyg_transformer"
    elif any(k.startswith("layers.0.lin_key.") or k.startswith("layers.0.lin_query.") for k in keys):
        # Legacy pyg_transformer checkpoints may not contain rel_layers.*
        q_model = "pyg_transformer"
    elif any(k.startswith("layers.0.edge_encoder.") for k in keys):
        q_model = "light_gnn"

    node_dim = None
    w = state_dict.get("node_encoder.0.weight", None)
    if torch.is_tensor(w) and w.ndim == 2:
        node_dim = int(w.shape[1])

    edge_dim = None
    for key in ("q_mlp.0.weight", "enc.0.weight", "cand_encoder.0.weight"):
        ew = state_dict.get(key, None)
        if torch.is_tensor(ew) and ew.ndim == 2:
            edge_dim = int(ew.shape[1])
            break

    use_recursive_mem = None
    if any(k.startswith("temporal_mem.") or k.startswith("temporal_gate.") for k in keys):
        use_recursive_mem = True
    elif q_model in {"light_gnn", "pyg_transformer", "attn_gnn"}:
        use_recursive_mem = False

    return {
        "q_model": q_model,
        "node_dim": node_dim,
        "edge_dim": edge_dim,
        "use_recursive_mem": use_recursive_mem,
    }


def _extract_incompatible_keys(load_ret: Any) -> Tuple[List[str], List[str]]:
    missing, unexpected = [], []
    if hasattr(load_ret, "missing_keys"):
        missing = list(getattr(load_ret, "missing_keys", []))
        unexpected = list(getattr(load_ret, "unexpected_keys", []))
    elif isinstance(load_ret, tuple) and len(load_ret) == 2:
        missing = list(load_ret[0] or [])
        unexpected = list(load_ret[1] or [])
    return missing, unexpected


def _is_state_dict_like(obj: Any) -> bool:
    if not isinstance(obj, dict) or not obj:
        return False
    return all(torch.is_tensor(v) for v in obj.values())


def _build_model(
    device: torch.device,
    node_dim_override: Optional[int] = None,
    edge_dim_override: Optional[int] = None,
    rec_mem_override: Optional[bool] = None,
) -> torch.nn.Module:
    edge_dim = int(edge_dim_override) if edge_dim_override is not None else int(base.edge_feature_dim())
    node_dim = int(node_dim_override) if node_dim_override is not None else 13
    model_name = base.q_model_name()
    rec_mem = bool(rec_mem_override) if rec_mem_override is not None else base.use_recursive_temporal_mem()

    if model_name == "light_gnn":
        model = EdgeGNNQNet(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden=cfg.HIDDEN_DIM,
            num_layers=getattr(cfg, "GNN_NUM_LAYERS", 2),
            use_recursive_mem=rec_mem,
        ).to(device)
    elif model_name == "attn_gnn":
        model = EdgeAttnGNNQNet(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden=cfg.HIDDEN_DIM,
            num_layers=getattr(cfg, "GNN_NUM_LAYERS", 2),
            attn_heads=getattr(cfg, "ATTN_GNN_NUM_HEADS", 4),
            attn_dropout=getattr(cfg, "ATTN_GNN_DROPOUT", 0.1),
            attn_max_cands=getattr(cfg, "ATTN_GNN_ATTN_MAX_CANDS", 1024),
            use_recursive_mem=rec_mem,
        ).to(device)
    elif model_name == "pyg_transformer":
        model = EdgePyGTransformerQNet(
            node_dim=node_dim,
            edge_dim=edge_dim,
            graph_edge_dim=3,
            hidden=cfg.HIDDEN_DIM,
            num_layers=getattr(cfg, "GNN_NUM_LAYERS", 2),
            heads=getattr(cfg, "GNN_NUM_HEADS", 4),
            dropout=getattr(cfg, "GNN_DROPOUT", 0.1),
            use_recursive_mem=rec_mem,
        ).to(device)
    elif model_name == "mlp":
        model = EdgeDQNet(edge_dim=edge_dim, hidden=cfg.HIDDEN_DIM).to(device)
    elif model_name == "attn":
        model = EdgeQAttnCtx(edge_dim=edge_dim, hidden=cfg.HIDDEN_DIM).to(device)
    else:
        raise ValueError(f"Unsupported cfg.Q_MODEL={cfg.Q_MODEL!r}")

    return model


def _apply_q_model_override(q_model: str) -> str:
    name = str(q_model).strip().lower()
    if name in {"mlp", "dqn", "edge_dqnet"}:
        setattr(cfg, "USE_GNN_Q", False)
        setattr(cfg, "Q_MODEL", "mlp")
        return "mlp"
    if name in {"attn", "attnctx", "edgeqattnctx", "edge_q_attnctx"}:
        setattr(cfg, "USE_GNN_Q", True)
        setattr(cfg, "Q_MODEL", "attn")
        return "attn"
    if name in {"light_gnn", "gnn"}:
        setattr(cfg, "USE_GNN_Q", True)
        setattr(cfg, "Q_MODEL", "light_gnn")
        return "light_gnn"
    if name in {"attn_gnn", "attngnn", "edgeattngnn", "edge_attn_gnn"}:
        setattr(cfg, "USE_GNN_Q", True)
        setattr(cfg, "Q_MODEL", "attn_gnn")
        return "attn_gnn"
    if name in {"pyg_transformer", "transformer"}:
        setattr(cfg, "USE_GNN_Q", True)
        setattr(cfg, "Q_MODEL", "pyg_transformer")
        return "pyg_transformer"
    raise ValueError(
        f"Unsupported --q_model={q_model!r}. "
        "Choose one of: mlp, attn, light_gnn, attn_gnn, pyg_transformer."
    )


def _align_last_dim(x: torch.Tensor, target_dim: int) -> torch.Tensor:
    if x.ndim < 1:
        return x
    cur = int(x.shape[-1])
    if cur == target_dim:
        return x
    if cur > target_dim:
        return x[..., :target_dim]
    pad_shape = list(x.shape[:-1]) + [target_dim - cur]
    pad = torch.zeros(pad_shape, dtype=x.dtype, device=x.device)
    return torch.cat([x, pad], dim=-1)


def _adapt_packed_node_dim(packed: Dict[str, object], target_node_dim: Optional[int]) -> Dict[str, object]:
    if target_node_dim is None:
        return packed
    if "node_x" in packed and torch.is_tensor(packed["node_x"]):
        packed["node_x"] = _align_last_dim(packed["node_x"], int(target_node_dim))
    hist = packed.get("hist_node_x", None)
    if torch.is_tensor(hist) and hist.numel() > 0:
        packed["hist_node_x"] = _align_last_dim(hist, int(target_node_dim))
    return packed


def _adapt_packed_edge_dim(packed: Dict[str, object], target_edge_dim: Optional[int]) -> Dict[str, object]:
    if target_edge_dim is None:
        return packed
    if "cand_edge_attr" in packed and torch.is_tensor(packed["cand_edge_attr"]):
        packed["cand_edge_attr"] = _align_last_dim(packed["cand_edge_attr"], int(target_edge_dim))
    return packed


@torch.no_grad()
def _choose_action_from_state_eval(model, device, amp_enabled, state, hist_states,
                                   expected_node_dim, expected_edge_dim):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    sync()
    start = perf_counter()
    packed = base.build_tvg_inputs(state, device, hist_states=hist_states)
    packed = _adapt_packed_node_dim(packed, expected_node_dim)
    packed = _adapt_packed_edge_dim(packed, expected_edge_dim)
    pairs = packed["pairs"]
    sync()
    graph_s = perf_counter()-start
    start = perf_counter()
    if not pairs:
        scores = {}
    else:
        if amp_enabled:
            with base.get_autocast(device):
                q = base._graph_model_forward(model, packed) if base.use_graph_q_model() else model(packed["cand_edge_attr"])
        else:
            q = base._graph_model_forward(model, packed) if base.use_graph_q_model() else model(packed["cand_edge_attr"])
        q = q.view(-1)
        if not torch.isfinite(q).all():
            raise FloatingPointError("Nonfinite edge scores during evaluation")
        scores = dict(zip(pairs,q.float().cpu().tolist()))
    sync()
    nn_s = perf_counter()-start
    start = perf_counter()
    result = base.bmatch_with_requirements_interlayer_sgl(
        scores=scores, max_deg=base.make_max_deg(state.layer_map), E_core=state.E_core,
        visible_pairs=state.visible_pairs, E_prev=state.E_prev,
        layer_map=state.layer_map, plane_map=state.plane_map,
        deg_isl_used=state.deg_isl_used, N=len(state.nodes), return_result=True)
    decode_wall = perf_counter()-start
    state.planner_timings = {"graph_s":graph_s,"nn_s":nn_s,
                             "decode_s":decode_wall-result.audit_s,"audit_s":result.audit_s}
    state.decoder_audit = result.audit
    rem_vis = {(e.u,e.v):float(e.rem_vis_min) for e in state.cand_edges}
    return result.edges, scores, rem_vis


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


RemVisType = Union[Dict[Tuple[int, int], float], Callable[[int, int], float]]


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
    E_dyn = remove_E_core_graph(E_core=state.E_core, E_t=E_t)
    arr = []
    for (u, v) in sorted({(min(a, b), max(a, b)) for (a, b) in E_t}):
        edge_type = "2" if (u,v) in state.E_core else ("0" if (_is_gs(u, state) or _is_gs(v, state)) else "1")
        arr.append(
            {
                "src": _node_label(u, state, db),
                "dst": _node_label(v, state, db),
                "type": edge_type,
                "edge_rem_vis": _get_rem_vis(u, v, rem_vis),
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


def robustness_curve(G: nx.Graph, order: List[int], steps: int = 120):
    Gc = G.copy()
    n = Gc.number_of_nodes()
    if n == 0:
        return [0.0], [0.0]
    step = max(1, math.ceil(n / steps))
    q, S = [], []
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


def compute_metrics_for_graph(G: nx.Graph, steps: int = 120, seed: int = 42):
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
    avg_spl_giant = float(nx.average_shortest_path_length(G.subgraph(giant))) if len(giant) > 1 else 0.0

    nodes = list(G.nodes())
    random.seed(seed)
    rand_order = nodes[:]
    random.shuffle(rand_order)
    q_r, S_r = robustness_curve(G, rand_order, steps=steps)
    deg_map = dict(G.degree())
    deg_sorted = sorted(nodes, key=lambda x: deg_map[x], reverse=True)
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
        "global_efficiency": global_eff,
        "avg_shortest_path_on_giant": avg_spl_giant,
        "robustness_random_R": float(R_random),
        "robustness_targeted_by_degree_R": float(R_target),
    }
    return metrics, (q_r, S_r, q_t, S_t)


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


def compute_robustness_metrics_from_E_t(
    E_t: Set[Tuple[int, int]],
    N: Optional[int] = None,
    nodes: Optional[List[int]] = None,
    steps: int = 120,
    seed: int = 42,
):
    G = nx_from_edge_set(E_t, N=N, nodes=nodes)
    return compute_metrics_for_graph(G, steps=steps, seed=seed)


def eval_model(
    dir: str,
    name: str,
    t_begin: Optional[int] = None,
    t_end: Optional[int] = None,
    use_lookahead: Optional[bool] = None,
    window_w: Optional[int] = None,
    use_ckpt_params: bool = True,
    q_model: Optional[str] = None,
    MAX_DEG_ISL_LEO: Optional[int] = None,
    MAX_DEG_ISL_MEO: Optional[int] = None,
    MAX_DEG_ISL_GEO: Optional[int] = None,
    MAX_DEG_SGL_LEO: Optional[int] = None,
    MAX_DEG_SGL_MEO: Optional[int] = None,
    MAX_DEG_SGL_GEO: Optional[int] = None,
    MAX_DEG_SGL_GS: Optional[int] = None,
    REQ_SGL_LEO: Optional[int] = None,
    REQ_SGL_MEO: Optional[int] = None,
    REQ_SGL_GEO: Optional[int] = None,
    seed: Optional[int] = None,
    out_dir_override: Optional[str] = None,
    scenario: Optional[Dict[str, Any]] = None,
    device_override: Optional[str] = None,
    fp32: bool = False,
    include_robustness: bool = True,
) -> str:
    ckpt_path = os.path.join(dir, name)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    if device_override is None:
        device, amp_enabled = base._auto_device()
    else:
        device = torch.device(device_override)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        amp_enabled = False
    ckpt = _load_checkpoint(ckpt_path, map_location=device)
    state_dict = _extract_model_state_dict(ckpt)
    inferred = _infer_model_signature_from_state_dict(state_dict)

    if use_ckpt_params and isinstance(ckpt, dict) and ("config" in ckpt):
        _apply_cfg_from_ckpt(ckpt["config"])

    if device_override is not None:
        amp_enabled = bool(cfg.AMP and device.type == "cuda" and not fp32)
    if fp32:
        amp_enabled = False
        if device.type == "cuda":
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    q_model_effective = None
    if q_model is not None:
        q_model_effective = _apply_q_model_override(q_model)
    elif inferred["q_model"] is not None:
        q_model_effective = _apply_q_model_override(inferred["q_model"])

    if inferred["use_recursive_mem"] is not None:
        setattr(cfg, "TVG_USE_RECURSIVE_MEM", bool(inferred["use_recursive_mem"]))

    expected_node_dim = inferred["node_dim"]

    # A direct Python call must not silently inherit the checkpoint's training interval.
    t_begin = cfg.TEST_T_START if t_begin is None else int(t_begin)
    t_end = cfg.TEST_T_END if t_end is None else int(t_end)
    setattr(cfg, "DATA_T_START", t_begin)
    setattr(cfg, "DATA_T_END", t_end)
    if use_lookahead is not None:
        setattr(cfg, "USE_LOOKAHEAD", bool(use_lookahead))
    if window_w is not None:
        setattr(cfg, "WINDOW_W", int(window_w))

    overrides = {
        "MAX_DEG_ISL_LEO": MAX_DEG_ISL_LEO,
        "MAX_DEG_ISL_MEO": MAX_DEG_ISL_MEO,
        "MAX_DEG_ISL_GEO": MAX_DEG_ISL_GEO,
        "MAX_DEG_SGL_LEO": MAX_DEG_SGL_LEO,
        "MAX_DEG_SGL_MEO": MAX_DEG_SGL_MEO,
        "MAX_DEG_SGL_GEO": MAX_DEG_SGL_GEO,
        "MAX_DEG_SGL_GS": MAX_DEG_SGL_GS,
        "REQ_SGL_LEO": REQ_SGL_LEO,
        "REQ_SGL_MEO": REQ_SGL_MEO,
        "REQ_SGL_GEO": REQ_SGL_GEO,
    }
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, int(v))

    if seed is not None:
        seed_int = int(seed)
        setattr(cfg, "SEED", seed_int)
        random.seed(seed_int)
        np.random.seed(seed_int)
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)

    db = load_everything() if scenario is None else load_everything(scenario=scenario)

    model = _build_model(
        device,
        node_dim_override=expected_node_dim,
        edge_dim_override=inferred["edge_dim"],
        rec_mem_override=inferred["use_recursive_mem"],
    )
    if expected_node_dim is None and hasattr(model, "node_encoder"):
        try:
            expected_node_dim = int(model.node_encoder[0].in_features)
        except Exception:
            expected_node_dim = None
    load_notes: List[str] = []
    try:
        if state_dict:
            model.load_state_dict(state_dict, strict=True)
        else:
            raise ValueError(f"Unsupported checkpoint format: {ckpt_path}")
    except RuntimeError as e:
        # Backward compatibility for legacy pyg_transformer checkpoints that
        # do not contain relation-specific rel_layers.* weights.
        is_pyg = (base.q_model_name() == "pyg_transformer")
        has_rel_keys = any(k.startswith("rel_layers.") for k in state_dict.keys())
        if is_pyg and (not has_rel_keys):
            load_ret = model.load_state_dict(state_dict, strict=False)
            missing, unexpected = _extract_incompatible_keys(load_ret)
            allow_missing = all(k.startswith("rel_layers.") for k in missing)
            if unexpected or (not allow_missing):
                raise RuntimeError(
                    "Legacy pyg_transformer compatibility load failed: "
                    f"unexpected={unexpected}, missing_non_rel="
                    f"{[k for k in missing if not k.startswith('rel_layers.')]}"
                ) from e
            setattr(cfg, "TVG_USE_HETERO_EDGES", False)
            load_notes.append(
                "legacy pyg_transformer checkpoint detected (no rel_layers.*); "
                "loaded with strict=False and disabled hetero relation path (TVG_USE_HETERO_EDGES=False)."
            )
        else:
            raise RuntimeError(
                "Failed to load checkpoint weights into current model architecture. "
                "This usually means --q_model does not match checkpoint, or node feature dimension is incompatible. "
                f"Current effective q_model={base.q_model_name()!r}, "
                f"inferred(node_dim={inferred['node_dim']}, edge_dim={inferred['edge_dim']}, recursive_mem={inferred['use_recursive_mem']}), "
                f"checkpoint={ckpt_path}.\n"
                f"Original error: {e}"
            ) from e
    model.eval()

    T_all = db.time_steps
    tb, te = 0, T_all  # Local array indices; persist absolute times in outputs.

    stem = os.path.splitext(os.path.basename(name))[0]
    out_dir = os.path.abspath(out_dir_override) if out_dir_override is not None else os.path.join(dir, f"eval_{stem}_{te}")
    topo_dir = os.path.join(out_dir, "steps")
    os.makedirs(topo_dir, exist_ok=True)
    logger = _build_eval_logger(out_dir)
    logger.info(
        "eval start: ckpt=%s, range=[%d, %d), device=%s, amp=%s, q_model=%s",
        ckpt_path,
        db.t_start_abs,
        db.t_end_abs_exclusive,
        device,
        amp_enabled,
        (q_model_effective if q_model_effective is not None else base.q_model_name()),
    )
    logger.info("eval seed=%s", getattr(cfg, "SEED", None))
    logger.info(
        "inferred signature: q_model=%s node_dim=%s edge_dim=%s recursive_mem=%s",
        inferred["q_model"],
        expected_node_dim,
        inferred["edge_dim"],
        inferred["use_recursive_mem"],
    )
    for note in load_notes:
        logger.warning(note)

    csv_path = os.path.join(out_dir, "eval_step.csv")
    BASE_COLS = [
        "t",
        "num_edges",
        "conn",
        "hop",
        "delay_s",
        "switch",
        "reward",
    ]
    METRIC_COLS = [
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
    EXTRA_COLS = ["step_runtime_s", "method_total_runtime_s"]
    TIMING_COLS = ["graph_s","nn_s","decode_s","audit_s","planner_wall_s","offline_eval_s"]
    if scenario is not None:
        EXTRA_COLS.append("candidate_edges")
    ALL_COLS = BASE_COLS + METRIC_COLS + EXTRA_COLS + metric_columns() + TIMING_COLS
    manifest = save_run_manifest(out_dir,db,"evaluation",ckpt_path,device=device)
    if scenario is not None or device_override is not None or not include_robustness:
        finish_run_manifest(manifest, status="started", execution_device=str(device),
                            inference_amp=amp_enabled, robustness_evaluated=include_robustness)

    run_t0 = perf_counter()
    E_prev: Set[Tuple[int, int]] = set()
    E_core = build_intra_backbone(
        nodes=db.nodes_by_t[tb],
        layer_map=db.layer_map,
        plane_map=db.plane_map,
    )
    s_t = make_state_interlayer(db, tb, E_prev=set(), E_core=set(E_core))
    eprev_hist: List[Set[Tuple[int, int]]] = [set(E_prev)]

    use_la = bool(getattr(cfg, "USE_LOOKAHEAD", False)) if use_lookahead is None else bool(use_lookahead)
    W = int(getattr(cfg, "WINDOW_W", 0)) if window_w is None else int(window_w)

    if use_la:
        raise NotImplementedError("Audited main policy requires lookahead disabled")
    _save_static_topology_json(
        state=s_t,
        db=db,
        out_path=os.path.join(topo_dir, "edges_static.json"),
    )

    for t in tqdm(range(tb, te), desc=f"eval {stem}"):
        step_t0 = perf_counter()
        s_t = make_state_interlayer(db,t,E_prev=set(E_prev),E_core=set(E_core))
        hist_states_t = base.build_hist_states_from_edges(db, t, eprev_hist, E_core=set(E_core))
        state_graph_s = perf_counter()-step_t0
        try:
            E_t_q, _, rem_vis = _choose_action_from_state_eval(
                model,
                device,
                amp_enabled,
                s_t,
                hist_states=hist_states_t,
                expected_node_dim=expected_node_dim,
                expected_edge_dim=inferred["edge_dim"],
            )
        except Exception:
            if scenario is not None:
                finish_run_manifest(manifest, status="started", failed_at_absolute=db.to_absolute(t))
            raise

        if use_la and W > 0:
            candidates = [("q", E_t_q)]
            E_keep = build_keep_graph(
                N=len(s_t.nodes),
                E_core=E_core,
                E_prev=E_prev,
                visible=s_t.visible_pairs,
            )
            if E_keep:
                candidates.append(("keep", E_keep))

            max_deg_local = base.make_max_deg(s_t.layer_map)
            scored = []
            for _, E0 in candidates:
                score = base.lookahead_score_true(E0, db, s_t.t, W, max_deg_local)
                scored.append((score, E0))
            scored.sort(key=lambda x: x[0], reverse=True)
            E_t = scored[0][1]
        else:
            E_t = E_t_q

        planner_wall_s = perf_counter()-step_t0
        offline_start = perf_counter()
        dist_m_t = base.build_true_dist_map_for_t(db, t)
        conn, delay, hop, sw, r = base.compute_step_metrics(E_t, E_prev, db, t, dist_m_t)
        metrics = {}
        if include_robustness:
            metrics, _ = compute_robustness_metrics_from_E_t(
                E_t,
                N=len(s_t.nodes),
                seed=int(getattr(cfg, "SEED", 42)),
            )

        row = {
            "t": db.to_absolute(t),
            "num_edges": len(E_t),
            "conn": float(conn),
            "hop": float(hop),
            "delay_s": float(delay),
            "switch": int(sw),
            "reward": float(r),
        }
        row.update(metrics)
        if scenario is not None:
            row["candidate_edges"] = len(s_t.cand_edges)
        offline_eval_s = perf_counter()-offline_start
        audit = append_step_audit(out_dir,db,s_t,E_t)
        row.update(metric_record(db,audit,t))
        row.update(s_t.planner_timings)
        row["graph_s"] += state_graph_s
        row["planner_wall_s"] = planner_wall_s
        row["offline_eval_s"] = offline_eval_s
        row["step_runtime_s"] = float(perf_counter() - step_t0)
        row["method_total_runtime_s"] = float(perf_counter() - run_t0)
        logger.info(
            "t=%d step_runtime_s=%.6f total_runtime_s=%.6f edges=%d reward=%.6f",
            t,
            row["step_runtime_s"],
            row["method_total_runtime_s"],
            row["num_edges"],
            row["reward"],
        )

        file_exists = os.path.isfile(csv_path)
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ALL_COLS)
            if not file_exists:
                w.writeheader()
            w.writerow(row)

        _save_dynamic_topology_json(
            E_t=E_t,
            state=s_t,
            db=db,
            rem_vis=rem_vis,
            out_path=os.path.join(topo_dir, f"edges_t{db.to_absolute(t):05d}.json"),
        )

        E_prev = E_t
        eprev_hist = [set(E_prev)] + eprev_hist[: max(0, base.tvg_window_size() - 1)]


    finish_run_manifest(manifest,steps=te-tb)
    db.close()
    logger.info("eval done: metrics=%s", csv_path)
    logger.info("eval done: topologies=%s", topo_dir)
    return out_dir


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate train_tvg.py checkpoints.")
    ap.add_argument("--dir", type=str, required=True, help="Run directory containing checkpoint.")
    ap.add_argument("--name", type=str, required=True, help="Checkpoint file name, e.g. epoch_035_step4165.pt")
    ap.add_argument("--t_begin", type=int, default=cfg.TEST_T_START)
    ap.add_argument("--t_end", type=int, default=cfg.TEST_T_END)
    ap.add_argument("--use_lookahead", type=int, default=None, help="1/0; None means keep cfg/ckpt value.")
    ap.add_argument("--window_w", type=int, default=None)
    ap.add_argument("--use_ckpt_params", type=int, default=1, help="1: apply ckpt['config'] first.")
    ap.add_argument("--seed", type=int, default=None, help="Evaluation seed override.")
    ap.add_argument("--out_dir", type=str, default=None, help="Override evaluation output directory.")
    ap.add_argument(
        "--q_model",
        type=str,
        default=None,
        help="Override model type without editing config.py: mlp | attn | light_gnn | attn_gnn | pyg_transformer",
    )

    ap.add_argument("--MAX_DEG_ISL_LEO", type=int, default=None)
    ap.add_argument("--MAX_DEG_ISL_MEO", type=int, default=None)
    ap.add_argument("--MAX_DEG_ISL_GEO", type=int, default=None)
    ap.add_argument("--MAX_DEG_SGL_LEO", type=int, default=None)
    ap.add_argument("--MAX_DEG_SGL_MEO", type=int, default=None)
    ap.add_argument("--MAX_DEG_SGL_GEO", type=int, default=None)
    ap.add_argument("--MAX_DEG_SGL_GS", type=int, default=None)
    ap.add_argument("--REQ_SGL_LEO", type=int, default=None)
    ap.add_argument("--REQ_SGL_MEO", type=int, default=None)
    ap.add_argument("--REQ_SGL_GEO", type=int, default=None)
    return ap.parse_args()


if __name__ == "__main__":
    script_start_time = datetime.datetime.now()
    print(f"程序开始时间: {script_start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    args = _parse_args()
    out = eval_model(
        dir=args.dir,
        name=args.name,
        t_begin=args.t_begin,
        t_end=args.t_end,
        use_lookahead=(None if args.use_lookahead is None else bool(args.use_lookahead)),
        window_w=args.window_w,
        use_ckpt_params=bool(args.use_ckpt_params),
        q_model=args.q_model,
        MAX_DEG_ISL_LEO=args.MAX_DEG_ISL_LEO,
        MAX_DEG_ISL_MEO=args.MAX_DEG_ISL_MEO,
        MAX_DEG_ISL_GEO=args.MAX_DEG_ISL_GEO,
        MAX_DEG_SGL_LEO=args.MAX_DEG_SGL_LEO,
        MAX_DEG_SGL_MEO=args.MAX_DEG_SGL_MEO,
        MAX_DEG_SGL_GEO=args.MAX_DEG_SGL_GEO,
        MAX_DEG_SGL_GS=args.MAX_DEG_SGL_GS,
        REQ_SGL_LEO=args.REQ_SGL_LEO,
        REQ_SGL_MEO=args.REQ_SGL_MEO,
        REQ_SGL_GEO=args.REQ_SGL_GEO,
        seed=args.seed,
        out_dir_override=args.out_dir,
    )

    script_end_time = datetime.datetime.now()
    script_cost = script_end_time - script_start_time
    print(f"程序结束时间: {script_end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"程序总用时: {script_cost.total_seconds():.3f}s ({script_cost})")
    print("eval results at:", out)
