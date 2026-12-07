# Time-varying graph D2QN training script.
# This file is derived from train_gt.py and focuses on temporal graph construction.
# -*- coding: utf-8 -*-
"""
TVG training entry:
- Builds a time-varying super-graph from multiple recent snapshots.
- Uses temporal edges to propagate information across time.
- Keeps replay memory lightweight with compact historical edge references.
"""
from dataclasses import asdict, dataclass
import json
import os, random
from datetime import datetime
from typing import Dict, Tuple, Set, List, Union
import numpy as np
import torch
import torch.nn.functional as F

from config.config import cfg
from utils.seed import set_seed
from utils.logger import MetricLogger
from utils.revision_audit import save_run_manifest, finish_run_manifest, append_step_audit

from data.loader_adapter import load_everything, EdgeCand, get_visible_dist_map_at_t
from topo.conn_gain import conn_gain_A
from topo.graph_utils import (C_LIGHT, build_keep_graph, remove_E_core_graph, largest_component_ratio,
                              avg_hop_delay, all_pairs_path_metrics, switching_events, switch_count, llh_to_ecef_distance_m)
from topo.bmatch import safe_greedy_bmatch
from models.edge_q import EdgeDQNet, EdgeGNNQNet, EdgePyGTransformerQNet, EdgeQAttnCtx, EdgeAttnGNNQNet
from rl.replay import ReplaySeq, Transition
from data.state import StateInterLayer, make_state_interlayer
from tqdm import tqdm
from topo.bmatch import bmatch_with_requirements_interlayer_sgl
from topo.intra_backbone import build_intra_backbone


@dataclass(frozen=True)
class TVGStateRef:
    """
    Lightweight replay payload for time-varying graph training.
    E_prev_hist[0] is current E_prev, E_prev_hist[1] is one-step older, etc.
    E_core stores the nominal skeleton; each reconstructed frame filters it
    against its own visibility (rather than the replay state's current mask).
    """
    t: int
    E_core: Tuple[Tuple[int, int], ...]
    E_prev_hist: Tuple[Tuple[Tuple[int, int], ...], ...]


def _canon_edge(u: int, v: int) -> Tuple[int, int]:
    return (u, v) if u < v else (v, u)


def _pack_edges(edges: Set[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    return tuple(sorted(_canon_edge(u, v) for (u, v) in edges))


def tvg_window_size() -> int:
    return max(1, int(getattr(cfg, "TVG_WINDOW", 3)))


def trim_hist_edges(hist_edges: List[Set[Tuple[int, int]]], window: int) -> List[Set[Tuple[int, int]]]:
    out: List[Set[Tuple[int, int]]] = []
    for edges in hist_edges[:window]:
        out.append(set(_canon_edge(u, v) for (u, v) in edges))
    return out


def pack_tvg_state_ref(
    t: int,
    E_core: Set[Tuple[int, int]],
    hist_edges: List[Set[Tuple[int, int]]],
) -> TVGStateRef:
    window = tvg_window_size()
    hist = trim_hist_edges(hist_edges, window)
    if not hist:
        hist = [set()]
    return TVGStateRef(
        t=int(t),
        E_core=_pack_edges(E_core),
        E_prev_hist=tuple(_pack_edges(edges) for edges in hist),
    )


def unpack_tvg_state_ref(
    db,
    state_or_ref: Union[StateInterLayer, TVGStateRef],
) -> Tuple[StateInterLayer, List[StateInterLayer]]:
    """
    Build current and historical states from replay payload.
    Returns (current_state, history_states), where history_states[0] is current.
    """
    if isinstance(state_or_ref, StateInterLayer):
        return state_or_ref, [state_or_ref]
    if not isinstance(state_or_ref, TVGStateRef):
        raise TypeError(f"Unsupported replay state payload type: {type(state_or_ref)!r}")

    hist_states: List[StateInterLayer] = []
    t_min = 0  # DataBundle state indices are local to its split.
    for lag, packed_edges in enumerate(state_or_ref.E_prev_hist):
        tt = max(t_min, int(state_or_ref.t) - lag)
        hist_states.append(
            make_state_interlayer(
                db,
                tt,
                set(packed_edges),
                E_core=set(state_or_ref.E_core),
            )
        )
    if not hist_states:
        hist_states.append(
            make_state_interlayer(
                db,
                int(state_or_ref.t),
                set(),
                E_core=set(state_or_ref.E_core),
            )
        )
    return hist_states[0], hist_states


def maybe_empty_cache(device: torch.device, step: int):
    every = int(getattr(cfg, "EMPTY_CACHE_EVERY", 0))
    if every > 0 and device.type == "cuda" and step > 0 and (step % every == 0):
        torch.cuda.empty_cache()


def use_graph_q_model() -> bool:
    return q_model_name() in {"light_gnn", "pyg_transformer", "attn_gnn"}


def q_model_name() -> str:
    name = str(getattr(cfg, "Q_MODEL", "light_gnn")).lower()
    if name in {"attn", "attnctx", "edgeqattnctx", "edge_q_attnctx"}:
        return "attn"
    if name in {"attn_gnn", "attngnn", "edgeattngnn", "edge_attn_gnn"}:
        return "attn_gnn"
    if not bool(getattr(cfg, "USE_GNN_Q", True)):
        return "mlp"
    if name in {"dqn", "edge_dqnet"}:
        return "mlp"
    return name


def use_double_learning() -> bool:
    """
    Toggle Double DQN target construction:
    - True : online model selects next action set, target model evaluates it.
    - False: target model both selects and evaluates next action set (vanilla DQN style).
    """
    return bool(getattr(cfg, "USE_DOUBLE_LEARNING", True))


def use_recursive_temporal_mem() -> bool:
    """
    Global switch for recursive temporal memory.
    Works for graph models only; MLP path ignores it.
    """
    return bool(getattr(cfg, "TVG_USE_RECURSIVE_MEM", False))


def use_hetero_edge_input() -> bool:
    """
    Switch between heterogeneous relation input and previous homogeneous input.
    Effective only for pyg_transformer path.
    """
    if q_model_name() != "pyg_transformer":
        return False
    return bool(getattr(cfg, "TVG_USE_HETERO_EDGES", True))



def _auto_device():
    dev = torch.device('cuda' if (cfg.USE_AUTO_DEVICE and torch.cuda.is_available()) else 'cpu')
    amp = cfg.AMP and (dev.type=='cuda')
    if dev.type=='cuda':
        torch.backends.cudnn.benchmark = bool(getattr(cfg, "CUDNN_BENCHMARK", False))
        allow_tf32 = bool(getattr(cfg, "ALLOW_TF32", True))
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        try:
            torch.set_float32_matmul_precision('medium')
        except Exception:
            pass
    return dev, amp


_LAYER_NAMES = ("LEO", "MEO", "GEO", "GS")
_LAYER_TO_IDX = {name: idx for idx, name in enumerate(_LAYER_NAMES)}


def edge_feature_dim() -> int:
    """
    Edge feature dimension controlled by EDGE_LAYER_ONEHOT.
    - False: [inv_delay, rem_vis, cg, is_new, layer_u_enc, layer_v_enc] => 6
    - True : [inv_delay, rem_vis, cg, is_new, onehot(layer_u,4), onehot(layer_v,4)] => 12
    """
    use_onehot = bool(getattr(cfg, "EDGE_LAYER_ONEHOT", True))
    return 4 + (2 * len(_LAYER_NAMES) if use_onehot else 2)


def _layer_onehot(name: str) -> List[float]:
    vec = [0.0] * len(_LAYER_NAMES)
    idx = _LAYER_TO_IDX.get(name, None)
    if idx is not None:
        vec[idx] = 1.0
    return vec


def _normalize_edge_scalars(inv_delay: float, rem_vis: float, cg: float) -> Tuple[float, float, float]:
    """
    Fixed-rule normalization for numeric edge features.
    Avoids per-step dynamic normalization drift in RL training.
    """
    if not bool(getattr(cfg, "EDGE_FEAT_NORM", True)):
        return float(inv_delay), float(rem_vis), float(cg)

    inv_cap = max(1e-6, float(getattr(cfg, "EDGE_INV_DELAY_CAP", 1000.0)))  # inv_delay clip cap
    vis_cap = max(1e-6, float(getattr(cfg, "EDGE_REM_VIS_CAP_MIN", 60.0)))  # rem_vis cap (minutes)
    cg_scale = max(1e-6, float(getattr(cfg, "EDGE_CONN_GAIN_SCALE", 2.0)))  # tanh scaling for conn_gain

    inv_delay_c = min(max(float(inv_delay), 0.0), inv_cap)
    inv_norm = float(np.log1p(inv_delay_c) / np.log1p(inv_cap))  # [0,1] after log compression

    rem_vis_c = min(max(float(rem_vis), 0.0), vis_cap)
    vis_norm = float(rem_vis_c / vis_cap)  # [0,1] linear normalization

    cg_norm = float(np.tanh(float(cg) / cg_scale))  # [-1,1] bounded normalization
    return inv_norm, vis_norm, cg_norm


def edge_features(cands, N, deg_base, comp_id, layer, plane, prev_edges):
    """Vectorized, fixed-rule edge features; no sampled nodes or hidden rescaling."""
    dim=edge_feature_dim()
    if not cands:
        return np.zeros((0,dim),dtype=np.float32),[]
    pairs=[_canon_edge(e.u,e.v) for e in cands]
    uv=np.asarray(pairs,dtype=np.int64)
    u,v=uv.T
    distance=np.asarray([e.dist_m for e in cands],dtype=np.float64)
    if not np.isfinite(distance).all() or np.any(distance<=0):
        raise ValueError("Invalid candidate distance")
    inv=C_LIGHT/np.maximum(distance,1.0)
    rem=np.asarray([max(e.rem_vis_min,0.0) for e in cands],dtype=np.float64)
    if not cfg.USE_REMAINING_VISIBILITY_FEATURE:
        rem.fill(0)
    degrees=np.asarray(deg_base,dtype=np.float64)
    components=np.asarray(comp_id)
    layer_ids=np.asarray([_LAYER_TO_IDX[layer[i]] for i in range(N)])
    planes=np.asarray([plane[i] for i in range(N)])
    cg=(cfg.CG_B1*(1/(degrees[u]+cfg.CG_EPS)+1/(degrees[v]+cfg.CG_EPS))
        +cfg.CG_B2*(components[u]!=components[v])
        +cfg.CG_B3*(layer_ids[u]!=layer_ids[v])
        +cfg.CG_B4*((layer_ids[u]==0)&(layer_ids[v]==0)&(planes[u]!=planes[v])))
    if cfg.EDGE_FEAT_NORM:
        inv_cap=max(1e-6,float(cfg.EDGE_INV_DELAY_CAP))
        vis_cap=max(1e-6,float(cfg.EDGE_REM_VIS_CAP_MIN))
        inv=np.log1p(np.clip(inv,0,inv_cap))/np.log1p(inv_cap)
        rem=np.clip(rem,0,vis_cap)/vis_cap
        cg=np.tanh(cg/max(1e-6,float(cfg.EDGE_CONN_GAIN_SCALE)))
    new=np.asarray([0.0 if p in prev_edges else 1.0 for p in pairs])
    if not cfg.USE_PREVIOUS_TOPOLOGY_FEATURES:
        new.fill(0)
    if cfg.EDGE_LAYER_ONEHOT:
        onehot=np.eye(len(_LAYER_NAMES),dtype=np.float32)
        features=np.column_stack((inv,rem,cg,new,onehot[layer_ids[u]],onehot[layer_ids[v]]))
    else:
        scale=3.0 if cfg.EDGE_FEAT_NORM else 1.0
        features=np.column_stack((inv,rem,cg,new,layer_ids[u]/scale,layer_ids[v]/scale))
    features=features.astype(np.float32)
    if cfg.USE_EDGE_FEAT_W:
        weights=np.asarray(cfg.EDGE_FEAT_W,dtype=np.float32)
        if weights.size:
            if len(weights)<dim:weights=np.pad(weights,(0,dim-len(weights)),constant_values=1)
            features*=weights[:dim][None,:]
    return features,pairs


def _edge_degree(edges: Set[Tuple[int, int]], n_nodes: int) -> List[int]:
    deg = [0] * n_nodes
    for u, v in edges:
        if 0 <= u < n_nodes and 0 <= v < n_nodes:
            deg[u] += 1
            deg[v] += 1
    return deg


def node_features(state: StateInterLayer) -> np.ndarray:
    n_nodes = len(state.nodes)
    if n_nodes == 0:
        return np.zeros((0, 11), dtype=np.float32)

    prev_deg = _edge_degree(state.E_prev, n_nodes) if cfg.USE_PREVIOUS_TOPOLOGY_FEATURES else [0]*n_nodes
    core_deg = _edge_degree(state.E_core, n_nodes)
    max_deg = make_max_deg(state.layer_map)

    plane_vals = [p for p in state.plane_map.values() if p >= 0]
    max_plane = max(1, max(plane_vals)) if plane_vals else 1

    comp_sizes: Dict[int, int] = {}
    for cid in state.comp_id:
        comp_sizes[cid] = comp_sizes.get(cid, 0) + 1

    feats = []
    for i in range(n_nodes):
        layer_name = state.layer_map[i]
        layer_onehot = [
            1.0 if layer_name == "LEO" else 0.0,
            1.0 if layer_name == "MEO" else 0.0,
            1.0 if layer_name == "GEO" else 0.0,
            1.0 if layer_name == "GS" else 0.0,
        ]
        deg_cap = float(max(max_deg[i], 1))
        plane = state.plane_map[i]
        feats.append(layer_onehot + [
            1.0 if layer_name == "GS" else 0.0,
            float(max(plane, 0)) / float(max_plane),
            float(state.deg_base[i]) / deg_cap,
            float(prev_deg[i]) / deg_cap,
            float(core_deg[i]) / deg_cap,
            float(state.deg_isl_used[i]) / deg_cap,
            float(comp_sizes.get(state.comp_id[i], 1)) / float(n_nodes),
        ])
    return np.asarray(feats, dtype=np.float32)


def _augment_node_features_with_time(base_feat: np.ndarray, lag: int, window: int) -> np.ndarray:
    """
    Append temporal context to node features.
    - lag_norm in [0, 1], where 0 is current snapshot.
    - decay gives higher weight to recent snapshots.
    """
    if base_feat.size == 0:
        return np.zeros((0, base_feat.shape[1] + 2), dtype=np.float32)
    lag_norm = float(lag) / float(max(1, window - 1))
    decay_tau = float(getattr(cfg, "TVG_DECAY_TAU", 1.0))
    decay = float(np.exp(-lag / max(1e-6, decay_tau)))
    lag_col = np.full((base_feat.shape[0], 1), lag_norm, dtype=np.float32)
    decay_col = np.full((base_feat.shape[0], 1), decay, dtype=np.float32)
    return np.concatenate([base_feat, lag_col, decay_col], axis=1)


def _deterministic_edge_cap(
    edges: List[Tuple[int, int]],
    keep_set: Set[Tuple[int, int]],
    max_edges: int,
) -> List[Tuple[int, int]]:
    if max_edges <= 0 or len(edges) <= max_edges:
        return edges
    keep_edges = [e for e in edges if e in keep_set]
    if len(keep_edges) >= max_edges:
        return keep_edges[:max_edges]
    remain = [e for e in edges if e not in keep_set]
    need = max_edges - len(keep_edges)
    return keep_edges + remain[:need]


def _split_candidate_edge_types(
    state: StateInterLayer,
    cand_pairs: List[Tuple[int, int]],
) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
    """
    Split candidate pairs into SGL and interlayer-ISL by endpoint layers.
    """
    sgl_set: Set[Tuple[int, int]] = set()
    inter_isl_set: Set[Tuple[int, int]] = set()
    for u, v in cand_pairs:
        lu = state.layer_map[u]
        lv = state.layer_map[v]
        if (lu == "GS") ^ (lv == "GS"):
            sgl_set.add((u, v))
        elif lu != "GS" and lv != "GS" and lu != lv:
            inter_isl_set.add((u, v))
    return sgl_set, inter_isl_set


def _pick_relation_label(
    edge: Tuple[int, int],
    prev_set: Set[Tuple[int, int]],
    core_set: Set[Tuple[int, int]],
    sgl_set: Set[Tuple[int, int]],
    inter_isl_set: Set[Tuple[int, int]],
) -> str:
    """
    Assign one explicit relation label per spatial edge.
    Priority: core > prev > sgl > inter_isl.
    """
    if edge in core_set:
        return "core"
    if edge in prev_set:
        return "prev"
    if edge in sgl_set:
        return "sgl"
    if edge in inter_isl_set:
        return "inter_isl"
    return ""


def build_tvg_inputs(
    state: StateInterLayer,
    device: torch.device,
    hist_states: List[StateInterLayer] = None,
):
    """
    Build a time-varying super-graph:
    - spatial edges inside each time slice
    - temporal edges between same node across adjacent slices
    Candidate edges are always read out from the current slice.
    """
    if hist_states is None or len(hist_states) == 0:
        hist_states = [state]

    window = min(tvg_window_size(), len(hist_states))
    hist_states = hist_states[:window]
    n_nodes = len(state.nodes)
    node_dim_base = node_features(state).shape[1] if n_nodes > 0 else 11

    # Current candidate edges are used for action scoring.
    cand_feats_np, pairs = edge_features(
        cands=state.cand_edges,
        N=n_nodes,
        deg_base=state.deg_base,
        comp_id=state.comp_id,
        layer=state.layer_map,
        plane=state.plane_map,
        prev_edges=state.E_prev,
    )

    node_feat_blocks: List[np.ndarray] = []
    edge_pairs: List[Tuple[int, int]] = []
    edge_attrs: List[List[float]] = []

    include_hist_cand = bool(getattr(cfg, "TVG_INCLUDE_HIST_CAND", False))
    max_spatial_edges = int(getattr(cfg, "TVG_MAX_SPATIAL_EDGES", 0))
    recursive_mem = use_recursive_temporal_mem()
    enable_hetero = use_hetero_edge_input()
    rel_pairs: Dict[str, List[Tuple[int, int]]] = (
        {
            "prev": [],
            "core": [],
            "sgl": [],
            "inter_isl": [],
            "temporal": [],
        }
        if enable_hetero
        else {}
    )

    # Memory-optimized recursive mode:
    # - graph uses only current snapshot nodes/edges
    # - historical snapshots are passed as [W, N, F] to model GRU memory
    if recursive_mem:
        cur_feat_np = _augment_node_features_with_time(node_features(state), lag=0, window=window)
        node_x = torch.tensor(cur_feat_np, dtype=torch.float32, device=device)

        hist_feat_blocks: List[np.ndarray] = []
        for lag, st in enumerate(hist_states):
            hist_feat_blocks.append(_augment_node_features_with_time(node_features(st), lag=lag, window=window))
        if hist_feat_blocks:
            hist_node_x_np = np.stack(hist_feat_blocks, axis=0)  # [W, N, F]
            hist_node_x = torch.tensor(hist_node_x_np, dtype=torch.float32, device=device)
        else:
            hist_node_x = torch.zeros((0, 0, 0), dtype=torch.float32, device=device)

        prev_set = set(_canon_edge(u, v) for (u, v) in state.E_prev) if cfg.USE_PREVIOUS_TOPOLOGY_FEATURES else set()
        core_set = set(_canon_edge(u, v) for (u, v) in state.E_core)
        cand_set = set(pairs)
        sgl_set, inter_isl_set = _split_candidate_edge_types(state, pairs) if enable_hetero else (set(), set())
        graph_edges = sorted(prev_set | core_set | cand_set)
        if max_spatial_edges > 0:
            graph_edges = _deterministic_edge_cap(
                graph_edges,
                keep_set=(prev_set | core_set),
                max_edges=max_spatial_edges,
            )

        edge_pairs: List[Tuple[int, int]] = []
        edge_attrs: List[List[float]] = []
        for u, v in graph_edges:
            attr = [
                1.0 if (u, v) in prev_set else 0.0,
                1.0 if (u, v) in core_set else 0.0,
                1.0 if (u, v) in cand_set else 0.0,
            ]
            edge_pairs.append((u, v))
            edge_pairs.append((v, u))
            edge_attrs.append(attr)
            edge_attrs.append(attr)
            rel = _pick_relation_label((u, v), prev_set, core_set, sgl_set, inter_isl_set) if enable_hetero else ""
            if enable_hetero and rel:
                rel_pairs[rel].append((u, v))
                rel_pairs[rel].append((v, u))

        if edge_pairs:
            edge_index = torch.tensor(edge_pairs, dtype=torch.long, device=device).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float32, device=device)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
            edge_attr = torch.zeros((0, 3), dtype=torch.float32, device=device)

        cand_pairs = torch.tensor(pairs, dtype=torch.long, device=device) if pairs else torch.zeros((0, 2), dtype=torch.long, device=device)
        cand_edge_attr = (
            torch.tensor(cand_feats_np, dtype=torch.float32, device=device)
            if cand_feats_np.size
            else torch.zeros((0, edge_feature_dim()), dtype=torch.float32, device=device)
        )
        edge_index_dict = (
            {
                rel: (torch.tensor(edges, dtype=torch.long, device=device).t().contiguous() if edges else torch.zeros((2, 0), dtype=torch.long, device=device))
                for rel, edges in rel_pairs.items()
            }
            if enable_hetero
            else None
        )

        return {
            "node_x": node_x,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "cand_pairs": cand_pairs,
            "cand_edge_attr": cand_edge_attr,
            "pairs": pairs,
            "cand_feats_np": cand_feats_np,
            "window": window,
            "hist_node_x": hist_node_x,
            "edge_index_dict": edge_index_dict,
            "edge_attr_dict": None,
        }

    for lag, st in enumerate(hist_states):
        base_feat = node_features(st)
        node_feat_blocks.append(_augment_node_features_with_time(base_feat, lag, window))

        lag_cand_pairs: List[Tuple[int, int]] = []
        if lag == 0:
            lag_cand_pairs = pairs
        elif include_hist_cand:
            _, lag_cand_pairs = edge_features(
                cands=st.cand_edges,
                N=len(st.nodes),
                deg_base=st.deg_base,
                comp_id=st.comp_id,
                layer=st.layer_map,
                plane=st.plane_map,
                prev_edges=st.E_prev,
            )

        prev_set = set(_canon_edge(u, v) for (u, v) in st.E_prev) if cfg.USE_PREVIOUS_TOPOLOGY_FEATURES else set()
        core_set = set(_canon_edge(u, v) for (u, v) in st.E_core)
        cand_set = set(lag_cand_pairs)
        sgl_set, inter_isl_set = _split_candidate_edge_types(st, lag_cand_pairs) if enable_hetero else (set(), set())
        graph_edges = sorted(prev_set | core_set | cand_set)

        if max_spatial_edges > 0:
            graph_edges = _deterministic_edge_cap(
                graph_edges,
                keep_set=(prev_set | core_set),
                max_edges=max_spatial_edges,
            )

        offset = lag * n_nodes
        for u, v in graph_edges:
            ug = offset + u
            vg = offset + v
            attr = [
                1.0 if (u, v) in prev_set else 0.0,
                1.0 if (u, v) in core_set else 0.0,
                1.0 if (u, v) in cand_set else 0.0,
            ]
            edge_pairs.append((ug, vg))
            edge_pairs.append((vg, ug))
            edge_attrs.append(attr)
            edge_attrs.append(attr)
            rel = _pick_relation_label((u, v), prev_set, core_set, sgl_set, inter_isl_set) if enable_hetero else ""
            if enable_hetero and rel:
                rel_pairs[rel].append((ug, vg))
                rel_pairs[rel].append((vg, ug))

    # Add temporal links between adjacent snapshots.
    for lag in range(1, window):
        older_off = lag * n_nodes
        newer_off = (lag - 1) * n_nodes
        for i in range(n_nodes):
            u = newer_off + i
            v = older_off + i
            temporal_attr = [0.0, 0.0, -1.0]
            edge_pairs.append((u, v))
            edge_pairs.append((v, u))
            edge_attrs.append(temporal_attr)
            edge_attrs.append(temporal_attr)
            if enable_hetero:
                rel_pairs["temporal"].append((u, v))
                rel_pairs["temporal"].append((v, u))

    if node_feat_blocks:
        node_x_np = np.concatenate(node_feat_blocks, axis=0)
    else:
        node_x_np = np.zeros((0, node_dim_base + 2), dtype=np.float32)
    node_x = torch.tensor(node_x_np, dtype=torch.float32, device=device)

    if edge_pairs:
        edge_index = torch.tensor(edge_pairs, dtype=torch.long, device=device).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32, device=device)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
        edge_attr = torch.zeros((0, 3), dtype=torch.float32, device=device)

    cand_pairs = torch.tensor(pairs, dtype=torch.long, device=device) if pairs else torch.zeros((0, 2), dtype=torch.long, device=device)
    cand_edge_attr = (
        torch.tensor(cand_feats_np, dtype=torch.float32, device=device)
        if cand_feats_np.size
        else torch.zeros((0, edge_feature_dim()), dtype=torch.float32, device=device)
    )
    edge_index_dict = (
        {
            rel: (torch.tensor(edges, dtype=torch.long, device=device).t().contiguous() if edges else torch.zeros((2, 0), dtype=torch.long, device=device))
            for rel, edges in rel_pairs.items()
        }
        if enable_hetero
        else None
    )

    return {
        "node_x": node_x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "cand_pairs": cand_pairs,
        "cand_edge_attr": cand_edge_attr,
        "pairs": pairs,
        "cand_feats_np": cand_feats_np,
        "window": window,
        "hist_node_x": None,
        "edge_index_dict": edge_index_dict,
        "edge_attr_dict": None,
    }


def _graph_model_forward(model, packed: Dict[str, object]) -> torch.Tensor:
    """
    Unified forward for graph models.
    For pyg_transformer, prefer explicit heterogeneous relation inputs.
    """
    if q_model_name() == "pyg_transformer":
        edge_index_dict = packed.get("edge_index_dict", None) if use_hetero_edge_input() else None
        return model(
            packed["node_x"],
            packed["edge_index"],
            packed["edge_attr"],
            packed["cand_pairs"],
            packed["cand_edge_attr"],
            hist_node_x=packed.get("hist_node_x", None),
            edge_index_dict=edge_index_dict,
            edge_attr_dict=packed.get("edge_attr_dict", None),
        )
    return model(
        packed["node_x"],
        packed["edge_index"],
        packed["edge_attr"],
        packed["cand_pairs"],
        packed["cand_edge_attr"],
        hist_node_x=packed.get("hist_node_x", None),
    )


def score_candidate_edges(
    model,
    device: torch.device,
    amp_enabled: bool,
    state: StateInterLayer,
    hist_states: List[StateInterLayer] = None,
):
    packed = build_tvg_inputs(state, device, hist_states=hist_states)
    pairs = packed["pairs"]
    cand_feats_np = packed["cand_feats_np"]

    if len(pairs) == 0:
        return torch.zeros((0,), dtype=torch.float32, device=device), pairs, cand_feats_np

    with torch.no_grad():
        if amp_enabled:
            with get_autocast(device):
                if use_graph_q_model():
                    q = _graph_model_forward(model, packed)
                else:
                    q = model(packed["cand_edge_attr"])
        else:
            if use_graph_q_model():
                q = _graph_model_forward(model, packed)
            else:
                q = model(packed["cand_edge_attr"])

    q = q.view(-1)
    if not torch.isfinite(q).all():
        raise FloatingPointError("Nonfinite candidate scores")
    return q, pairs, cand_feats_np


def forward_candidate_edges(
    model,
    device: torch.device,
    amp_enabled: bool,
    state: StateInterLayer,
    hist_states: List[StateInterLayer] = None,
):
    packed = build_tvg_inputs(state, device, hist_states=hist_states)
    pairs = packed["pairs"]
    cand_feats_np = packed["cand_feats_np"]

    if len(pairs) == 0:
        return torch.zeros((0,), dtype=torch.float32, device=device), pairs, cand_feats_np

    if amp_enabled:
        with get_autocast(device):
            if use_graph_q_model():
                q = _graph_model_forward(model, packed)
            else:
                q = model(packed["cand_edge_attr"])
    else:
        if use_graph_q_model():
            q = _graph_model_forward(model, packed)
        else:
            q = model(packed["cand_edge_attr"])

    q = q.view(-1)
    if not torch.isfinite(q).all():
        raise FloatingPointError("Nonfinite candidate scores")
    return q, pairs, cand_feats_np

def make_max_deg(layer_map:Dict[int,str]) -> List[int]:
    out=[]
    for i in range(len(layer_map)):
        L = layer_map[i]
        if   L=="LEO": out.append(cfg.MAX_DEG_LEO)
        elif L=="MEO": out.append(cfg.MAX_DEG_MEO)
        elif L=="GEO": out.append(cfg.MAX_DEG_GEO)
        elif L=="GS":  out.append(cfg.MAX_DEG_GS)
        else: out.append(cfg.MAX_LINK)
    # print("out:",out)

    return out

def get_autocast(device, dtype=None):
    device_type = device.type if isinstance(device, torch.device) else str(device)
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):  # New API
        return torch.amp.autocast(device_type=device_type, dtype=dtype)
    return torch.cuda.amp.autocast(dtype=dtype)

def make_scaler(enabled=True):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            try:
                return torch.amp.GradScaler(device="cuda", enabled=enabled)
            except TypeError:
                return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def resolve_replay_capacity(horizon: int) -> int:
    auto_cap = int(min(20_000, max(2_048, int(horizon) * 16)))
    raw = getattr(cfg, "REPLAY_CAPACITY", None)
    if raw is None:
        return auto_cap
    try:
        cap = int(raw)
    except (TypeError, ValueError):
        print(f"[WARN] Invalid REPLAY_CAPACITY={raw!r}; fallback to auto={auto_cap}")
        return auto_cap
    if cap <= 0:
        print(f"[WARN] Non-positive REPLAY_CAPACITY={cap}; fallback to auto={auto_cap}")
        return auto_cap
    return cap


def choose_action_from_state(model, device: torch.device, amp_enabled: bool,
                             state: StateInterLayer,
                             hist_states: List[StateInterLayer] = None):
    """
    Select one-step action from the current TVG state:
    1) score candidate edges by model
    2) select feasible edge set via constrained b-matching
    """
    q, pairs, feats_np = score_candidate_edges(
        model,
        device,
        amp_enabled,
        state,
        hist_states=hist_states,
    )
    scores = dict(zip(pairs,q.float().cpu().tolist()))
    rem_vis = {}

    max_deg = make_max_deg(state.layer_map)
    E_t = bmatch_with_requirements_interlayer_sgl(
        scores=scores,
        max_deg=max_deg,
        E_core=state.E_core,
        visible_pairs=state.visible_pairs, E_prev=state.E_prev,
        layer_map=state.layer_map,
        plane_map=state.plane_map,
        deg_isl_used=state.deg_isl_used,
        N=len(state.nodes),
        require_gs_per_layer=True,
        max_repair_steps=int(getattr(cfg, "MAX_REPAIR_STEPS", 256)),
    )

    if len(E_t) == 0:
        print("len(E_t)=0")

    return E_t, scores, rem_vis


def compute_step_metrics(E_t:Set[Tuple[int,int]], E_tm1:Set[Tuple[int,int]],
                         db, t:int, dist_m:Dict[Tuple[int,int],float]):
    N = len(db.nodes_by_t[t])
    conn = largest_component_ratio(E_t, N)
    pm = all_pairs_path_metrics(E_t, N, dist_m, cfg.MAX_VALID_LINK_DISTANCE_M)
    hop, delay = pm.hop, pm.delay_s
    sw = switch_count(E_t, E_tm1) if t > 0 else 0
    r = (cfg.R_A1_CONN*(conn-1.0)
         - cfg.R_A2_DELAY*pm.penalized_delay_s
         - cfg.R_A3_HOP*pm.penalized_hop
         - cfg.R_A4_SWITCH*sw)
    db.last_path_metrics = pm
    visible = {(int(u),int(v)) for u,v in zip(*np.where(np.triu(db.vis_matrix[t],1)))}
    db.last_switch_events = switching_events(E_t, E_tm1, visible)

    return conn, delay, hop, sw, r

def build_true_dist_map_for_t(db, t: int):
    # Reuse loader_adapter's per-time cache for visible-pair distances.
    # This is safe because nodes_by_t[t] and vis_matrix[t] are immutable during one training run.
    return get_visible_dist_map_at_t(db, int(t))

def lookahead_score_true(E0, db, t0: int, window_w: int, max_deg_local):
    t1 = min(t0 + window_w, db.time_steps - 1)
    E_prev = set()
    E = set(E0)
    total = 0.0
    for tau, tt in enumerate(range(t0, t1 + 1)):
        V = db.vis_matrix[tt]
        E = {(u, v) for (u, v) in E if V[min(u, v), max(u, v)] == 1}
        dist_m = build_true_dist_map_for_t(db, tt)
        N = len(db.nodes_by_t[tt])
        conn = largest_component_ratio(E, N)
        hop, delay = avg_hop_delay(
            E,
            N,
            dist_m,
            num_anchors=int(getattr(cfg, "EVAL_NUM_ANCHORS", 80)),
        )
        sw = switch_count(E, E_prev) if tau > 0 else 0
        # r = (cfg.R_A1_CONN * conn
        r = (cfg.R_A1_CONN * (conn-1)
             - cfg.R_A2_DELAY * delay
             - cfg.R_A3_HOP * hop
             - cfg.R_A4_SWITCH * sw)
        total += (cfg.GAMMA ** tau) * r
        E_prev = set(E)
    return total


def build_hist_states_from_edges(
    db,
    t: int,
    eprev_hist: List[Set[Tuple[int, int]]],
    E_core: Set[Tuple[int, int]],
) -> List[StateInterLayer]:
    """
    Build historical StateInterLayer list from edge-history snapshots.
    history_states[0] corresponds to time t.
    """
    hist_states: List[StateInterLayer] = []
    t_min = 0  # DataBundle state indices are local to its split.
    for lag, hist_edges in enumerate(trim_hist_edges(eprev_hist, tvg_window_size())):
        tt = max(t_min, t - lag)
        hist_states.append(make_state_interlayer(db, tt, set(hist_edges), E_core=set(E_core)))
    if not hist_states:
        hist_states.append(make_state_interlayer(db, t, set(), E_core=set(E_core)))
    return hist_states

def main():
    s = json.dumps(asdict(cfg), indent=2, ensure_ascii=False)
    print("\n[config snapshot]")
    print(s)
    start_time = datetime.now()

    set_seed(cfg.SEED)
    device, amp_enabled = _auto_device()
    print(f"[INFO] device={device}, amp={amp_enabled}")
    if torch.cuda.is_available():
        print("[INFO] cuda device:", torch.cuda.get_device_name(0))
    else:
        print("[INFO] CPU execution")

    run_name = cfg.RUN_NAME or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(cfg.LOG_DIR, run_name)
    os.makedirs(run_dir, exist_ok=True)
    logger = MetricLogger(run_dir)

    if cfg.USE_LOOKAHEAD:
        raise NotImplementedError("Lookahead is not part of the revised audited main policy; disable USE_LOOKAHEAD")
    db = load_everything()
    manifest = save_run_manifest(run_dir,db,"training")

    EDGE_DIM = edge_feature_dim()
    NODE_DIM = 13  # base node features (11) + temporal lag/decay (2)
    model_name = q_model_name()
    rec_mem = use_recursive_temporal_mem()
    if model_name == "light_gnn":
        model = EdgeGNNQNet(
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            hidden=cfg.HIDDEN_DIM,
            num_layers=getattr(cfg, "GNN_NUM_LAYERS", 2),
            use_recursive_mem=rec_mem,
        ).to(device)
        target = EdgeGNNQNet(
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            hidden=cfg.HIDDEN_DIM,
            num_layers=getattr(cfg, "GNN_NUM_LAYERS", 2),
            use_recursive_mem=rec_mem,
        ).to(device)
    elif model_name == "attn_gnn":
        model = EdgeAttnGNNQNet(
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            hidden=cfg.HIDDEN_DIM,
            num_layers=getattr(cfg, "GNN_NUM_LAYERS", 2),
            attn_heads=getattr(cfg, "ATTN_GNN_NUM_HEADS", 4),
            attn_dropout=getattr(cfg, "ATTN_GNN_DROPOUT", 0.1),
            attn_max_cands=getattr(cfg, "ATTN_GNN_ATTN_MAX_CANDS", 1024),
            use_recursive_mem=rec_mem,
        ).to(device)
        target = EdgeAttnGNNQNet(
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            hidden=cfg.HIDDEN_DIM,
            num_layers=getattr(cfg, "GNN_NUM_LAYERS", 2),
            attn_heads=getattr(cfg, "ATTN_GNN_NUM_HEADS", 4),
            attn_dropout=getattr(cfg, "ATTN_GNN_DROPOUT", 0.1),
            attn_max_cands=getattr(cfg, "ATTN_GNN_ATTN_MAX_CANDS", 1024),
            use_recursive_mem=rec_mem,
        ).to(device)
    elif model_name == "pyg_transformer":
        model = EdgePyGTransformerQNet(
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            graph_edge_dim=3,
            hidden=cfg.HIDDEN_DIM,
            num_layers=getattr(cfg, "GNN_NUM_LAYERS", 2),
            heads=getattr(cfg, "GNN_NUM_HEADS", 4),
            dropout=getattr(cfg, "GNN_DROPOUT", 0.1),
            use_recursive_mem=rec_mem,
        ).to(device)
        target = EdgePyGTransformerQNet(
            node_dim=NODE_DIM,
            edge_dim=EDGE_DIM,
            graph_edge_dim=3,
            hidden=cfg.HIDDEN_DIM,
            num_layers=getattr(cfg, "GNN_NUM_LAYERS", 2),
            heads=getattr(cfg, "GNN_NUM_HEADS", 4),
            dropout=getattr(cfg, "GNN_DROPOUT", 0.1),
            use_recursive_mem=rec_mem,
        ).to(device)
    elif model_name == "mlp":
        model = EdgeDQNet(edge_dim=EDGE_DIM, hidden=cfg.HIDDEN_DIM).to(device)
        target = EdgeDQNet(edge_dim=EDGE_DIM, hidden=cfg.HIDDEN_DIM).to(device)
    elif model_name == "attn":
        model = EdgeQAttnCtx(edge_dim=EDGE_DIM, hidden=cfg.HIDDEN_DIM).to(device)
        target = EdgeQAttnCtx(edge_dim=EDGE_DIM, hidden=cfg.HIDDEN_DIM).to(device)
    else:
        raise ValueError(f"Unsupported cfg.Q_MODEL={cfg.Q_MODEL!r}")
    target.load_state_dict(model.state_dict())
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scaler = make_scaler(enabled=amp_enabled)

    T_all = db.time_steps
    t_begin = 0
    t_end = T_all
    assert t_end - t_begin >= 2, "Training range is too short (need at least 2 time steps)."
    # scaler = make_scaler(enabled=amp_enabled)
    horizon = max(1, t_end - t_begin)
    replay_capacity = resolve_replay_capacity(horizon)
    replay = ReplaySeq(capacity=replay_capacity)
    print(f"[INFO] replay_capacity={replay_capacity}")

    EPOCHS = getattr(cfg, "EPOCHS", 10)
    total_steps_cap = cfg.NUM_STEPS

    global_step = 0
    epsilon = cfg.EPS_START

    for epoch in range(EPOCHS):
        if global_step >= total_steps_cap:
            break

        E_prev = set()
        E_core = build_intra_backbone(nodes=db.nodes_by_t[t_begin],
                                   layer_map=db.layer_map,
                                   plane_map=db.plane_map)
        # s_t = make_state(db, t_begin, E_prev, E_core=set())
        # s_t = make_state_interlayer(db, t_begin, E_prev, E_core=set())
        s_t = make_state_interlayer(db, t_begin, E_prev, E_core=set(E_core))
        eprev_hist: List[Set[Tuple[int, int]]] = [set(E_prev)]


        epoch_total_r = 0.0

        pbar = tqdm(range(t_begin, t_end), desc=f'epoch {epoch+1}/{EPOCHS}')
        for t in pbar:
            hist_states_t = build_hist_states_from_edges(db, t, eprev_hist, E_core=set(E_core))

            num_cand_to_gs = sum(1 for e in s_t.cand_edges
                                 if s_t.layer_map[e.u] == "GS" or s_t.layer_map[e.v] == "GS")
            if t % 100 == 0:
                msg = f"[check] t={t} cand_to_GS={num_cand_to_gs}/{len(s_t.cand_edges)}"
                if device.type == 'cuda':
                    allocated = torch.cuda.memory_allocated(device) / 1e9
                    msg += f" GPU_mem={allocated:.2f}GB"
                print(msg)

            if global_step >= total_steps_cap:
                break

            if random.random() < epsilon:
                rnd_scores = {(min(e.u, e.v), max(e.u, e.v)): random.random()
                              for e in s_t.cand_edges}
                max_deg_local = make_max_deg(s_t.layer_map)
                # E_t_q = bmatch_greedy(rnd_scores, max_deg_local)

                E_t_q = bmatch_with_requirements_interlayer_sgl(
                    scores=rnd_scores,
                    max_deg=max_deg_local,
                    E_core = s_t.E_core,
                    visible_pairs=s_t.visible_pairs, E_prev=s_t.E_prev,
                    layer_map=s_t.layer_map,
                    plane_map=s_t.plane_map,
                    deg_isl_used=s_t.deg_isl_used,
                    N=len(s_t.nodes),
                    require_gs_per_layer=True,
                    max_repair_steps=int(getattr(cfg, "MAX_REPAIR_STEPS", 256)),
                )

                # E_t_q = bmatch_with_dual_budgets(
                #     scores=rnd_scores,
                #     nodes=s_t.nodes,
                #     layer_map=s_t.layer_map,
                #     require_gs_per_layer=True,
                #     max_repair_steps=256
                # )

            else:
                E_t_q, _, _ = choose_action_from_state(
                    model,
                    device,
                    amp_enabled,
                    s_t,
                    hist_states=hist_states_t,
                )

            if getattr(cfg, "USE_LOOKAHEAD", False) and cfg.WINDOW_W > 0:
                candidates = [("q", E_t_q)]

                # E_keep = {(min(u, v), max(u, v)) for (u, v) in s_t.E_prev
                #           if (min(u, v), max(u, v)) in s_t.visible_pairs}
                N = len(db.nodes_by_t)
                E_keep = build_keep_graph(N=N,
                                          E_core=E_core,
                                          E_prev=E_prev,
                                          visible=s_t.visible_pairs)
                if E_keep:
                    candidates.append(("keep", E_keep))

                max_deg_local = make_max_deg(s_t.layer_map)
                scored = []
                for tag, E0 in candidates:
                    score = lookahead_score_true(E0, db, s_t.t, cfg.WINDOW_W, max_deg_local)
                    scored.append((score, tag, E0))
                scored.sort(reverse=True)
                _, best_tag, E_t = scored[0]


            else:
                E_t = E_t_q

            # # === Sanity check ===
            # V_t = db.vis_matrix[t]
            # N_local = len(s_t.nodes)
            # bad_idx = sum(1 for (u, v) in E_t if not (0 <= u < N_local and 0 <= v < N_local))
            #
            # if (t < 5) or (t % 20 == 0):
            #     print(f"[sanity] t={t} N={N_local} vis_pairs={num_vis_pairs} "
            #           f"cand={num_cand} bmatch={num_bm} bad_idx={bad_idx} eps={epsilon:.3f}")

            dist_m_t = build_true_dist_map_for_t(db, t)
            conn, delay, hop, sw, r = compute_step_metrics(E_t, E_prev, db, t, dist_m_t)
            append_step_audit(run_dir,db,s_t,E_t,epoch=epoch+1)
            epoch_total_r += r

            # s_next = make_state(db, t + 1, E_t, E_core=set())
            terminal = (t + 1 >= t_end) or (global_step + 1 >= total_steps_cap)
            s_next = s_t if terminal else make_state_interlayer(db, t + 1, E_t, E_core=set(E_core))
            hist_cur = trim_hist_edges(eprev_hist, tvg_window_size())
            hist_next = [set(E_t)] + hist_cur[:max(0, tvg_window_size() - 1)]
            replay.add(Transition(
                s=pack_tvg_state_ref(s_t.t, E_core, hist_cur),
                E_t=_pack_edges(E_t),
                r=r,
                s_next=pack_tvg_state_ref(s_next.t, E_core, hist_next),
                done=terminal,
            ))
            if t > 0:
                del s_t

            did_update = False
            need = cfg.BATCH_SIZE * (cfg.N_STEP + 1)
            if (len(replay.buf) >= need) and (global_step % cfg.UPDATE_EVERY == 0) and (global_step >= cfg.WARMUP_STEPS):
                batch = replay.sample_sequences(cfg.BATCH_SIZE, cfg.N_STEP)
                loss = train_step(model, target, optim, scaler, device, amp_enabled,
                                  batch=batch, replay=replay, db=db)
                did_update = True

            logger.log_step(global_step, conn, delay, hop, sw,
                            loss=(float(loss) if did_update else None),
                            reward=r)


            with torch.no_grad():
                for p, tp in zip(model.parameters(), target.parameters()):
                    tp.data.mul_(1 - cfg.TARGET_TAU).add_(p.data, alpha=cfg.TARGET_TAU)

            epsilon = max(cfg.EPS_END,
                          cfg.EPS_START - (cfg.EPS_START - cfg.EPS_END) * global_step / cfg.EPS_DECAY_STEPS)

            if (global_step > 0) and (global_step % cfg.SAVE_EVERY_STEPS == 0):
                tmp = os.path.join(run_dir, f"edge_q_step{global_step}.pt")
                torch.save(model.state_dict(), tmp)
                pbar.set_postfix_str(f'saved {tmp}')

            s_t = s_next
            E_prev = E_t
            eprev_hist = [set(E_prev)] + eprev_hist[:max(0, tvg_window_size() - 1)]
            global_step += 1
            maybe_empty_cache(device, global_step)

        # logger.log_epoch(epoch, conn, delay, hop, sw, epoch_total_r)
        # logger.log_epoch(epoch, epoch_total_r)
        end_time_epoch = datetime.now()
        cost_time = end_time_epoch - start_time  # timedelta
        print(f"cost time epoch-{epoch}:", cost_time)

        if device.type == 'cuda':
            torch.cuda.empty_cache()
            allocated = torch.cuda.memory_allocated(device) / 1e9
            max_allocated = torch.cuda.max_memory_allocated(device) / 1e9
            print(f"[MEMORY] epoch {epoch}: allocated={allocated:.2f}GB, peak={max_allocated:.2f}GB")
            torch.cuda.reset_peak_memory_stats(device)
        if getattr(cfg, "SAVE_EVERY_EPOCH", False) and ((epoch + 1) % getattr(cfg, "EPOCH_SAVE_INTERVAL", 1) == 0):
            ckpt = {
                "model": model.state_dict(),
                "target": target.state_dict(),
                "optim": optim.state_dict(),
                "epoch": epoch + 1,
                "global_step": global_step,
                "epsilon": epsilon,
                "config": asdict(cfg),
                "cost_time_epoch": cost_time,
            }
            save_path = os.path.join(run_dir, f"epoch_{epoch + 1:03d}_step{global_step}.pt")
            torch.save(ckpt, save_path)
            print(f"[EPOCH SAVE] {save_path}")

    logger.flush()
    torch.save(model.state_dict(), os.path.join(run_dir, "edge_q_final.pt"))
    finish_run_manifest(manifest,global_steps=global_step)
    db.close()
    print(f"[DONE] Run dir: {run_dir}")


# ===== GL helpers: generalized loss & beta selection =====
def _gl_loss(delta: torch.Tensor, alpha: float, beta: torch.Tensor) -> torch.Tensor:
    """
    Generalized robust loss:
    L(delta) = beta^alpha * (1 - exp(-(abs(delta)/beta)^alpha))
    Returns elementwise loss (no reduction).
    """
    delta_abs = delta.abs()
    beta_safe = torch.clamp(beta, min=getattr(cfg, "GL_BETA_EPS", 1e-6))
    z = (delta_abs / beta_safe).pow(alpha)
    return beta_safe.pow(alpha) * (1.0 - torch.exp(-z))


_beta_ema = {"init": False, "val": None}

def choose_beta(delta_vec: torch.Tensor) -> torch.Tensor:
    """
    Select beta for GL loss from current TD-error batch:
    - fixed: use cfg.GL_BETA_FIXED
    - median: cfg.GL_BETA_SCALE * median(abs(delta))
    - ema: EMA-smoothed median beta
    """
    mode = str(getattr(cfg, "GL_BETA_MODE", "median")).lower()
    if mode == "fixed":
        return torch.as_tensor(getattr(cfg, "GL_BETA_FIXED", 1.0),
                               dtype=delta_vec.dtype, device=delta_vec.device)
    # median/ema
    med = delta_vec.detach().abs().median()
    beta_now = (getattr(cfg, "GL_BETA_SCALE", 2.0) * med).clamp_min(getattr(cfg, "GL_BETA_EPS", 1e-6))
    if mode == "ema":
        decay = float(getattr(cfg, "GL_BETA_EMA_DECAY", 0.95))
        if not _beta_ema["init"]:
            _beta_ema["val"] = beta_now
            _beta_ema["init"] = True
        else:
            _beta_ema["val"] = decay * _beta_ema["val"] + (1.0 - decay) * beta_now
        return _beta_ema["val"]
    else:
        return beta_now



def train_step(model, target, optim, scaler, device, amp_enabled, batch, replay=None, db=None):
    """
    One Double-DQN optimization step.
    Memory-focused behavior:
    1) Replay stores lightweight state references.
    2) Build full states on demand during training.
    3) Backprop per sample to avoid large graph accumulation.
    """
    if db is None:
        raise ValueError("db must not be None when replay stores TVGStateRef")

    if bool(getattr(cfg, "TRAIN_STEP_BATCHED_FORWARD", False)) and (not bool(getattr(train_step, "_disable_batched_forward", False))):
        try:
            return _train_step_microbatched(
                model=model,
                target=target,
                optim=optim,
                scaler=scaler,
                device=device,
                amp_enabled=amp_enabled,
                batch=batch,
                replay=replay,
                db=db,
            )
        except Exception as exc:
            from topo.constrained_decoder import DecodeFailure
            if isinstance(exc, (DecodeFailure, FloatingPointError)):
                raise
            if not bool(getattr(cfg, "TRAIN_STEP_BATCHED_FALLBACK", True)):
                raise
            train_step._disable_batched_forward = True
            if not hasattr(train_step, "_warn_batched_fallback"):
                print(f"[train_step][fallback] batched forward failed once and is now disabled for this run: {exc}")
                train_step._warn_batched_fallback = True

    model.train()
    target.eval()

    use_gl = bool(getattr(cfg, "GL_USE", True))
    use_double = use_double_learning()
    alpha = float(getattr(cfg, "GL_ALPHA", 1.6))
    grad_clip = float(getattr(cfg, "GRAD_CLIP_NORM", 1.0))

    denom = max(1, len(batch))
    valid_count = 0
    loss_sum = 0.0

    optim.zero_grad(set_to_none=True)

    for seq in batch:
        R = 0.0
        for k, tr in enumerate(seq):
            R += (cfg.GAMMA ** k) * tr.r

        s_tpn, hist_tpn = unpack_tvg_state_ref(db, seq[-1].s_next)
        if use_double:
            q_next_sel, pairs_next, feats_next = score_candidate_edges(
                model,
                device,
                amp_enabled,
                s_tpn,
                hist_states=hist_tpn,
            )
        else:
            q_next_sel, pairs_next, feats_next = score_candidate_edges(
                target,
                device,
                amp_enabled,
                s_tpn,
                hist_states=hist_tpn,
            )

        if seq[-1].done or feats_next.size == 0:
            Q_boot = 0.0
        else:
            with torch.no_grad():
                scores_next_sel = {pairs_next[i]: float(q_next_sel[i].item()) for i in range(len(pairs_next))}

                max_deg_next = make_max_deg(s_tpn.layer_map)
                A_star = bmatch_with_requirements_interlayer_sgl(
                    scores=scores_next_sel,
                    max_deg=max_deg_next,
                    E_core=s_tpn.E_core,
                    visible_pairs=s_tpn.visible_pairs, E_prev=s_tpn.E_prev,
                    layer_map=s_tpn.layer_map,
                    plane_map=s_tpn.plane_map,
                    deg_isl_used=s_tpn.deg_isl_used,
                    N=len(s_tpn.nodes),
                    require_gs_per_layer=True,
                    max_repair_steps=int(getattr(cfg, "MAX_REPAIR_STEPS", 256)),
                )


                A_star_interlayer = remove_E_core_graph(E_core=s_tpn.E_core, E_t=A_star)
                if use_double:
                    q_next_tgt, _, _ = score_candidate_edges(
                        target,
                        device,
                        amp_enabled,
                        s_tpn,
                        hist_states=hist_tpn,
                    )
                    scores_next_eval = {pairs_next[i]: float(q_next_tgt[i].item()) for i in range(len(pairs_next))}
                else:
                    scores_next_eval = scores_next_sel

                Q_boot = sum(scores_next_eval[e] for e in A_star_interlayer) if A_star_interlayer else 0.0

        y_t = torch.tensor(
            R + (cfg.GAMMA ** len(seq)) * Q_boot,
            dtype=torch.float32,
            device=device,
        )

        s0, hist_s0 = unpack_tvg_state_ref(db, seq[0].s)
        q_t, pairs_t, feats_t = forward_candidate_edges(
            model,
            device,
            amp_enabled,
            s0,
            hist_states=hist_s0,
        )
        if feats_t.size == 0:
            continue

        edge_index = {p: i for i, p in enumerate(pairs_t)}
        sel_idx = []
        for (u, v) in seq[0].E_t:
            e_ = (min(u, v), max(u, v))
            if e_ in edge_index and e_ not in s0.E_core:
                sel_idx.append(edge_index[e_])

        if not sel_idx:
            continue

        idx_tensor = torch.as_tensor(sel_idx, device=device, dtype=torch.long)
        q_est = q_t.index_select(0, idx_tensor).sum().float()
        delta_i = (y_t.float() - q_est).view(1)

        if use_gl:
            beta = choose_beta(delta_i.detach())
            loss_i = _gl_loss(delta_i, alpha=alpha, beta=beta).mean()
        else:
            loss_i = F.huber_loss(delta_i, torch.zeros_like(delta_i), delta=1.0, reduction="mean")

        scaler.scale(loss_i / denom).backward()
        valid_count += 1
        loss_sum += float(loss_i.detach().item())

    if valid_count == 0:
        optim.zero_grad(set_to_none=True)
        return 0.0

    scaler.unscale_(optim)

    if valid_count != len(batch):
        correction = float(len(batch)) / float(valid_count)
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(correction)

    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optim)
    scaler.update()

    return loss_sum / float(valid_count)


def _split_tensor_by_counts(x: torch.Tensor, counts: List[int]) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    start = 0
    for c in counts:
        end = start + int(c)
        out.append(x[start:end])
        start = end
    return out


def _merge_batched_packed_inputs(
    packs: List[Dict[str, object]],
    device: torch.device,
) -> Tuple[Dict[str, object], List[int]]:
    if not packs:
        raise ValueError("No packed inputs to merge.")

    node_x_chunks: List[torch.Tensor] = []
    edge_index_chunks: List[torch.Tensor] = []
    edge_attr_chunks: List[torch.Tensor] = []
    cand_pair_chunks: List[torch.Tensor] = []
    cand_attr_chunks: List[torch.Tensor] = []
    cand_counts: List[int] = []

    has_hetero = any(p.get("edge_index_dict", None) is not None for p in packs)
    rel_names: List[str] = []
    if has_hetero:
        for p in packs:
            edge_index_dict = p.get("edge_index_dict", None)
            if edge_index_dict is not None:
                rel_names = list(edge_index_dict.keys())
                break

    rel_chunks: Dict[str, List[torch.Tensor]] = {rel: [] for rel in rel_names}

    node_off = 0
    for p in packs:
        node_x = p["node_x"]
        edge_index = p["edge_index"]
        edge_attr = p["edge_attr"]
        cand_pairs = p["cand_pairs"]
        cand_edge_attr = p["cand_edge_attr"]

        n_nodes = int(node_x.shape[0])
        node_x_chunks.append(node_x)

        if edge_index.numel() > 0:
            edge_index_chunks.append(edge_index + node_off)
            edge_attr_chunks.append(edge_attr)

        n_cand = int(cand_pairs.shape[0])
        cand_counts.append(n_cand)
        if n_cand > 0:
            cand_pair_chunks.append(cand_pairs + node_off)
            cand_attr_chunks.append(cand_edge_attr)

        if rel_names:
            edge_index_dict = p.get("edge_index_dict", None)
            for rel in rel_names:
                rel_ei = edge_index_dict.get(rel, None) if edge_index_dict is not None else None
                if rel_ei is not None and rel_ei.numel() > 0:
                    rel_chunks[rel].append(rel_ei + node_off)

        node_off += n_nodes

    sample_pack0 = packs[0]
    edge_attr_dim = int(sample_pack0["edge_attr"].shape[1]) if sample_pack0["edge_attr"].dim() == 2 else 3
    cand_edge_dim = (
        int(sample_pack0["cand_edge_attr"].shape[1])
        if sample_pack0["cand_edge_attr"].dim() == 2
        else edge_feature_dim()
    )

    merged = {
        "node_x": torch.cat(node_x_chunks, dim=0) if node_x_chunks else torch.zeros((0, 0), dtype=torch.float32, device=device),
        "edge_index": (
            torch.cat(edge_index_chunks, dim=1)
            if edge_index_chunks
            else torch.zeros((2, 0), dtype=torch.long, device=device)
        ),
        "edge_attr": (
            torch.cat(edge_attr_chunks, dim=0)
            if edge_attr_chunks
            else torch.zeros((0, edge_attr_dim), dtype=torch.float32, device=device)
        ),
        "cand_pairs": (
            torch.cat(cand_pair_chunks, dim=0)
            if cand_pair_chunks
            else torch.zeros((0, 2), dtype=torch.long, device=device)
        ),
        "cand_edge_attr": (
            torch.cat(cand_attr_chunks, dim=0)
            if cand_attr_chunks
            else torch.zeros((0, cand_edge_dim), dtype=torch.float32, device=device)
        ),
        "window": max(int(p.get("window", 1)) for p in packs),
        "hist_node_x": None,
        "pairs": [],
        "cand_feats_np": np.zeros((0, cand_edge_dim), dtype=np.float32),
        "edge_attr_dict": None,
    }

    if rel_names:
        merged["edge_index_dict"] = {
            rel: (
                torch.cat(rel_chunks[rel], dim=1)
                if rel_chunks[rel]
                else torch.zeros((2, 0), dtype=torch.long, device=device)
            )
            for rel in rel_names
        }
    else:
        merged["edge_index_dict"] = None

    return merged, cand_counts


def _forward_q_for_packs(
    model,
    packs: List[Dict[str, object]],
    device: torch.device,
    amp_enabled: bool,
    need_grad: bool,
) -> List[torch.Tensor]:
    if len(packs)>1 and q_model_name() in ("attn","attn_gnn","pyg_transformer"):
        return [_forward_q_for_packs(model,[pack],device,amp_enabled,need_grad)[0] for pack in packs]
    merged, counts = _merge_batched_packed_inputs(packs, device=device)
    if int(merged["cand_pairs"].shape[0]) == 0:
        return [torch.zeros((0,), dtype=torch.float32, device=device) for _ in packs]

    autocast_enabled = bool(amp_enabled)
    if need_grad:
        if autocast_enabled:
            with get_autocast(device):
                q_all = _graph_model_forward(model, merged) if use_graph_q_model() else model(merged["cand_edge_attr"])
        else:
            q_all = _graph_model_forward(model, merged) if use_graph_q_model() else model(merged["cand_edge_attr"])
    else:
        with torch.no_grad():
            if autocast_enabled:
                with get_autocast(device):
                    q_all = _graph_model_forward(model, merged) if use_graph_q_model() else model(merged["cand_edge_attr"])
            else:
                q_all = _graph_model_forward(model, merged) if use_graph_q_model() else model(merged["cand_edge_attr"])

    q_all = q_all.view(-1)
    if not torch.isfinite(q_all).all():
        raise FloatingPointError("Nonfinite batched candidate scores")
    return _split_tensor_by_counts(q_all, counts)


def _train_step_microbatched(model, target, optim, scaler, device, amp_enabled, batch, replay=None, db=None):
    """One optimizer update per statistical batch, with bounded forward activations."""
    cap = max(1, int(getattr(cfg,"TRAIN_FORWARD_MICROBATCH",2)))
    if q_model_name() in ("attn", "attn_gnn", "pyg_transformer"):
        cap = 1  # Global pooling/candidate attention belongs to one replay state.
    if len(batch) <= cap:
        return _train_step_batched_forward(model,target,optim,scaler,device,amp_enabled,batch,replay,db)
    optim.zero_grad(set_to_none=True)
    loss_sum=0.0
    valid=0
    for start in range(0,len(batch),cap):
        subtotal,count = _train_step_batched_forward(
            model,target,optim,scaler,device,amp_enabled,batch[start:start+cap],replay,db,
            accumulate=True,normalizer=len(batch))
        loss_sum+=subtotal;valid+=count
    if not valid:
        return 0.0
    scaler.unscale_(optim)
    if valid != len(batch):
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(len(batch)/valid)
    torch.nn.utils.clip_grad_norm_(model.parameters(),float(getattr(cfg,"GRAD_CLIP_NORM",1.0)))
    scaler.step(optim);scaler.update()
    return loss_sum/valid


def _train_step_batched_forward(model, target, optim, scaler, device, amp_enabled, batch, replay=None, db=None, accumulate=False, normalizer=None):
    """
    Stage-2 switch path:
    - Batch model forward across samples for s_{t+n} and s_t.
    - Keep constrained b-matching on CPU per sample.
    """
    if db is None:
        raise ValueError("db must not be None when replay stores TVGStateRef")
    if use_recursive_temporal_mem():
        raise RuntimeError("TRAIN_STEP_BATCHED_FORWARD currently does not support TVG_USE_RECURSIVE_MEM=True")

    model.train()
    target.eval()

    use_gl = bool(getattr(cfg, "GL_USE", True))
    use_double = use_double_learning()
    alpha = float(getattr(cfg, "GL_ALPHA", 1.6))
    grad_clip = float(getattr(cfg, "GRAD_CLIP_NORM", 1.0))

    denom = max(1, len(batch) if normalizer is None else normalizer)
    valid_count = 0
    loss_sum = 0.0
    loss_terms: List[torch.Tensor] = []

    if not accumulate:
        optim.zero_grad(set_to_none=True)

    seq_meta = []
    next_packs = []
    cur_packs = []

    for seq in batch:
        r_n = 0.0
        for k, tr in enumerate(seq):
            r_n += (cfg.GAMMA ** k) * tr.r

        s_tpn, hist_tpn = unpack_tvg_state_ref(db, seq[-1].s_next)
        s0, hist_s0 = unpack_tvg_state_ref(db, seq[0].s)
        pack_next = build_tvg_inputs(s_tpn, device, hist_states=hist_tpn)
        pack_cur = build_tvg_inputs(s0, device, hist_states=hist_s0)

        seq_meta.append({
            "seq": seq,
            "R": r_n,
            "s_tpn": s_tpn,
            "s0": s0,
            "pack_next": pack_next,
            "pack_cur": pack_cur,
        })
        next_packs.append(pack_next)
        cur_packs.append(pack_cur)

    if use_double:
        q_next_sel_list = _forward_q_for_packs(model, next_packs, device=device, amp_enabled=amp_enabled, need_grad=False)
        q_next_tgt_list = _forward_q_for_packs(target, next_packs, device=device, amp_enabled=amp_enabled, need_grad=False)
    else:
        q_next_sel_list = _forward_q_for_packs(target, next_packs, device=device, amp_enabled=amp_enabled, need_grad=False)
        q_next_tgt_list = q_next_sel_list

    q_cur_list = _forward_q_for_packs(model, cur_packs, device=device, amp_enabled=amp_enabled, need_grad=True)

    for i, meta in enumerate(seq_meta):
        seq = meta["seq"]
        s_tpn = meta["s_tpn"]
        pairs_next = meta["pack_next"]["pairs"]
        feats_next = meta["pack_next"]["cand_feats_np"]
        q_next_sel = q_next_sel_list[i]
        q_next_tgt = q_next_tgt_list[i]

        if seq[-1].done or feats_next.size == 0:
            q_boot = 0.0
        else:
            scores_next_sel = {pairs_next[j]: float(q_next_sel[j].item()) for j in range(len(pairs_next))}
            max_deg_next = make_max_deg(s_tpn.layer_map)
            a_star = bmatch_with_requirements_interlayer_sgl(
                scores=scores_next_sel,
                max_deg=max_deg_next,
                E_core=s_tpn.E_core,
                visible_pairs=s_tpn.visible_pairs, E_prev=s_tpn.E_prev,
                layer_map=s_tpn.layer_map,
                plane_map=s_tpn.plane_map,
                deg_isl_used=s_tpn.deg_isl_used,
                N=len(s_tpn.nodes),
                require_gs_per_layer=True,
                max_repair_steps=int(getattr(cfg, "MAX_REPAIR_STEPS", 256)),
            )

            a_star_interlayer = remove_E_core_graph(E_core=s_tpn.E_core, E_t=a_star)
            if use_double:
                scores_next_eval = {pairs_next[j]: float(q_next_tgt[j].item()) for j in range(len(pairs_next))}
            else:
                scores_next_eval = scores_next_sel
            q_boot = sum(scores_next_eval[e] for e in a_star_interlayer) if a_star_interlayer else 0.0

        y_t = torch.tensor(
            meta["R"] + (cfg.GAMMA ** len(seq)) * q_boot,
            dtype=torch.float32,
            device=device,
        )

        pairs_t = meta["pack_cur"]["pairs"]
        feats_t = meta["pack_cur"]["cand_feats_np"]
        q_t = q_cur_list[i]
        if feats_t.size == 0:
            continue

        edge_index = {p: j for j, p in enumerate(pairs_t)}
        sel_idx = []
        for (u, v) in seq[0].E_t:
            e_ = (min(u, v), max(u, v))
            if e_ in edge_index and e_ not in meta["s0"].E_core:
                sel_idx.append(edge_index[e_])
        if not sel_idx:
            continue

        idx_tensor = torch.as_tensor(sel_idx, device=device, dtype=torch.long)
        q_est = q_t.index_select(0, idx_tensor).sum().float()
        delta_i = (y_t.float() - q_est).view(1)

        if use_gl:
            beta = choose_beta(delta_i.detach())
            loss_i = _gl_loss(delta_i, alpha=alpha, beta=beta).mean()
        else:
            loss_i = F.huber_loss(delta_i, torch.zeros_like(delta_i), delta=1.0, reduction="mean")

        loss_terms.append(loss_i / denom)
        valid_count += 1
        loss_sum += float(loss_i.detach().item())

    if valid_count == 0:
        if accumulate:
            return 0.0, 0
        optim.zero_grad(set_to_none=True)
        return 0.0

    # In batched-forward mode, per-sample losses share one graph from q_cur_list.
    # Backward once on the aggregated loss to avoid "backward through graph a second time".
    loss_total = torch.stack(loss_terms).sum()
    scaler.scale(loss_total).backward()
    if accumulate:
        return loss_sum, valid_count

    scaler.unscale_(optim)

    if valid_count != len(batch):
        correction = float(len(batch)) / float(valid_count)
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(correction)

    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optim)
    scaler.update()

    return loss_sum / float(valid_count)


if __name__ == "__main__":
    main()
