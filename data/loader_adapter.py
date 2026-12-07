
# -*- coding: utf-8 -*-
"""
数据加载适配器：
- 优先尝试导入你现有的 data_loader.py 并使用其接口（若可用）
- 否则，提供最小的占位实现/读取 npy 的可视矩阵
- 负责把“每分钟候选边”构造成 EdgeCand（含 dist, rem_vis）
"""
import json
from pathlib import Path
from collections.abc import Mapping
import numpy as np
from typing import Dict, List, Tuple, Set
from dataclasses import dataclass, replace
from config.config import cfg
from topo.graph_utils import llh_to_ecef_distance_m, build_future_rem_visibility
from data.position_store import FrameCache, open_position_store

@dataclass
class Node:
    id: int
    layer: str      # "LEO"/"MEO"/"GEO"/"GS"
    plane: int      # 轨道面编号，非 LEO 可设 -1
    lat: float
    lon: float
    alt_km: float

@dataclass
class EdgeCand:
    u: int
    v: int
    dist_m: float
    rem_vis_min: float
    visible: bool = True

class _NodeFrames(Mapping):
    def __init__(self, xyz, names, stations, start, stop, cache_frames):
        from pyproj import Transformer
        self.xyz, self.names, self.stations = xyz, names, stations
        self.start, self.stop = start, stop
        self.cache = FrameCache(cache_frames)
        self.transform = Transformer.from_crs("epsg:4978", "epsg:4979", always_xy=True)

    def __len__(self):
        return self.stop - self.start

    def __iter__(self):
        return iter(range(len(self)))

    def __getitem__(self, t):
        t = int(t)
        if not 0 <= t < len(self):
            raise IndexError(f"Local position time {t} outside [0,{len(self)})")
        hit = self.cache.get(t)
        if hit is not None:
            return hit
        xyz = self.xyz[self.start + t] * 1000.0
        lon, lat, alt = self.transform.transform(xyz[:, 0], xyz[:, 1], xyz[:, 2])
        nodes = []
        for i, name in enumerate(self.names):
            layer = name[:3]
            if layer not in ("LEO", "MEO", "GEO"):
                raise ValueError(f"Unknown satellite name {name!r}")
            plane = safe_plane_id_from_name(name) if layer == "LEO" else safe_plane_id_from_name_MEO_GEO(name)
            nodes.append(Node(i, layer, plane, float(lat[i]), float(lon[i]), float(alt[i] / 1000)))
        for name, (lat_g, lon_g) in sorted(self.stations.items()):
            nodes.append(Node(len(nodes), "GS", -1, float(lat_g), float(lon_g), 0.0))
        self.cache[t] = nodes
        return nodes


class DataBundle:
    """All public frame indices are LOCAL; intervals and logs use absolute indices."""
    def __init__(self):
        self.time_steps = 0
        self.t_start_abs = 0
        self.t_end_abs_exclusive = 0
        self.nodes_by_t = {}
        self.vis_matrix = None
        self.layer_map = {}
        self.plane_map = {}
        self.sat_id_map = {}

    def to_absolute(self, t):
        if not 0 <= int(t) < self.time_steps:
            raise IndexError(f"Local time {t} outside [0,{self.time_steps})")
        return self.t_start_abs + int(t)

    def remaining_visibility(self, t):
        self.to_absolute(t)
        return build_future_rem_visibility(self._forecast_vis, t, self.forecast_horizon)

    def close(self):
        for array in (getattr(self, "_vis_full", None), getattr(self.nodes_by_t, "xyz", None)):
            if isinstance(array, np.memmap) and not array._mmap.closed:
                array._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class _SelectedFrames:
    """Project only the requested frames or edge vectors from the parent mmap."""

    def __init__(self, source, indices):
        self.source = source
        self.indices = np.asarray(indices, dtype=np.intp)
        self.shape = (len(source), len(indices), len(indices))

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if isinstance(key, tuple):
            t, u, v = key
            return self.source[t, self.indices[u], self.indices[v]]
        return self.source[key][np.ix_(self.indices, self.indices)]


class _SelectedNodes(Mapping):
    def __init__(self, source, indices):
        self.source = source
        self.indices = indices
        self.xyz = source.xyz
        self.cache = FrameCache(getattr(cfg, "DATA_CACHE_FRAMES", 4))

    def __len__(self):
        return len(self.source)

    def __iter__(self):
        return iter(self.source)

    def __getitem__(self, t):
        hit = self.cache.get(t)
        if hit is None:
            original = self.source[t]
            hit = [replace(original[i], id=j) for j, i in enumerate(self.indices)]
            self.cache[t] = hit
        return hit


def _apply_scenario(db, scenario):
    parent_names = list(db.sat_id_map.values())
    indices = scenario["source_indices"]
    if (not indices or any(type(i) is not int or not 0 <= i < len(parent_names) for i in indices)
            or indices != sorted(set(indices)) or [parent_names[i] for i in indices] != scenario["node_names"]):
        raise ValueError("Scenario indices do not match the parent visibility/position node order")
    if (db.source_manifest["position_sha256"] != scenario["position_sha256"]
            or db.source_manifest["visibility_shape"] != scenario["visibility_shape"]):
        raise ValueError("Scenario source data identity mismatch")
    db.vis_matrix = _SelectedFrames(db.vis_matrix, indices)
    db._forecast_vis = _SelectedFrames(db._forecast_vis, indices)
    db.nodes_by_t = _SelectedNodes(db.nodes_by_t, indices)
    db.sat_id_map = dict(enumerate(scenario["node_names"]))
    nodes = db.nodes_by_t[0]
    db.layer_map = {n.id: n.layer for n in nodes}
    db.plane_map = {n.id: n.plane for n in nodes}
    db.source_manifest.update(node_names=scenario["node_names"], scenario_id=scenario["id"],
                              source_indices=indices, scenario_nodes=len(indices),
                              scenario_visibility_shape=[scenario["visibility_shape"][0], len(indices), len(indices)])


def load_everything(t_start: int = None, t_end_exclusive: int = None, *, scenario=None) -> DataBundle:
    from config_data_loader import SATELLITE_POSITION_FILE, GROUND_STATIONS, START_TIME
    if getattr(cfg, "SCALED_SCENARIO_NPZ", ""):
        raise NotImplementedError("Scaled scenario loading must supply a verified node/time mapping; refusing silent full-scale fallback")
    path = Path(cfg.ACCESS_MATRIX_NPY)
    if not path.is_file():
        raise FileNotFoundError(f"Visibility NPY missing: {path}. Rebuild it explicitly with a verified name-to-ID mapping.")
    vis = np.load(path, mmap_mode="r", allow_pickle=False)
    if vis.ndim != 3 or vis.shape[1] != vis.shape[2] or vis.dtype != np.uint8:
        raise ValueError("Visibility must be an uint8 NPY with shape (T,N,N)")
    start = int(cfg.DATA_T_START if t_start is None else t_start)
    end = cfg.DATA_T_END if t_end_exclusive is None else t_end_exclusive
    end = vis.shape[0] if end is None else int(end)
    if not 0 <= start < end <= vis.shape[0]:
        frames = vis.shape[0]
        vis._mmap.close()
        raise ValueError(f"Invalid absolute interval [{start},{end}); data has {frames} frames")
    try:
        xyz, meta = open_position_store(
            getattr(cfg, "POSITION_JSON", SATELLITE_POSITION_FILE),
            getattr(cfg, "POSITION_CACHE_DIR", "data/cache/positions"),
        )
    except Exception:
        vis._mmap.close()
        raise
    if xyz.shape[0] != vis.shape[0] or xyz.shape[1] + len(GROUND_STATIONS) != vis.shape[1]:
        raise ValueError("Position/visibility dimensions disagree; check seed-satellite filtering and GS order")
    if {"LEO", "MEO", "GEO"} & set(meta["names"]):
        raise ValueError("Duplicate/seed satellite objects must be removed before loading")
    if meta.get("start_time") != START_TIME:
        raise ValueError("Position epoch differs from configured visibility epoch")
    db = DataBundle()
    db._vis_full = vis
    db.t_start_abs, db.t_end_abs_exclusive = start, end
    db.time_steps = end - start
    db.vis_matrix = vis[start:end]  # read-only view; never astype/copy the time window
    db.forecast_horizon = int(getattr(cfg, "REM_VIS_HORIZON", 60))
    if db.forecast_horizon < 1:
        raise ValueError("REM_VIS_HORIZON must include at least the current frame")
    db._forecast_vis = vis[start:min(vis.shape[0], end + db.forecast_horizon - 1)]
    db.nodes_by_t = _NodeFrames(xyz, meta["names"], GROUND_STATIONS, start, end,
                               getattr(cfg, "DATA_CACHE_FRAMES", 4))
    db.sat_id_map = dict(enumerate(meta["names"] + sorted(GROUND_STATIONS)))
    nodes = db.nodes_by_t[0]
    db.layer_map = {n.id: n.layer for n in nodes}
    db.plane_map = {n.id: n.plane for n in nodes}
    db.source_manifest = {"position_sha256": meta["source_sha256"],
                          "visibility_path": str(path.resolve()), "visibility_shape": list(vis.shape),
                          "start_abs": start, "end_abs_exclusive": end,
                          "forecast_horizon_frames": db.forecast_horizon,
                          "time_step_s": 60, "epoch": START_TIME,
                          "node_names": list(db.sat_id_map.values())}
    if scenario is not None:
        try:
            _apply_scenario(db, scenario)
        except Exception:
            db.close()
            raise
    return db


def safe_plane_id_from_name(name:str)->int:
    try:
        return int(name[3:5])  # 例如 LEO2310 -> 23
    except:
        return -1

def safe_plane_id_from_name_MEO_GEO(name:str)->int:
    try:
        return int(name[3:4])  # 例如 MEO23 -> 2
    except:
        return -1

def _ecef_spherical(nodes):
    # Same geometry as graph_utils.llh_to_ecef_distance_m, vectorized per frame.
    coordinates=np.asarray([(n.lat,n.lon,n.alt_km) for n in nodes],dtype=np.float64)
    lat,lon=np.radians(coordinates[:,:2]).T
    radius=6371000.0+coordinates[:,2]*1000.0
    return np.column_stack((radius*np.cos(lat)*np.cos(lon),
                            radius*np.cos(lat)*np.sin(lon),radius*np.sin(lat)))


def _candidates(db,t,interlayer_only):
    V=db.vis_matrix[t]
    nodes=db.nodes_by_t[t]
    if interlayer_only:
        mask=getattr(db,"_candidate_type_mask",None)
        if mask is None:
            from topo.intra_backbone import build_intra_backbone
            names=np.asarray([n.layer for n in nodes])
            gs=names=="GS"
            mask=(gs[:,None]^gs[None,:]) | ((names[:,None]!=names[None,:]) & ~gs[:,None] & ~gs[None,:])
            for u,v in build_intra_backbone(nodes,db.layer_map,db.plane_map):
                mask[u,v]=mask[v,u]=True
            db._candidate_type_mask=mask
        u,v=np.where(np.triu((V==1)&mask,1))
    else:
        u,v=np.where(np.triu(V==1,1))
    xyz=_ecef_spherical(nodes)
    distances=np.linalg.norm(xyz[u]-xyz[v],axis=1)
    if not np.isfinite(distances).all() or np.any(distances<=0):
        raise ValueError("Invalid candidate geometry; duplicated/coincident nodes must be resolved")
    remaining=np.zeros(len(u),dtype=np.int32)
    active=np.ones(len(u),dtype=bool)
    # Predict only the requested links, preserving the same inclusive-current-frame count.
    for tt in range(t,min(len(db._forecast_vis),t+db.forecast_horizon)):
        active &= db._forecast_vis[tt,u,v]==1
        remaining += active
        if not active.any():break
    return [EdgeCand(int(a),int(b),float(d),float(r)) for a,b,d,r in zip(u,v,distances,remaining)]


def build_edge_candidates_at_t(db:DataBundle,t:int):
    return _candidates(db,t,False)


def build_edge_candidates_interlayer_sgl(db:DataBundle,t:int):
    # Same candidate universe with/without mandatory skeleton inclusion.
    return _candidates(db,t,True)


def get_visible_dist_map_at_t(db:DataBundle,t:int):
    db.to_absolute(t)
    cache=getattr(db,"_visible_dist_cache",None)
    if cache is None:
        cache=FrameCache(getattr(cfg,"DATA_CACHE_FRAMES",4))
        db._visible_dist_cache=cache
    hit=cache.get(t)
    if hit is not None:return hit
    V=db.vis_matrix[t]
    nodes=db.nodes_by_t[t]
    if V.shape!=(len(nodes),len(nodes)):raise ValueError("Node/visibility shape mismatch")
    u,v=np.where(np.triu(V==1,1))
    xyz=_ecef_spherical(nodes)
    distances=np.linalg.norm(xyz[u]-xyz[v],axis=1)
    result={(int(a),int(b)):float(d) for a,b,d in zip(u,v,distances)}
    cache[t]=result
    return result
