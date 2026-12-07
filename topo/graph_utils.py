
# -*- coding: utf-8 -*-
"""
几何/图工具：
- 经纬高 -> 直线距离（ECEF 近似）
- 快速评估指标（Conn/AvgHop/AvgDelay/Switch）
- 构建基准图（骨干+上分钟仍可见）→ 度/分量
- rem_vis（未来剩余可见分钟）
"""
import math
from dataclasses import dataclass
import numpy as np
import networkx as nx
from typing import List, Dict, Tuple, Set

C_LIGHT = 299_792_458.0  # m/s
R_EARTH = 6371000.0      # m

def llh_to_ecef_distance_m(lat1, lon1, alt1_m, lat2, lon2, alt2_m) -> float:
    la1, lo1 = math.radians(lat1), math.radians(lon1)
    la2, lo2 = math.radians(lat2), math.radians(lon2)
    r1 = R_EARTH + alt1_m
    r2 = R_EARTH + alt2_m
    x1 = r1 * math.cos(la1) * math.cos(lo1)
    y1 = r1 * math.cos(la1) * math.sin(lo1)
    z1 = r1 * math.sin(la1)
    x2 = r2 * math.cos(la2) * math.cos(lo2)
    y2 = r2 * math.cos(la2) * math.sin(lo2)
    z2 = r2 * math.sin(la2)
    dx,dy,dz = x1-x2, y1-y2, z1-z2
    return math.sqrt(dx*dx+dy*dy+dz*dz)

def largest_component_ratio(E:Set[Tuple[int,int]], N:int) -> float:
    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_edges_from(E)
    if G.number_of_nodes()==0: return 0.0
    comps = list(nx.connected_components(G))
    if not comps: return 0.0
    return max(len(c) for c in comps)/N

@dataclass(frozen=True)
class PathMetrics:
    hop: float
    delay_s: float
    reachable_pair_ratio: float
    reachable_pairs: int
    total_pairs: int
    conditional_hop: float
    conditional_delay_s: float
    penalized_hop: float
    penalized_delay_s: float


def all_pairs_path_metrics(E, N, dist_m, max_link_distance_m=100_000_000.0):
    """Independent unweighted/weighted shortest paths over ALL unordered node pairs.

    Unreachable pairs have infinite raw distance. Reward penalties are N hops and
    N * max_link_distance_m/c, strictly above any simple legal path bound.
    No path lists or dense all-time tensors are retained.
    """
    if N < 2:
        raise ValueError("All-pairs metrics require at least two nodes")
    if not math.isfinite(max_link_distance_m) or max_link_distance_m <= 0:
        raise ValueError("Invalid geometric upper bound")
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for u, v in sorted(E):
        if not (0 <= u < N and 0 <= v < N) or u == v:
            raise ValueError(f"Invalid topology edge {(u,v)}")
        if (u,v) in dist_m:
            d = float(dist_m[u,v])
        elif (v,u) in dist_m:
            d = float(dist_m[v,u])
        else:
            raise ValueError(f"Missing distance for selected edge {(u,v)}; no numerical fallback allowed")
        if not math.isfinite(d) or not 0 < d <= max_link_distance_m:
            raise ValueError(f"Invalid/out-of-bound distance {d} for {(u,v)}")
        G.add_edge(u, v, weight=d/C_LIGHT)
    hop_sum = delay_sum = 0.0
    reachable = 0
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
    except ImportError:
        # Correct low-dependency fallback; it still covers every source.
        for source in range(N):
            hops = nx.single_source_shortest_path_length(G, source)
            delays = nx.single_source_dijkstra_path_length(G, source, weight="weight")
            for target, h in hops.items():
                if target > source:
                    reachable += 1
                    hop_sum += h
                    delay_sum += delays[target]
    else:
        rows, cols, weights = [], [], []
        for u, v, data in G.edges(data=True):
            rows.extend((u,v)); cols.extend((v,u)); weights.extend((data["weight"],)*2)
        graph = csr_matrix((weights,(rows,cols)),shape=(N,N))
        targets = np.arange(N)[None,:]
        for start in range(0,N,32):
            sources = np.arange(start,min(N,start+32))
            hops = dijkstra(graph,directed=False,indices=sources,unweighted=True)
            delays = dijkstra(graph,directed=False,indices=sources)
            mask = (targets > sources[:,None]) & np.isfinite(hops)
            reachable += int(mask.sum())
            hop_sum += float(hops[mask].sum())
            delay_sum += float(delays[mask].sum())
    total = N*(N-1)//2
    missing = total - reachable
    return PathMetrics(
        hop_sum/total if not missing else math.inf,
        delay_sum/total if not missing else math.inf,
        reachable/total, reachable, total,
        hop_sum/reachable if reachable else math.nan,
        delay_sum/reachable if reachable else math.nan,
        (hop_sum + missing*N)/total,
        (delay_sum + missing*N*max_link_distance_m/C_LIGHT)/total,
    )


def avg_hop_delay(E, N, dist_m, num_anchors=None):
    # Compatibility argument retained; sampling is intentionally disabled.
    metrics = all_pairs_path_metrics(E, N, dist_m)
    return metrics.hop, metrics.delay_s


def switching_events(E_t, E_prev, visible):
    if not set(E_t) <= set(visible):
        raise ValueError("Switch decomposition requires a visible current topology")
    forced = set(E_prev) - set(visible)
    voluntary = (set(E_prev) & set(visible)) - set(E_t)
    added = set(E_t) - set(E_prev)
    return {"forced": len(forced), "voluntary": len(voluntary), "new": len(added),
            "total": len(forced) + len(voluntary) + len(added)}


def switch_count(E_t:Set[Tuple[int,int]], E_tm1:Set[Tuple[int,int]]) -> int:
    diff = (E_t - E_tm1) | (E_tm1 - E_t)
    return len(diff)

class DSU:
    def __init__(self, n):
        self.p=list(range(n)); self.r=[0]*n
    def find(self,x):
        while self.p[x]!=x:
            self.p[x]=self.p[self.p[x]]; x=self.p[x]
        return x
    def union(self,a,b):
        a=self.find(a); b=self.find(b)
        if a==b: return
        if self.r[a]<self.r[b]: a,b=b,a
        self.p[b]=a
        if self.r[a]==self.r[b]: self.r[a]+=1

def build_base_graph(N:int,
                     E_core:Set[Tuple[int,int]],
                     E_prev:Set[Tuple[int,int]],
                     visible:Set[Tuple[int,int]]):
    adj=[set() for _ in range(N)]
    E_base=set()
    def add(u,v):
        if u==v: return
        if u>v: u,v=v,u
        if (u,v) in E_base: return
        if (u,v) not in visible: return
        E_base.add((u,v)); adj[u].add(v); adj[v].add(u)
    for (u,v) in E_core: add(u,v)
    for (u,v) in E_prev: add(u,v)
    deg_base=[len(adj[i]) for i in range(N)]
    dsu=DSU(N)
    for (u,v) in E_base: dsu.union(u,v)
    comp_id=[dsu.find(i) for i in range(N)]
    return deg_base, comp_id, E_base

def build_keep_graph(N:int,
                     E_core:Set[Tuple[int,int]],
                     E_prev:Set[Tuple[int,int]],
                     visible:Set[Tuple[int,int]]):

    E_keep=set(E_core)
    def add(u,v):
        if u==v: return
        if u>v: u,v=v,u
        if (u,v) in E_keep: return
        if (u,v) not in visible: return
        E_keep.add((u,v))
    # for (u,v) in E_core: add(u,v)
    for (u,v) in E_prev: add(u,v)
    return E_keep

def remove_E_core_graph(E_core:Set[Tuple[int,int]],
                        E_t:Set[Tuple[int,int]]):
    E_interlayer=set(E_t)
    def remove(u,v):
        if u==v: return
        if u>v: u,v=v,u
        if (u,v)  not in E_interlayer: return
        E_interlayer.remove((u,v))
    for (u,v) in E_core: remove(u,v)
    return E_interlayer

def build_future_rem_visibility(vis: np.ndarray, t: int, horizon: int = 60) -> np.ndarray:
    """Consecutive visible frames including t; bounded exogenous prediction window."""
    T, N, _ = vis.shape
    if not 0 <= t < T or horizon < 1:
        raise ValueError("Invalid visibility time/horizon")
    out = np.zeros((N, N), dtype=np.int32)
    active = np.asarray(vis[t], dtype=bool).copy()
    for tt in range(t, min(T, t + int(horizon))):
        active &= vis[tt] != 0
        out += active
        if not active.any():
            break
    return out
