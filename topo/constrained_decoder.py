"""Aggregate GS quotas and GEO--MEO plane quotas with joint capacity allocation."""
from dataclasses import dataclass
import math
from time import perf_counter
import networkx as nx


class DecodeFailure(RuntimeError):
    def __init__(self, status, reason, audit=None):
        self.status, self.reason, self.audit = status, reason, audit or {}
        super().__init__(f"{status}: {reason}")


def canonical(edges):
    return {(min(u, v), max(u, v)) for u, v in edges}


def audit_topology(edges, visible, layers, planes, max_isl, max_sgl, quotas, require_geo_meo):
    edges, visible = canonical(edges), canonical(visible)
    N = len(layers)
    isl, sgl = [0]*N, [0]*N
    counts = {L: 0 for L in ("LEO", "MEO", "GEO")}
    plane_counts = {p: 0 for i, p in planes.items() if layers[i] == "MEO"}
    invalid = []
    for u, v in edges:
        if not 0 <= u < v < N or (layers[u] == layers[v] == "GS"):
            invalid.append((u, v))
            continue
        if "GS" in (layers[u], layers[v]):
            sgl[u] += 1; sgl[v] += 1
            counts[layers[v] if layers[u] == "GS" else layers[u]] += 1
        else:
            isl[u] += 1; isl[v] += 1
            if {layers[u], layers[v]} == {"GEO", "MEO"}:
                m = u if layers[u] == "MEO" else v
                plane_counts[planes[m]] += 1
    result = {
        "invalid_edges": sorted(invalid), "invisible_edges": sorted(edges-visible),
        "isl_excess": [max(0, isl[i]-max_isl[i]) for i in range(N)],
        "sgl_excess": [max(0, sgl[i]-max_sgl[i]) for i in range(N)],
        "gs_layer_counts": counts,
        "gs_degrees": {i:sgl[i] for i in range(N) if layers[i]=="GS"},
        "gs_layer_shortfall": {L: max(0, int(quotas.get(L, 0))-counts[L]) for L in counts},
        "geo_meo_plane_counts": plane_counts,
        "geo_meo_plane_shortfall": {p: max(0, 1-n) if require_geo_meo else 0 for p, n in plane_counts.items()},
    }
    result["feasible"] = not (invalid or result["invisible_edges"] or any(result["isl_excess"])
                              or any(result["sgl_excess"]) or any(result["gs_layer_shortfall"].values())
                              or any(result["geo_meo_plane_shortfall"].values()))
    return result


@dataclass
class DecodeResult:
    edges: set
    mandatory_edges: set
    audit: dict
    status: str = "FEASIBLE"
    decode_s: float = 0.0
    audit_s: float = 0.0


def decode_topology(scores, visible, core, layers, planes, max_isl, max_sgl,
                    quotas, require_geo_meo=True, threshold=0.0, retained=(), filter_optional=True):
    """Exact feasibility allocation followed by thresholded greedy optional filling.

    Allocation minimizes deterministic score rank, not the full topology objective.
    Infeasibility is certified only for the supplied candidate/mandatory-edge domain.
    Inputs and caller-owned degree arrays are never mutated.
    """
    started = perf_counter()
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Optional edge threshold must be finite and nonnegative")
    N = len(layers)
    if set(layers) != set(range(N)) or len(max_isl) != N or len(max_sgl) != N:
        raise ValueError("Noncontiguous nodes or inconsistent degree arrays")
    if any(int(x) != x or x < 0 for x in [*max_isl, *max_sgl, *quotas.values()]):
        raise ValueError("Budgets and quotas must be nonnegative integers")
    visible = canonical(visible)
    score = {}
    for (u,v), value in scores.items():
        edge = min(u,v), max(u,v)
        if not 0 <= edge[0] < edge[1] < N or edge not in visible:
            raise DecodeFailure("INVALID_OUTPUT", f"Invalid/invisible candidate {edge}")
        if layers[u] == layers[v] == "GS" or not math.isfinite(value):
            raise DecodeFailure("INVALID_OUTPUT", f"Invalid candidate type/score {edge}")
        score[edge] = float(value)
    selected = canonical(core) | canonical(retained)
    audit_start = perf_counter()
    initial = audit_topology(selected, visible, layers, planes, max_isl, max_sgl, {}, False)
    audit_s = perf_counter() - audit_start
    if initial["invalid_edges"] or initial["invisible_edges"] or any(initial["isl_excess"]) or any(initial["sgl_excess"]):
        raise DecodeFailure("INFEASIBLE_PROVEN", "Mandatory-edge domain violates visibility/degree constraints", initial)
    isl, sgl = [0]*N, [0]*N
    def add(edge):
        u, v = edge
        selected.add(edge)
        deg = sgl if "GS" in (layers[u], layers[v]) else isl
        deg[u] += 1; deg[v] += 1
    for edge in sorted(selected):
        u, v = edge
        deg = sgl if "GS" in (layers[u], layers[v]) else isl
        deg[u] += 1; deg[v] += 1
    ordered = sorted(score, key=lambda e: (-score[e], e))
    ranks = {edge: rank for rank, edge in enumerate(ordered)}

    def allocate(kind, demands):
        demands = {k: int(v) for k,v in demands.items() if v > 0}
        if not demands:
            return
        graph = nx.DiGraph()
        source = ("source", kind)
        graph.add_node(source, demand=-sum(demands.values()))
        for key, count in demands.items():
            graph.add_node(("quota", key), demand=count)
        options = []
        for edge in ordered:
            if edge in selected:
                continue
            u,v = edge
            if kind == "sgl":
                if (layers[u] == "GS") == (layers[v] == "GS"):
                    continue
                left,right = (u,v) if layers[u] == "GS" else (v,u)
                key, deg, cap = layers[right], sgl, max_sgl
            else:
                if {layers[u],layers[v]} != {"GEO","MEO"}:
                    continue
                left,right = (u,v) if layers[u] == "GEO" else (v,u)
                key, deg, cap = planes[right], isl, max_isl
            if key not in demands:
                continue
            a,b = ("left",left),("right",right)
            graph.add_edge(source, a, capacity=cap[left]-deg[left], weight=0)
            graph.add_edge(a,b,capacity=1,weight=ranks[edge])
            graph.add_edge(b,("quota",key),capacity=cap[right]-deg[right],weight=0)
            options.append((edge,a,b))
        try:
            flow = nx.min_cost_flow(graph)
        except nx.NetworkXUnfeasible as exc:
            raise DecodeFailure("INFEASIBLE_PROVEN", f"Joint {kind} allocation infeasible in declared candidate/mandatory-edge domain",
                                audit_topology(selected,visible,layers,planes,max_isl,max_sgl,quotas,require_geo_meo)) from exc
        for edge,a,b in options:
            if flow.get(a,{}).get(b,0):
                add(edge)

    counts = initial["gs_layer_counts"]
    allocate("sgl", {L:max(0,n-counts[L]) for L,n in quotas.items()})
    if require_geo_meo:
        allocate("isl", {p:max(0,1-n) for p,n in initial["geo_meo_plane_counts"].items()})
    mandatory = set(selected)
    for edge in ordered:
        if edge in selected or (filter_optional and score[edge] < threshold):
            continue
        u,v=edge
        deg,cap = (sgl,max_sgl) if "GS" in (layers[u],layers[v]) else (isl,max_isl)
        if deg[u]<cap[u] and deg[v]<cap[v]:
            add(edge)
    audit_start = perf_counter()
    audit = audit_topology(selected,visible,layers,planes,max_isl,max_sgl,quotas,require_geo_meo)
    audit_s += perf_counter() - audit_start
    if not audit["feasible"]:
        raise DecodeFailure("INVALID_OUTPUT", "Final constraint audit failed", audit)
    return DecodeResult(selected, mandatory, audit, decode_s=perf_counter()-started-audit_s, audit_s=audit_s)
