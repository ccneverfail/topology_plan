"""Run provenance and explicit constraint/path statistics for revised experiments."""
from dataclasses import asdict
from pathlib import Path
import json
import platform
import sys
import math

from config.config import cfg
from data.position_store import sha256_file
from topo.constrained_decoder import audit_topology


def state_audit(edges, state):
    isl = [getattr(cfg, "MAX_DEG_ISL_"+state.layer_map[i]) for i in range(len(state.nodes))]
    sgl = [getattr(cfg, "MAX_DEG_SGL_"+state.layer_map[i]) for i in range(len(state.nodes))]
    quotas = {L:getattr(cfg,"REQ_SGL_"+L) for L in ("LEO","MEO","GEO")}
    return audit_topology(edges,state.visible_pairs,state.layer_map,state.plane_map,
                          isl,sgl,quotas,cfg.REQUIRE_GEO_MEO)


def metric_columns():
    return ["reachable_pair_ratio","reachable_pairs","total_pairs","conditional_hop",
            "conditional_delay_s","penalized_hop","penalized_delay_s","switch_forced",
            "switch_voluntary","switch_new","initial_establishments","constraints_feasible",
            "visibility_violations","isl_overbudget_nodes","sgl_overbudget_nodes",
            "gs_leo_shortfall","gs_meo_shortfall","gs_geo_shortfall","geo_meo_missing_planes",
            "gs_served_count","gs_total_count","gs_min_sgl_degree","gs_max_sgl_degree"]


def metric_record(db, audit, t):
    pm = asdict(db.last_path_metrics)
    pm.pop("hop");pm.pop("delay_s")
    events=db.last_switch_events
    pm.update(switch_forced=events["forced"] if t else 0,
              switch_voluntary=events["voluntary"] if t else 0,
              switch_new=events["new"] if t else 0,
              initial_establishments=events["new"] if not t else 0,
              constraints_feasible=int(audit["feasible"]),
              visibility_violations=len(audit["invisible_edges"]),
              isl_overbudget_nodes=sum(x>0 for x in audit["isl_excess"]),
              sgl_overbudget_nodes=sum(x>0 for x in audit["sgl_excess"]),
              gs_leo_shortfall=audit["gs_layer_shortfall"]["LEO"],
              gs_meo_shortfall=audit["gs_layer_shortfall"]["MEO"],
              gs_geo_shortfall=audit["gs_layer_shortfall"]["GEO"],
              geo_meo_missing_planes=sum(x>0 for x in audit["geo_meo_plane_shortfall"].values()),
              gs_served_count=sum(x>0 for x in audit["gs_degrees"].values()),
              gs_total_count=len(audit["gs_degrees"]),
              gs_min_sgl_degree=min(audit["gs_degrees"].values(),default=0),
              gs_max_sgl_degree=max(audit["gs_degrees"].values(),default=0))
    return pm


def save_run_manifest(folder, db, purpose, checkpoint=None, *, device=None):
    import torch
    root=Path(__file__).resolve().parents[1]
    files=["train_tvg.py","eval_tvg.py","heuristic.py","config/config.py",
           "config_data_loader.py","data/loader_adapter.py","data/position_store.py",
           "data/state.py","topo/constrained_decoder.py","topo/bmatch.py",
           "topo/graph_utils.py","topo/intra_backbone.py","rl/replay.py","models/edge_q.py",
           "utils/revision_audit.py"]
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    record={"purpose":purpose,"status":"started","config":asdict(cfg),
            "data":db.source_manifest,"python":sys.version,"platform":platform.platform(),
            "torch":torch.__version__,"cuda":torch.version.cuda,
            "device":device_name,
            "sources":{name:sha256_file(root/name) for name in files},
            "visibility_sha256":sha256_file(cfg.ACCESS_MATRIX_NPY),
            "metrics":"all unordered node pairs; independent min-hop/min-delay; raw disconnected metrics inf; finite reward penalties",
            "cold_start":"initial establishments reported separately; switching cost zero at local t=0"}
    record["topology_format"] = "version 2: each edges_t snapshot contains ALL selected edges, including the currently visible skeleton"
    visibility_manifest=Path(cfg.ACCESS_MATRIX_NPY).with_suffix(".manifest.json")
    if visibility_manifest.is_file():
        record["visibility_generation_manifest"]={"path":str(visibility_manifest.resolve()),
                                                   "sha256":sha256_file(visibility_manifest)}
    if checkpoint is not None:
        record["checkpoint"]={"path":str(Path(checkpoint).resolve()),"sha256":sha256_file(checkpoint)}
    path=Path(folder)/"revision_manifest.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    cfg._ACTIVE_REVISION_MANIFEST = str(path.resolve())
    # Preserve failed runs even when launched as independent child processes.
    if not getattr(sys.excepthook, "_revision_hook", False):
        previous = sys.excepthook
        def hook(kind, error, traceback):
            record_run_failure(error)
            previous(kind,error,traceback)
        hook._revision_hook = True
        sys.excepthook = hook
    return path


def finish_run_manifest(path, status="complete", **details):
    path=Path(path)
    record=json.loads(path.read_text(encoding="utf-8"))
    record.update(status=status,**details)
    path.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")


def record_run_failure(error):
    path=getattr(cfg,"_ACTIVE_REVISION_MANIFEST",None)
    if path and Path(path).is_file():
        finish_run_manifest(path,status="failed",failure_type=type(error).__name__,
                            failure_reason=str(error),
                            decoder_status=getattr(error,"status",None),
                            failure_audit=getattr(error,"audit",None))


def append_step_audit(folder, db, state, edges, epoch=None):
    audit=state_audit(edges,state)
    if not audit["feasible"]:
        from topo.constrained_decoder import DecodeFailure
        raise DecodeFailure("INVALID_OUTPUT","Selected action failed independent audit",audit)
    row={"t_abs":db.to_absolute(state.t),"t_local":state.t,"epoch":epoch,
         "edges":len(edges),"core_edges":len(state.E_core),"audit":audit,
         "metrics":metric_record(db,audit,state.t)}
    def clean(value):
        if isinstance(value,float) and not math.isfinite(value):return None
        if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [clean(x) for x in value]
        return value
    with (Path(folder)/"constraint_steps.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(clean(row),ensure_ascii=False,allow_nan=False)+"\n")
    return audit
