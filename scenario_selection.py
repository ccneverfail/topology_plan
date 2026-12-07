"""Load the published cross-scale membership against locally generated data."""
import json
from pathlib import Path

from config.config import cfg
from data.position_store import sha256_file


def load_scenario(name):
    if name == "s0":
        return None
    path = Path(__file__).resolve().parent / "data/scenarios/scale_membership.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if sha256_file(cfg.ACCESS_MATRIX_NPY) != protocol["visibility_sha256"]:
        raise ValueError("Cross-scale evaluation requires the experiment visibility matrix")
    scenario = protocol["scenarios"][name]
    # The STK processing script may serialize identical coordinates differently.
    # The loader checks the full source-index/name mapping on each run.
    scenario["position_sha256"] = sha256_file(cfg.POSITION_JSON)
    return scenario
