#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run module ablations for train_tvg.py.

The script launches each ablation in a fresh Python process, applies cfg
overrides before calling train_tvg.main(), and stores stdout/stderr plus the
exact override file under each run directory.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict, Iterable, List, Tuple


DEFAULT_LOG_DIR = "./runs_tvg_ablation"


BASE_OVERRIDES: Dict[str, Any] = {
    # Full TVG baseline. Keep this as the reference row for ablation tables.
    "USE_GNN_Q": True,
    "Q_MODEL": "light_gnn",
    "TVG_WINDOW": 3,
    "TVG_USE_RECURSIVE_MEM": False,
    "TVG_INCLUDE_HIST_CAND": False,
    "USE_DOUBLE_LEARNING": True,
    "GL_USE": False,
    "EDGE_FEAT_NORM": True,
    "USE_EDGE_FEAT_W": True,
    "USE_LOOKAHEAD": False,
    "USE_FIXED_BACKBONE": True,
    "HARD_RETAIN": False,
    "REQUIRE_GEO_MEO": True,
    "FILL_OPTIONAL_TO_CAPACITY": False,
    "USE_PREVIOUS_TOPOLOGY_FEATURES": True,
    "USE_REMAINING_VISIBILITY_FEATURE": True,
}


ABLATIONS: Dict[str, Dict[str, Any]] = {
    "full": {},
    "no_fixed_backbone": {"USE_FIXED_BACKBONE": False},
    "hard_retention": {"HARD_RETAIN": True},
    "no_geo_meo_requirement": {"REQUIRE_GEO_MEO": False},
    "no_prev_topology": {"USE_PREVIOUS_TOPOLOGY_FEATURES": False},
    "no_rem_visibility": {"USE_REMAINING_VISIBILITY_FEATURE": False},
    "fill_capacity": {"FILL_OPTIONAL_TO_CAPACITY": True},
    "no_switch_reward": {"R_A4_SWITCH": 0.0},
    # Remove explicit temporal super-graph history. This is the cleanest TVG
    # ablation: current snapshot only, same Q network and training settings.
    "no_temporal": {
        "TVG_WINDOW": 1,
        "TVG_USE_RECURSIVE_MEM": False,
        "TVG_INCLUDE_HIST_CAND": False,
    },
    # Replace explicit temporal edges with the model's recursive GRU memory.
    "recursive_mem": {
        "TVG_USE_RECURSIVE_MEM": True,
        "TRAIN_STEP_BATCHED_FORWARD": False,
    },
    # Remove graph message passing and score candidates using edge features only.
    "mlp_no_gnn": {
        "USE_GNN_Q": False,
        "Q_MODEL": "mlp",
    },
    # Keep non-graph candidate context attention, but remove node/edge graph
    # propagation. This separates context pooling from GNN propagation.
    "attn_no_gnn": {
        "USE_GNN_Q": True,
        "Q_MODEL": "attn",
    },
    # DQN target ablation.
    "no_double": {
        "USE_DOUBLE_LEARNING": False,
    },
    # Robust-loss ablation: fall back to Huber TD loss in train_tvg.train_step.
    "huber_loss": {
        "GL_USE": False,
    },
    # Remove hand-tuned edge feature weights.
    "no_edge_weight": {
        "USE_EDGE_FEAT_W": False,
    },
    # Remove fixed feature normalization. Useful, but can be less stable.
    "no_edge_norm": {
        "EDGE_FEAT_NORM": False,
    },
    # Remove conn_gain from the candidate edge feature by zeroing all its terms.
    "no_conn_gain_feature": {
        "CG_B1": 0.0,
        "CG_B2": 0.0,
        "CG_B3": 0.0,
        "CG_B4": 0.0,
    },
    # Action-level lookahead is expensive, so keep it as an explicit variant.
    "with_lookahead": {
        "USE_LOOKAHEAD": True,
        "WINDOW_W": 1,
    },
}


SMOKE_OVERRIDES: Dict[str, Any] = {
    "EPOCHS": 1,
    "DATA_T_START": 0,
    "DATA_T_END": 10,
    "NUM_STEPS": 20,
    "BATCH_SIZE": 2,
    "WARMUP_STEPS": 4,
    "REPLAY_CAPACITY": 128,
    "SAVE_EVERY_EPOCH": False,
    "SAVE_EVERY_STEPS": 100000,
    "EMPTY_CACHE_EVERY": 0,
}


def _json_default(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
    except Exception:
        pass
    return str(value)


def parse_value(raw: str) -> Any:
    text = raw.strip()
    lower = text.lower()
    if lower in {"true", "false"}:
        return lower == "true"
    if lower in {"none", "null"}:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return raw


def parse_set_items(items: Iterable[str]) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"empty cfg key in --set {item!r}")
        overrides[key] = parse_value(raw_value)
    return overrides


def split_csv(text: str) -> List[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def make_overrides(
    variant: str,
    seed: int,
    run_name: str,
    log_dir: str,
    extra: Dict[str, Any],
    smoke: bool,
) -> Dict[str, Any]:
    if variant not in ABLATIONS:
        allowed = ", ".join(ABLATIONS)
        raise KeyError(f"Unknown ablation {variant!r}. Available: {allowed}")

    overrides = copy.deepcopy(BASE_OVERRIDES)
    overrides.update(copy.deepcopy(ABLATIONS[variant]))
    overrides.update(
        {
            "SEED": int(seed),
            "LOG_DIR": log_dir,
            "RUN_NAME": run_name,
        }
    )
    if smoke:
        overrides.update(SMOKE_OVERRIDES)
    overrides.update(extra)
    return overrides


def apply_overrides(overrides: Dict[str, Any]) -> None:
    from config.config import cfg

    for key, value in overrides.items():
        if not hasattr(cfg, key):
            print(f"[WARN] cfg has no attribute {key!r}; adding it dynamically.")
        setattr(cfg, key, value)


def run_child(overrides_path: str) -> None:
    with open(overrides_path, "r", encoding="utf-8") as f:
        overrides = json.load(f)

    apply_overrides(overrides)

    import train_tvg

    train_tvg.main()


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)
        f.write("\n")


def run_one(
    script_path: str,
    variant: str,
    seed: int,
    run_name: str,
    log_dir: str,
    extra: Dict[str, Any],
    smoke: bool,
    dry_run: bool,
) -> Tuple[str, int]:
    run_dir = os.path.join(log_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    overrides = make_overrides(
        variant=variant,
        seed=seed,
        run_name=run_name,
        log_dir=log_dir,
        extra=extra,
        smoke=smoke,
    )
    overrides_path = os.path.join(run_dir, "ablation_overrides.json")
    write_json(overrides_path, overrides)

    if dry_run:
        print(f"[DRY] {run_name}: {json.dumps(overrides, ensure_ascii=False, default=_json_default)}")
        return run_name, 0

    console_path = os.path.join(run_dir, "console.log")
    cmd = [sys.executable, script_path, "--child", "--overrides", overrides_path]
    print(f"[RUN] {run_name}")
    print(f"      overrides: {overrides_path}")
    print(f"      console  : {console_path}")

    with open(console_path, "w", encoding="utf-8", buffering=1) as console:
        console.write("[command] " + " ".join(cmd) + "\n")
        console.flush()
        proc = subprocess.run(
            cmd,
            stdout=console,
            stderr=subprocess.STDOUT,
            cwd=os.path.dirname(os.path.abspath(script_path)) or None,
            text=True,
        )

    print(f"[DONE] {run_name} exit_code={proc.returncode}")
    return run_name, int(proc.returncode)


def build_plan(args: argparse.Namespace) -> List[Tuple[str, int, str]]:
    variants = split_csv(args.variants)
    seeds = [int(x) for x in split_csv(args.seeds)]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = args.prefix or f"tvg_ablation_{timestamp}"

    plan: List[Tuple[str, int, str]] = []
    for variant in variants:
        if variant not in ABLATIONS:
            allowed = ", ".join(ABLATIONS)
            raise KeyError(f"Unknown ablation {variant!r}. Available: {allowed}")
        for seed in seeds:
            run_name = f"{prefix}_{variant}_s{seed}"
            plan.append((variant, seed, run_name))
    return plan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run train_tvg.py ablation variants.")
    parser.add_argument(
        "--variants",
        default="full,no_temporal,no_prev_topology,no_rem_visibility,no_fixed_backbone,hard_retention,no_geo_meo_requirement,fill_capacity,no_switch_reward",
        help="Comma-separated variants. Use --list to show all.",
    )
    parser.add_argument("--seeds", default="42", help="Comma-separated random seeds.")
    parser.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    parser.add_argument("--prefix", default="", help="Run-name prefix. Default uses timestamp.")
    parser.add_argument(
        "--set",
        dest="set_items",
        action="append",
        default=[],
        help="Extra cfg override, e.g. --set EPOCHS=5 --set DATA_T_END=60",
    )
    parser.add_argument("--smoke", action="store_true", help="Very short run for pipeline testing.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned overrides without training.")
    parser.add_argument("--list", action="store_true", help="List available ablation variants.")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--overrides", default="", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.list:
        print("Available ablations:")
        for name, overrides in ABLATIONS.items():
            print(f"  {name}: {json.dumps(overrides, ensure_ascii=False, default=_json_default)}")
        return 0

    if args.child:
        if not args.overrides:
            raise SystemExit("--child requires --overrides")
        run_child(args.overrides)
        return 0

    extra = parse_set_items(args.set_items)
    script_path = os.path.abspath(__file__)
    log_dir = os.path.normpath(args.log_dir)
    os.makedirs(log_dir, exist_ok=True)

    plan = build_plan(args)
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": script_path,
        "log_dir": log_dir,
        "variants": [v for v, _, _ in plan],
        "seeds": [s for _, s, _ in plan],
        "base_overrides": BASE_OVERRIDES,
        "extra_overrides": extra,
        "smoke": bool(args.smoke),
        "dry_run": bool(args.dry_run),
        "runs": [{"variant": v, "seed": s, "run_name": r} for v, s, r in plan],
    }
    manifest_path = os.path.join(log_dir, "ablation_manifest.json")
    write_json(manifest_path, manifest)
    print(f"[PLAN] {len(plan)} runs, manifest={manifest_path}")

    results: List[Tuple[str, int]] = []
    for variant, seed, run_name in plan:
        results.append(
            run_one(
                script_path=script_path,
                variant=variant,
                seed=seed,
                run_name=run_name,
                log_dir=log_dir,
                extra=extra,
                smoke=bool(args.smoke),
                dry_run=bool(args.dry_run),
            )
        )

    failed = [(name, code) for name, code in results if code != 0]
    if failed:
        print("[FAILURES]")
        for name, code in failed:
            print(f"  {name}: exit_code={code}")
        return 1
    print("[ALL DONE]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
