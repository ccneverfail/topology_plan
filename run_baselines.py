"""Evaluate a reference DelayGreedy or GRASP configuration."""
import argparse
from pathlib import Path

from config.config import cfg
from heuristic import run_all_methods
from scenario_selection import load_scenario
from topo.grasp_local_search import DEFAULT_GRASP_PARAMETERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["delay_greedy", "grasp_multistart"])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scenario", choices=["s0", "s1", "s2", "s3", "s4"], default="s0")
    parser.add_argument("--stage", choices=["validation", "test"], default="test")
    parser.add_argument("--grasp-budget", choices=["k10e8", "k1"], default="k10e8")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out already exists")
    cfg.FILL_OPTIONAL_TO_CAPACITY = True
    cfg.HEURISTIC_GRASP_PERTURB_FIRST = True
    for name, value in DEFAULT_GRASP_PARAMETERS.items():
        setattr(cfg, name, value)
    if args.grasp_budget == "k1":
        cfg.HEURISTIC_GRASP_RESTARTS = 1
        cfg.HEURISTIC_GRASP_LOCAL_SEARCH = False
    if args.stage == "validation" and args.scenario != "s0":
        parser.error("validation is defined for s0")
    start, end = (180, 300) if args.stage == "validation" else (360, 600)
    run_all_methods([args.method], use_lookahead=False, window_w=0,
                    out_dir=str(args.out), seed=args.seed, t_begin=start, t_end=end,
                    flat_output=True, scenario=load_scenario(args.scenario),
                    include_robustness=args.scenario == "s0")


if __name__ == "__main__":
    main()
