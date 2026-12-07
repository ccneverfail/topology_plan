"""Evaluate a selected checkpoint on a full or reduced network scenario."""
import argparse
from pathlib import Path

from eval_tvg import eval_model
from scenario_selection import load_scenario


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stage", choices=["validation", "test"], required=True)
    parser.add_argument("--scenario", choices=["s0", "s1", "s2", "s3", "s4"], default="s0")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out already exists")
    if args.stage == "validation" and args.scenario != "s0":
        parser.error("select checkpoints on s0 validation before cross-scale test")
    start, end = (180, 300) if args.stage == "validation" else (360, 600)
    eval_model(str(args.checkpoint.parent), args.checkpoint.name, t_begin=start,
               t_end=end, use_lookahead=False, use_ckpt_params=True, seed=args.seed,
               scenario=load_scenario(args.scenario), out_dir_override=str(args.out),
               include_robustness=args.scenario == "s0")


if __name__ == "__main__":
    main()
