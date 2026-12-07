# Dynamic Topology Planning in Multi-Layered Satellite Networks

This project implements dynamic topology planning in multi-layered satellite networks. It includes STK access export, visibility matrix construction, candidate and fixed-backbone construction, learned scorers, constrained topology decoding, training, and evaluation.

[Download the topology planning demo (MP4, 24 MB)](media/topology-planning-demo.mp4?raw=true)

## Simulation inputs

The experiment uses STK 12.2.0 with an analysis interval of 22–23 May 2025 UTCG, starting and ending at midnight. The initial orbital elements are specified at 2 December 2024 00:00:00 UTCG. All satellites use the J4 Perturbation propagator, osculating classical elements in ICRF, a 60-s ephemeris step, zero eccentricity and zero argument of perigee.

| Layer | Planes | Slots per plane | Semimajor axis (km) | Inclination (deg) | Walker F |
| --- | ---: | ---: | ---: | ---: | ---: |
| LEO | 23 | 30 | 7128.14 | 53 | 1 |
| MEO | 3 | 8 | 21678.14 | 56 | 1 |
| GEO | 1 | 6 | 42464.14 | 0 | 0 |

For zero-based plane and slot indices p and s, RAAN is 360 p/P degrees and true anomaly is (360 s/S + 360 Fp/(PS)) modulo 360 degrees. Ground-station coordinates and the 20-degree minimum elevation are in `config_data_loader.py`. The ground stations have zero ellipsoidal height. Satellite access uses STK line of sight. Facility access additionally uses the elevation constraint saved in the scenario.

Provide a saved STK scenario (`.sc` and its referenced objects) to export positions and intervals, or start from existing STK JSON exports. The STK scenario, generated datasets and model weights are external inputs to this code.

Run on Windows with STK 12 and `comtypes` installed:

```sh
python stk_visibility.py --scenario path/to/TestSAGIN.sc --stk-objects-dll "path/to/AgSTKObjects.dll" --out data
```

`--kinds` selects positions, LEO–LEO, MEO–MEO, MEO–LEO, GEO–MEO/LEO (`GEO-ALL`), or GS–satellite (`GS-ALL`). The exporter uses Earth-fixed Cartesian coordinates in km at 60-s intervals. The minute-bin builder floors both access endpoints and includes both bins. It excludes the three seed objects named `LEO`, `MEO` and `GEO`; satellite names are ordered lexicographically, followed by sorted ground-station names. The result is a 1441 × 727 × 727 upper-triangular uint8 array.

```sh
python build_visibility.py --data data --out data/vis_matrix_all_1.npy
```

To analyze GEO–GEO visibility, run the exporter with `--kinds GEO-GEO`. It computes STK access for all 15 unordered pairs of the six GEO satellites and writes `data/access_data/access_geo_geo.json`. To merge those observed intervals into a separate matrix, run:

```sh
python build_visibility.py --data data --include-geo-geo --out data/vis_matrix_with_geo_geo.npy
```

The reference experiments use the original five access exports. The separate GEO-inclusive matrix is for additional analysis.

On the archived scenario, the exported positions matched all 720 satellite tracks in the experiment data, and the matrix rebuilt from the five archived access files matched the experiment matrix byte for byte. A separate STK export found 12 of 15 GEO pairs visible over the full analysis interval, including all six neighboring pairs of the cyclic GEO ordering.

To review the exported intervals, use the visibility analyzer. Its default output has one row per visible pair. Add `--windows` to export the start and end of every window for a Gantt chart.

```sh
python analyze_visibility.py --access data/access_data/access_geo_geo.json --out geo_visibility.csv
```

## Training and evaluation

Run commands from this directory. Install PyTorch for the target platform, then install the remaining dependencies. The reference training runs used Python 3.10.12 and PyTorch 2.8.0 with CUDA 12.8.

```sh
python -m pip install -r requirements.txt
python run_tvg_ablation.py --variants full --seeds 40,41,42,43,44,45,46,47,48,49 \
  --log-dir runs/edgegnn --prefix edgegnn --set Q_MODEL=light_gnn \
  --set EDGE_REM_VIS_CAP_MIN=60 --set FILL_OPTIONAL_TO_CAPACITY=true \
  --set DATA_T_START=0 --set DATA_T_END=120 --set EPOCHS=35 \
  --set BATCH_SIZE=16 --set TRAIN_FORWARD_MICROBATCH=2 \
  --set SAVE_EVERY_EPOCH=true --set EPOCH_SAVE_INTERVAL=1
```

Set `EDGE_REM_VIS_CAP_MIN=15` and change the output and prefix for EdgeGNN*. The other model values are `mlp`, `attn`, `attn_gnn` and `pyg_transformer`. Architectures are defined in `models/edge_q.py`; training defaults are in `config/config.py`. The 15- and 60-minute caps share the same visibility forecast. Candidate construction is in `data/loader_adapter.py`, and the visible fixed backbone and constrained decoder are implemented under `topo/`.

Evaluate epochs 32–35 on `[180,300)` for checkpoint selection. Evaluate the selected checkpoint once on `[360,600)` after selection. Example validation command:

```sh
python eval_tvg.py --dir runs/edgegnn/edgegnn_full_s40 \
  --name epoch_032_step3840.pt --q_model light_gnn --seed 40 \
  --t_begin 180 --t_end 300 --use_ckpt_params 1 --use_lookahead 0 \
  --out_dir runs/validation/s40_e32
```

Run deterministic DelayGreedy once and GRASP with ten independent search seeds:

```sh
python run_baselines.py delay_greedy --seed 40 --out runs/test/delay_greedy
for seed in 40 41 42 43 44 45 46 47 48 49; do
  python run_baselines.py grasp_multistart --seed "$seed" --out "runs/test/grasp_s$seed"
done
```

GRASP uses ten perturbed constructions, with local search enabled and up to eight neighbor evaluations per construction. Both baselines share the candidate set, degree budgets and access quotas.

## Cross-scale evaluation

Use the checkpoint selected on s0 validation without retraining. The saved satellite memberships in `data/scenarios/scale_membership.json` define the 469-, 307-, 217-, and 145-node scenarios s1–s4. The evaluator preserves the original position and visibility indices and builds the candidates and backbone for the selected scenario.

```sh
python run_evaluation.py --stage test --scenario s4 --seed 40 \
  --checkpoint path/to/validation_selected_checkpoint.pt --out runs/test/s4_edgegnn_s40
python run_baselines.py grasp_multistart --scenario s4 --grasp-budget k10e8 \
  --seed 40 --out runs/test/s4_grasp_k10e8_s40
python run_baselines.py grasp_multistart --scenario s4 --grasp-budget k1 \
  --seed 40 --out runs/test/s4_grasp_k1_s40
```

The same evaluation command accepts each baseline architecture and both EdgeGNN caps through their checkpoints. For s0 checkpoint validation, use `--stage validation --scenario s0` and repeat over the seed and epoch grid. Each invocation writes its per-step metrics and run manifest to the indicated output directory.
