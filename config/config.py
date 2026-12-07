
# -*- coding: utf-8 -*-
"""
集中放置所有常量/超参数，其他模块只 from config import cfg
"""
# config/config.py
from dataclasses import dataclass, field
from typing import Optional,List

@dataclass
class Config:
    # ===== 设备 / 随机性 =====
    USE_AUTO_DEVICE: bool = True
    AMP: bool = True                 #Automatic Mixed Precision（自动混合精度）
    ALLOW_TF32: bool = True          # Allow TF32 on Ampere+ GPUs for faster matmul/conv kernels.
    CUDNN_BENCHMARK: bool = False    # Enable cuDNN autotune for fixed input shapes.
    EMPTY_CACHE_EVERY: int = 0       # Call torch.cuda.empty_cache() every N steps (0 disables).
    SEED: int = 42

    USE_NUM_WORKERS: bool = False
    NUM_WORKERS: int = 10  # 多进程 rollout 的 worker 个数

    # ===== 训练范围 / 轮次 =====
    DATA_T_START: int = 0            # 用第 0 分钟开始

    DATA_T_END: Optional[int] = 120  # Absolute exclusive endpoint: train on [0,120).
    EPOCHS: int = 35                 # Independent runs each repeat this training interval.
    NUM_STEPS: int = 100000           # 全局步数上限，设大些，由上面共同限制

    # ===== DQN / 采样 =====
    BATCH_SIZE: int = 16              # 16
    REPLAY_CAPACITY: Optional[int] = None  # Replay buffer capacity; None means auto-infer from training horizon.
    # REPLAY_CAPACITY: Optional[int] = 4_096  # Replay buffer capacity; None means auto-infer from training horizon.

    N_STEP: int = 1   # N_STEP=1 多步回报DQN
    USE_DOUBLE_LEARNING: bool = True  # True=Double DQN target, False=vanilla DQN target

    GAMMA: float = 0.96
    HIDDEN_DIM: int = 128
    USE_GNN_Q: bool = True
    Q_MODEL: str = "light_gnn"      # "mlp" | "attn" | "light_gnn" | "pyg_transformer" | "attn_gnn"
    GNN_NUM_LAYERS: int = 2
    GNN_NUM_HEADS: int = 4
    GNN_DROPOUT: float = 0.1
    ATTN_GNN_NUM_HEADS: int = 4
    ATTN_GNN_DROPOUT: float = 0.1
    ATTN_GNN_ATTN_MAX_CANDS: int = 0  # <=0 is full attention
    TVG_USE_RECURSIVE_MEM: bool = False   # enable GRU-based recursive temporal memory in train_tvg.py
    TVG_USE_HETERO_EDGES: bool = False     # only for pyg_transformer: True=typed relations, False=homogeneous input
    TVG_DECAY_TAU: float = 1.0            # Exponential decay factor for temporal weighting in TVG aggregation.
    TVG_INCLUDE_HIST_CAND: bool = False   # Include historical candidate edges when building TVG candidates.
    TVG_MAX_SPATIAL_EDGES: int = 0        # Max spatial edges per step (0 means no limit).
    TVG_WINDOW: int = 3                   # Temporal history window size used by TVG state construction.
    # train_tvg train_step execution mode:
    # False => original per-sample sequential path
    # True  => batched-forward path (keeps matcher on CPU, batches model forward on GPU)
    TRAIN_STEP_BATCHED_FORWARD: bool = True
    TRAIN_FORWARD_MICROBATCH: int = 2  # Accumulate gradients; statistical BATCH_SIZE is unchanged.
    # If batched-forward path fails at runtime, automatically fallback to sequential path.
    TRAIN_STEP_BATCHED_FALLBACK: bool = False  # Record failures; do not silently change the training path.


    # ===== 优化器 / 更新 =====
    LR: float = 5e-5                 # 降低学习率以稳定训练
    WEIGHT_DECAY: float = 1e-5       # 略微降低正则化
    GRAD_CLIP_NORM: float = 1.0      # Max gradient norm for clipping; <=0 disables clipping.
    UPDATE_EVERY: int = 1            # 每步都可更新（由经验池门槛把关）
    WARMUP_STEPS: int = 32          # 调整为 BATCH_SIZE*(N_STEP+1)=16，取 32 更稳妥
    TARGET_TAU: float = 0.01         # 目标网络软更新系数

    # ===== ε-greedy 探索 =====
    EPS_START: float = 1.0
    EPS_END: float = 0.01
    EPS_DECAY_STEPS: int = 1000      # 约训练全过程缓慢降温；更长训练可调到 5000+

    # ===== 滑窗前瞻（动作层重排序） =====
    USE_LOOKAHEAD: bool = False      # 动作前瞻，以下降计算和显存
    WINDOW_W: int = 1
    NUM_CANDIDATES: int = 2          # 目前用“q/keep”两种候选，保留参数以备扩展
    MAX_REPAIR_STEPS: int = 256      # b-matching 连通性修复最大步数（train_tvg.py / heuristic.py 共用）

    # ===== 搴︾害鏉燂紙鎸夋槦搴у疄闄呭彲鏀癸級锛坱rain_window_gs.py锛?鍥為€€浣跨敤=====
    MAX_LINK: int = 5
    MAX_DEG_LEO: int = 5
    MAX_DEG_MEO: int = 6
    MAX_DEG_GEO: int = 8
    MAX_DEG_GS: int = 3              # Legacy total degree; typed SGL budget is below.

    #  ===== 星间星地度约束分开算 （train_window_gs_isl.py）=====
    #  星间度约束，ISL
    MAX_DEG_ISL_LEO: int = 5
    MAX_DEG_ISL_MEO: int = 6
    MAX_DEG_ISL_GEO: int = 8
    MAX_DEG_ISL_GS: int = 0  # GS 没有 ISL（可置 0）

    #  星地度约束，SGL 在 卫星端占用 GSL 预算
    MAX_DEG_SGL_LEO: int = 3
    MAX_DEG_SGL_MEO: int = 3
    MAX_DEG_SGL_GEO: int = 3
    #  星地度约束，SGL 在 GS 端受限
    MAX_DEG_SGL_GS: int = 3  # 每个地面站最多并发 SGL 条数
    # Aggregate number of GS links to each satellite layer, across ALL GSs.
    REQ_SGL_LEO: int = 1
    REQ_SGL_MEO: int = 1
    REQ_SGL_GEO: int = 1
    USE_FIXED_BACKBONE: bool = True
    HARD_RETAIN: bool = False
    REQUIRE_GEO_MEO: bool = True
    OPTIONAL_SCORE_THRESHOLD: float = 0.0  # Pilot value; select final nonnegative value on validation only.
    FILL_OPTIONAL_TO_CAPACITY: bool = False  # Legacy fill-rule ablation only; main policy rejects negative optional scores.
    USE_PREVIOUS_TOPOLOGY_FEATURES: bool = True
    USE_REMAINING_VISIBILITY_FEATURE: bool = True
    MAX_VALID_LINK_DISTANCE_M: float = 100_000_000.0  # Fixed geometric bound for unreachable-pair reward penalties.


    # ===== 边特征（train_tvg.py） =====
    # EDGE_LAYER_ONEHOT=False:
    # [inv_delay, rem_vis, conn_gain, is_new, layer_u_enc, layer_v_enc]  -> 6 dims
    # EDGE_LAYER_ONEHOT=True:
    # [inv_delay, rem_vis, conn_gain, is_new, onehot(layer_u,4), onehot(layer_v,4)] -> 12 dims
    EDGE_FEAT_NORM: bool = True           # Enable fixed-rule normalization for numeric edge features.
    EDGE_INV_DELAY_CAP: float = 1000.0    # Clip cap for inv_delay before log1p normalization.
    EDGE_REM_VIS_CAP_MIN: float = 60.0    # Visibility cap (minutes) for rem_vis linear normalization.60 分钟及以上都当成 1.0
    EDGE_CONN_GAIN_SCALE: float = 2.0     # Scale factor in tanh(conn_gain / scale).
    EDGE_LAYER_ONEHOT: bool = True
    # 每维边特征的固定权重（与 edge_features 输出维度对应）
    USE_EDGE_FEAT_W: bool = True # 开关
    EDGE_FEAT_W: List[float] = field(
        # default_factory=lambda: [1.0,    ## inv_delay，时延倒数，距离越短，时延越小，打分越高。
        #                          1.0,    # rem_vis,剩余可见时长（分钟数
        #                          10.0,    # conn_gain, 结构性增益
        #                          0.02,    # is_new,切换惩罚
        #                          1.0,   # layer_u_enc：u的层编码（0、1、2、3）
        #                          1.0    # layer_v_enc：v的层编码（0、1、2、3）
        default_factory=lambda: [1.0,    ## inv_delay
                                 1.0,    # rem_vis
                                 1.0,   # conn_gain
                                 1.0,   # is_new
                                 1.0, 1.0, 1.0, 1.0,  # layer_u one-hot (LEO/MEO/GEO/GS)
                                 1.0, 1.0, 1.0, 1.0   # layer_v one-hot (LEO/MEO/GEO/GS)
                                 ])

    # ===== Heuristic baselines（heuristic.py） =====
    # stability_greedy 的固定评分权重；数值特征的归一化复用 EDGE_FEAT_NORM 及其 cap/scale 参数。
    HEURISTIC_W_INV_DELAY: float = 0.45
    HEURISTIC_W_REM_VIS: float = 0.20
    HEURISTIC_W_CONN_GAIN: float = 0.20
    HEURISTIC_W_KEEP: float = 0.35
    HEURISTIC_MATCHING_BOOST: float = 5.0
    HEURISTIC_2OPT_MAX_SWAPS: int = 80
    HEURISTIC_2OPT_BOOST: float = 4.0
    HEURISTIC_GRASP_RESTARTS: int = 10
    HEURISTIC_GRASP_JITTER: float = 0.25
    HEURISTIC_GRASP_KEEP_BONUS: float = 0.08
    HEURISTIC_GRASP_PERTURB_FIRST: bool = False  # True reproduces the original all-perturbed restarts.
    EVAL_NUM_ANCHORS: int = 80
    ROBUSTNESS_STEPS: int = 120



    # ===== 连接增益（conn_gain_A）权重，见 topo/conn_gain.py =====
    CG_B1: float = 1.0               # 逆度项 invdeg 系数：1.0  # 偏好把低度/边缘节点拉进主网，提升连通、降直径。
    CG_B2: float = 0.6               # 跨分量连接收益 cross_comp 系数： 0.6   # 若 i,j 属于不同分量，连上会立刻合并两块图，给大额奖励
    CG_B3: float = 0.3               # 跨层指示 cross_layer 系数: 0.3 #
    CG_B4: float = 0.2               # 跨轨道面指示 cross_plane 系数: 0.2
    CG_EPS: float = 1e-6

    # ===== 奖励权重（可按目标微调） =====
    R_A1_CONN: float = 2000.0           # 连通性 2.0
    R_A2_DELAY: float = 1000.0          # 时延惩罚 1.0
    R_A3_HOP: float = 0.3            # 跳数惩罚 0.3
    R_A4_SWITCH: float = 0.08         # 切换惩罚（配合前瞻能明显降切换） 0.8

    # ===== 日志 / 保存 =====
    LOG_DIR: str = "./runs_gnn_batch"
    FLUSH_EVERY_STEPS: int = 100     #多少个 step 就把日志文件强制写盘一次（flush+fsync）。值越小，崩溃时丢数据越少，但磁盘 I/O 越频繁。
    SAVE_EVERY_STEPS: int = 10000    #多少个 step 保存一次模型 checkpoint（文件名类似 edge_q_step2000.pt）
    RUN_NAME: Optional[str] = None  #设为 None：自动用时间戳（如 20250819_153012）

    # ===== 存checkpoint（训练快照） 的开关与频率 =====
    SAVE_EVERY_EPOCH: bool = True  # 是否在每个 epoch 末保存
    EPOCH_SAVE_INTERVAL: int = 5  # 每隔多少个 epoch 存一次cheakpoints，方便断点续训（1=每个 epoch 都存）

    # ===== 每步拓扑落盘（NDJSON） =====
    # TODO:eval时保存拓扑用
    SAVE_TOPOLOGY: bool = True
    TOPOLOGY_FILENAME: str = "topology_steps.ndjson"
    TOPOLOGY_FLUSH_EVERY: int = 1

    # ========== 数据路径（使用现有 data_loader） ==========
    ACCESS_MATRIX_NPY: str = "./data/vis_matrix_all_1.npy"  # Author-confirmed matrix after removing the three duplicate/seed satellites.
    POSITION_JSON: str = "./data/sat_position_data_v2.json"
    POSITION_CACHE_DIR: str = "./data/cache/positions"
    DATA_CACHE_FRAMES: int = 4
    REM_VIS_HORIZON: int = 60  # Prediction frames, including the current frame.
    VALID_T_START: int = 180
    VALID_T_END: int = 300
    TEST_T_START: int = 360
    TEST_T_END: int = 600
    # Optional scaled-scenario file (.npz) generated by make_scaled_scenarios.py.
    # Empty string means disabled and keeps original behavior unchanged.
    SCALED_SCENARIO_NPZ: str = ""
    # Time-indexed caches used in state reconstruction (train_tvg.py).
    TVG_CACHE_VISIBLE_PAIRS: bool = True
    TVG_CACHE_INTERLAYER_CANDS: bool = True


    # ========== 更换train_step的loss ==========
    # --- GL loss ---
    GL_USE: bool = False  # 打开/关闭 GL
    GL_ALPHA: float = 1.2  # 形状参数 α，1.2~2 常用；2 接近 MSE
    GL_BETA_MODE: str = "median"  # "fixed" | "median" | "ema"
    GL_BETA_FIXED: float = 1.0  # 当 GL_BETA_MODE="fixed" 时使用
    GL_BETA_SCALE: float = 2.0  # beta ≈ scale * median(|δ|)
    GL_BETA_EPS: float = 1e-6  # 数值稳定项
    GL_BETA_EMA: float = 0.0  # 若 "ema"，初始化 beta 的 EMA 值（0 表示未启用）
    GL_BETA_EMA_DECAY: float = 0.95


cfg = Config()
