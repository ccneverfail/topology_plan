# edge_q.py
# -*- coding: utf-8 -*-
"""
Dueling DQN 和 普通DQN 的边级 Q 网络：
- 输入：每条候选边的特征 x_e（如 [1/delay, rem_vis, conn_gain, is_new, layer_u, layer_v]）
- 输出：每条边的 Q 值
"""
import math, torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import TransformerConv
except Exception:
    TransformerConv = None
    print("TransformerConv = None")


class GraphMessageLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.edge_encoder = nn.Sequential(
            nn.Linear(3, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.upd_mlp = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        if h.numel() == 0 or edge_index.numel() == 0:
            return h

        src = edge_index[0]
        dst = edge_index[1]

        e = self.edge_encoder(edge_attr)
        msg_in = torch.cat([h[src], h[dst], e], dim=-1)
        msg = self.msg_mlp(msg_in)
        if msg.dtype != h.dtype:
            # Under AMP, message MLP may emit fp16 while h stays fp32 (e.g., with recursive memory).
            # index_add_ requires exact dtype match between destination and source.
            msg = msg.to(dtype=h.dtype)

        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)

        deg = torch.zeros(h.size(0), device=h.device, dtype=h.dtype)
        deg.index_add_(0, dst, torch.ones(dst.size(0), device=h.device, dtype=h.dtype))
        agg = agg / deg.clamp_min(1.0).unsqueeze(-1)

        upd = self.upd_mlp(torch.cat([h, agg], dim=-1))
        return h + upd


class TemporalRecursiveMemory(nn.Module):
    """
    Recursive temporal memory over historical node features.
    Input shape: [W, N, F], where W is temporal window and N is node count.
    """

    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.cell = nn.GRUCell(hidden_dim, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, hist_node_x: torch.Tensor) -> torch.Tensor:
        if hist_node_x.numel() == 0:
            return hist_node_x.new_zeros((0, 0))

        w, n, _ = hist_node_x.shape
        h = hist_node_x.new_zeros((n, self.cell.hidden_size))
        # Consume from oldest to newest to produce memory aligned with current time.
        for idx in range(w - 1, -1, -1):
            x = self.in_proj(hist_node_x[idx])
            h = self.cell(x, h)
        return self.out_norm(h)

class EdgeQNet(nn.Module):
    '''
    Dueling DQN
    '''
    def __init__(self, edge_dim:int, hidden:int=256):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.adv_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)   # per-edge advantage
        )
        self.val_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)   # global value（通过边表征的均值近似）
        )

    def forward(self, x_e:torch.Tensor):
        if x_e.numel()==0:
            return x_e
        h = self.edge_mlp(x_e)                # [E, H]
        ctx = h.mean(dim=0, keepdim=True)     # [1, H]
        V = self.val_head(ctx)                # [1,1]
        A = self.adv_head(h)                  # [E,1]
        Q = V + A - A.mean(dim=0, keepdim=True)
        return Q.squeeze(-1)                  # [E]


#---------------标准DQN---------------------------------

class EdgeDQNet(nn.Module):
    """
    普通 DQN 的边级 Q 网络：
    - 输入：每条候选边的特征 x_e（形状 [E, edge_dim]）
    - 输出：每条边对应的 Q 值（形状 [E]）
    """
    def __init__(self, edge_dim: int, hidden: int = 256):
        super().__init__()
        # 直接用一个 MLP 从 edge feature 映射到标量 Q(s, a=edge)
        self.q_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)  # 直接输出每条边的 Q 值
        )

    def forward(self, x_e: torch.Tensor):
        # x_e: [E, edge_dim]
        if x_e.numel() == 0:
            return x_e
        q = self.q_mlp(x_e)           # [E, 1]
        return q.squeeze(-1)          # [E]

#----------------残差DQN--------------------------------
class _ResBlock(nn.Module):
    def __init__(self, d, p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(d, d),
        )
    def forward(self, x): return x + self.net(x)

class EdgeQResMLP(nn.Module):
    '''
    在 MLP 里加 LayerNorm + 残差 + GELU，提升表达力与训练稳定性。
    '''
    def __init__(self, edge_dim:int, hidden:int=256, n_blocks:int=3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(edge_dim, hidden), nn.GELU())
        self.blocks = nn.Sequential(*[_ResBlock(hidden) for _ in range(n_blocks)])
        self.out = nn.Linear(hidden, 1)
    def forward(self, x_e:torch.Tensor):
        if x_e.numel()==0: return x_e
        h = self.inp(x_e)
        h = self.blocks(h)
        return self.out(h).squeeze(-1)


#---------------Noisy DQN---------------------------------
class NoisyLinear(nn.Module):
    def __init__(self, in_f, out_f, sigma_init=0.5):
        super().__init__()
        self.mu_w  = nn.Parameter(torch.empty(out_f, in_f))
        self.sigma_w = nn.Parameter(torch.full((out_f, in_f), sigma_init / math.sqrt(in_f)))
        self.mu_b  = nn.Parameter(torch.empty(out_f))
        self.sigma_b = nn.Parameter(torch.full((out_f,), sigma_init / math.sqrt(out_f)))
        self.register_buffer("eps_w", torch.zeros(out_f, in_f))
        self.register_buffer("eps_b", torch.zeros(out_f))
        self.reset_parameters()
    def reset_parameters(self):
        bound = 1 / math.sqrt(self.mu_w.size(1))
        nn.init.uniform_(self.mu_w, -bound, bound)
        nn.init.uniform_(self.mu_b, -bound, bound)
    def forward(self, x):
        self.eps_w.normal_(); self.eps_b.normal_()
        w = self.mu_w + self.sigma_w * self.eps_w
        b = self.mu_b + self.sigma_b * self.eps_b
        return x @ w.t() + b

class EdgeQNoisy(nn.Module):
    '''
    把 Linear 换成 NoisyLinear；损失不变，动作分数会带可学习噪声（训练时启用）。
    '''
    def __init__(self, edge_dim:int, hidden:int=256):
        super().__init__()
        self.net = nn.Sequential(
            NoisyLinear(edge_dim, hidden), nn.ReLU(),
            NoisyLinear(hidden, hidden), nn.ReLU(),
            NoisyLinear(hidden, 1),
        )
    def forward(self, x_e):
        if x_e.numel()==0: return x_e
        return self.net(x_e).squeeze(-1)


#---------------Attention DQN---------------------------------

class EdgeQAttnCtx(nn.Module):
    '''
    注意力上下文池化（替代 mean，更聪明的“全局上下文”）
    '''
    def __init__(self, edge_dim:int, hidden:int=256):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(edge_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.score = nn.Linear(hidden, 1)              # 注意力打分
        self.head  = nn.Sequential(
            nn.Linear(hidden*2, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )
    def forward(self, x_e:torch.Tensor):
        if x_e.numel()==0: return x_e
        h = self.enc(x_e)                               # [E,H]
        w = F.softmax(self.score(h).squeeze(-1), dim=0) # [E]
        ctx = (w.unsqueeze(-1) * h).sum(dim=0, keepdim=True)  # [1,H]
        h_cat = torch.cat([h, ctx.expand_as(h)], dim=-1)      # [E,2H]
        return self.head(h_cat).squeeze(-1)


class EdgeGNNQNet(nn.Module):
    """
    轻量级边评分 GNN:
    1) 先对节点特征编码
    2) 基于当前图状态做若干轮消息传递
    3) 用候选边两端节点表示 + 边特征预测 Q 值
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden: int = 256,
        num_layers: int = 2,
        use_recursive_mem: bool = False,
    ):
        super().__init__()
        self.use_recursive_mem = bool(use_recursive_mem)
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        if self.use_recursive_mem:
            self.temporal_mem = TemporalRecursiveMemory(node_dim, hidden)
            self.temporal_gate = nn.Sequential(
                nn.Linear(hidden * 2, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.Sigmoid(),
            )
        self.layers = nn.ModuleList([GraphMessageLayer(hidden) for _ in range(num_layers)])
        self.cand_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.q_head = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(
        self,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        cand_pairs: torch.Tensor,
        cand_edge_attr: torch.Tensor,
        hist_node_x: torch.Tensor = None,
    ):
        if cand_pairs.numel() == 0:
            return cand_edge_attr.new_zeros((0,))

        h = self.node_encoder(node_x)
        if self.use_recursive_mem and hist_node_x is not None and hist_node_x.numel() > 0:
            mem = self.temporal_mem(hist_node_x)
            if mem.size(0) == h.size(0):
                gate = self.temporal_gate(torch.cat([h, mem], dim=-1))
                h = h + gate * mem
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)

        u = cand_pairs[:, 0]
        v = cand_pairs[:, 1]
        hu = h[u]
        hv = h[v]
        ce = self.cand_encoder(cand_edge_attr)
        q_in = torch.cat([hu, hv, (hu - hv).abs(), ce], dim=-1)
        return self.q_head(q_in).squeeze(-1)


class EdgeAttnGNNQNet(nn.Module):
    """
    Hybrid edge-Q model:
    1) GraphMessageLayer stack encodes node context.
    2) Candidate-edge embeddings are built from (u, v, |u-v|, edge_feat).
    3) Candidate attention refines edge embeddings before Q-value prediction.

    For large candidate sets, attention keys/values are capped to keep complexity
    around O(C * K) instead of O(C^2), where C is candidate count and K is cap.
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden: int = 256,
        num_layers: int = 2,
        attn_heads: int = 4,
        attn_dropout: float = 0.1,
        attn_max_cands: int = 1024,
        use_recursive_mem: bool = False,
    ):
        super().__init__()
        attn_heads = max(1, int(attn_heads))
        if hidden % attn_heads != 0:
            raise ValueError(f"EdgeAttnGNNQNet requires hidden % attn_heads == 0, got hidden={hidden}, attn_heads={attn_heads}")
        self.use_recursive_mem = bool(use_recursive_mem)
        self.attn_max_cands = int(attn_max_cands)
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        if self.use_recursive_mem:
            self.temporal_mem = TemporalRecursiveMemory(node_dim, hidden)
            self.temporal_gate = nn.Sequential(
                nn.Linear(hidden * 2, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.Sigmoid(),
            )
        self.layers = nn.ModuleList([GraphMessageLayer(hidden) for _ in range(num_layers)])
        self.cand_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.pair_encoder = nn.Sequential(
            nn.Linear(hidden * 4, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.cand_select = nn.Linear(hidden, 1)
        self.cand_attn = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=attn_heads,
            dropout=float(attn_dropout),
            batch_first=True,
        )
        self.attn_drop = nn.Dropout(float(attn_dropout))
        self.attn_norm = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.GELU(),
            nn.Dropout(float(attn_dropout)),
            nn.Linear(hidden * 2, hidden),
        )
        self.ffn_norm = nn.LayerNorm(hidden)
        self.q_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def _candidate_attention(self, cand_h: torch.Tensor) -> torch.Tensor:
        if cand_h.numel() == 0:
            return cand_h

        num_cands = int(cand_h.size(0))
        max_cands = int(self.attn_max_cands)
        q = cand_h.unsqueeze(0)
        if max_cands <= 0 or num_cands <= max_cands:
            out, _ = self.cand_attn(q, q, q, need_weights=False)
            return out.squeeze(0)

        k = min(max_cands, num_cands)
        scores = self.cand_select(cand_h).squeeze(-1)
        top_idx = torch.topk(scores, k=k, sorted=False).indices
        kv = cand_h.index_select(0, top_idx).unsqueeze(0)
        out, _ = self.cand_attn(q, kv, kv, need_weights=False)
        return out.squeeze(0)

    def forward(
        self,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        cand_pairs: torch.Tensor,
        cand_edge_attr: torch.Tensor,
        hist_node_x: torch.Tensor = None,
    ):
        if cand_pairs.numel() == 0:
            return cand_edge_attr.new_zeros((0,))

        h = self.node_encoder(node_x)
        if self.use_recursive_mem and hist_node_x is not None and hist_node_x.numel() > 0:
            mem = self.temporal_mem(hist_node_x)
            if mem.size(0) == h.size(0):
                gate = self.temporal_gate(torch.cat([h, mem], dim=-1))
                h = h + gate * mem
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)

        u = cand_pairs[:, 0]
        v = cand_pairs[:, 1]
        hu = h[u]
        hv = h[v]
        ce = self.cand_encoder(cand_edge_attr)
        local_h = self.pair_encoder(torch.cat([hu, hv, (hu - hv).abs(), ce], dim=-1))

        attn_h = self._candidate_attention(local_h)
        cand_h = self.attn_norm(local_h + self.attn_drop(attn_h))
        cand_h = self.ffn_norm(cand_h + self.attn_drop(self.ffn(cand_h)))

        q_in = torch.cat([local_h, cand_h], dim=-1)
        return self.q_head(q_in).squeeze(-1)


class EdgePyGTransformerQNet(nn.Module):
    """
    PyG TransformerConv edge-Q network.
    Supports explicit typed relations (prev/core/sgl/inter_isl/temporal)
    when edge_index_dict is provided.
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        graph_edge_dim: int = 3,
        hidden: int = 256,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        use_recursive_mem: bool = False,
        relation_names: tuple = ("prev", "core", "sgl", "inter_isl", "temporal"),
    ):
        super().__init__()
        if TransformerConv is None:
            raise ImportError(
                "torch_geometric is required for EdgePyGTransformerQNet. "
                "Please install torch-geometric and its matching PyTorch extensions."
            )

        self.use_recursive_mem = bool(use_recursive_mem)
        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        if self.use_recursive_mem:
            self.temporal_mem = TemporalRecursiveMemory(node_dim, hidden)
            self.temporal_gate = nn.Sequential(
                nn.Linear(hidden * 2, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.Sigmoid(),
            )
        self.edge_encoder = nn.Sequential(
            nn.Linear(graph_edge_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.relation_names = tuple(relation_names)
        self.rel_layers = nn.ModuleDict({
            rel: nn.ModuleList()
            for rel in self.relation_names
        })
        for _ in range(num_layers):
            self.layers.append(
                TransformerConv(
                    in_channels=hidden,
                    out_channels=hidden // heads,
                    heads=heads,
                    dropout=dropout,
                    edge_dim=hidden,
                    beta=True,
                )
            )
            self.norms.append(nn.LayerNorm(hidden))
            for rel in self.relation_names:
                self.rel_layers[rel].append(
                    TransformerConv(
                        in_channels=hidden,
                        out_channels=hidden // heads,
                        heads=heads,
                        dropout=dropout,
                        edge_dim=None,
                        beta=True,
                    )
                )

        self.cand_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.q_head = nn.Sequential(
            nn.Linear(hidden * 5, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(
        self,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        cand_pairs: torch.Tensor,
        cand_edge_attr: torch.Tensor,
        hist_node_x: torch.Tensor = None,
        edge_index_dict: dict = None,
        edge_attr_dict: dict = None,
    ):
        if cand_pairs.numel() == 0:
            return cand_edge_attr.new_zeros((0,))

        h = self.node_encoder(node_x)
        if self.use_recursive_mem and hist_node_x is not None and hist_node_x.numel() > 0:
            mem = self.temporal_mem(hist_node_x)
            if mem.size(0) == h.size(0):
                gate = self.temporal_gate(torch.cat([h, mem], dim=-1))
                h = h + gate * mem
        if edge_index_dict:
            for layer_idx, norm in enumerate(self.norms):
                agg = None
                used = 0
                for rel in self.relation_names:
                    rel_ei = edge_index_dict.get(rel, None)
                    if rel_ei is None or rel_ei.numel() == 0:
                        continue
                    out = self.rel_layers[rel][layer_idx](h, rel_ei)
                    agg = out if agg is None else (agg + out)
                    used += 1
                if used > 0:
                    h = norm(h + (agg / float(used)))
        else:
            e = self.edge_encoder(edge_attr) if edge_attr.numel() > 0 else edge_attr.new_zeros((0, h.size(-1)))
            for conv, norm in zip(self.layers, self.norms):
                if edge_index.numel() == 0:
                    break
                h = norm(h + conv(h, edge_index, e))

        g = self.global_proj(h.mean(dim=0, keepdim=True)).expand(cand_pairs.size(0), -1)
        u = cand_pairs[:, 0]
        v = cand_pairs[:, 1]
        hu = h[u]
        hv = h[v]
        ce = self.cand_encoder(cand_edge_attr)
        q_in = torch.cat([hu, hv, (hu - hv).abs(), ce, g], dim=-1)
        return self.q_head(q_in).squeeze(-1)
