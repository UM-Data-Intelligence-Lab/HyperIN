# ====================================================================
# HyRankMPNN 模型定义：只保留 Encoder/Decoder/HyRankMPNN 模型
# Dataset/Pipeline/训练入口见 reference_models_unused/HyRankMPNN_reference.py
# ====================================================================
from typing import Optional, Tuple

import torch


############ Model ############
class Encoder(torch.nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        # 全局表示：ent 与 rel 各一条可训练向量；fact 不单独设向量，由 ent/rel 聚合得到
        self.ent_emb = torch.nn.Parameter(torch.randn(1, emb_dim))
        self.rel_emb = torch.nn.Parameter(torch.randn(1, emb_dim))
        self.ln1 = torch.nn.LayerNorm(emb_dim)
        self.ln2 = torch.nn.LayerNorm(emb_dim)

    # 消息传递：num_er 与 num_f 由数据集给定，是固定规模，不在前向里推断
    def forward(self, fact_hrt, fact_kv, num_er, num_f):
        # item -> fact：h/t/v 计入实体边数，r/k 计入关系边数，等价于 计数 × 全局向量
        struct_fact_emb = self.aggregate_by_edge_count(src_emb=self.ent_emb, tgt_idx=fact_hrt[:, 0], num_tgt=num_f)
        struct_fact_emb = self.aggregate_by_edge_count(src_emb=self.rel_emb, tgt_idx=fact_hrt[:, 0], num_tgt=num_f) + struct_fact_emb
        struct_fact_emb = self.aggregate_by_edge_count(src_emb=self.ent_emb, tgt_idx=fact_hrt[:, 0], num_tgt=num_f) + struct_fact_emb
        struct_fact_emb = self.aggregate_by_edge_count(src_emb=self.rel_emb, tgt_idx=fact_kv[:, 0], num_tgt=num_f) + struct_fact_emb
        struct_fact_emb = self.aggregate_by_edge_count(src_emb=self.ent_emb, tgt_idx=fact_kv[:, 0], num_tgt=num_f) + struct_fact_emb
        struct_fact_emb = self.ln1(struct_fact_emb)

        # fact -> item：实体侧取 h/t/v 的事实向量，关系侧取 r/k 的事实向量
        fact_head_edge = fact_hrt[:, [0, 1]]
        fact_tail_edge = fact_hrt[:, [0, 3]]
        fact_value_edge = fact_kv[:, [0, 2]]
        fact_ent_edge = torch.cat([fact_head_edge, fact_tail_edge, fact_value_edge], dim=0)
        ent_struct_emb = self.aggregate(src_emb=struct_fact_emb[fact_ent_edge[:, 0]],
                                        tgt_idx=fact_ent_edge[:, 1],
                                        num_tgt=num_er)

        fact_rel_edge = fact_hrt[:, [0, 2]]
        fact_key_edge = fact_kv[:, [0, 1]]
        fact_rel_edge = torch.cat([fact_rel_edge, fact_key_edge], dim=0)
        rel_struct_emb = self.aggregate(src_emb=struct_fact_emb[fact_rel_edge[:, 0]],
                                        tgt_idx=fact_rel_edge[:, 1],
                                        num_tgt=num_er)

        struct_ent_rel_emb = ent_struct_emb + rel_struct_emb
        struct_ent_rel_emb = self.ln2(struct_ent_rel_emb)

        return struct_fact_emb, struct_ent_rel_emb

    @staticmethod
    def aggregate(src_emb, tgt_idx, num_tgt):
        tgt_shape = (num_tgt, src_emb.shape[1])
        tgt_emb = torch.zeros(tgt_shape, device=src_emb.device, dtype=src_emb.dtype)
        tgt_emb.index_add_(dim=0, index=tgt_idx, source=src_emb)
        return tgt_emb

    # 聚合阶段：所有边共用同一条向量时，按每个目标的入边数累加，等价于 计数 × 向量，省去边数规模的源张量
    @staticmethod
    def aggregate_by_edge_count(src_emb, tgt_idx, num_tgt):
        # 只接受单条全局向量；若传入 per-edge 源，广播会静默算错，必须在这里拦住
        assert src_emb.shape[0] == 1, "aggregate_by_edge_count 只接受单条全局向量"
        edge_count = torch.bincount(input=tgt_idx, minlength=num_tgt)
        edge_count = edge_count.to(dtype=src_emb.dtype).unsqueeze(dim=1)
        tgt_emb = edge_count * src_emb
        return tgt_emb


class DecoderRMSNorm(torch.nn.Module):
    def __init__(self, emb_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(emb_dim))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class DecoderMLP(torch.nn.Module):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.emb_dim = emb_dim
        self.intermediate_size = emb_dim * 2
        self.gate_proj = torch.nn.Linear(self.emb_dim, self.intermediate_size, bias=False)
        self.up_proj = torch.nn.Linear(self.emb_dim, self.intermediate_size, bias=False)
        self.down_proj = torch.nn.Linear(self.intermediate_size, self.emb_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class DecoderAttention(torch.nn.Module):
    def __init__(self,
                 emb_dim: int,
                 num_head: int,
                 head_dim: int,
                 attention_dropout: float = 0.0,
                 attention_bias: bool = False,
                 rms_norm_eps: float = 1e-6):
        super().__init__()
        self.emb_dim = emb_dim
        self.num_head = num_head
        self.head_dim = head_dim
        self.scaling = head_dim ** -0.5
        self.dropout_p = attention_dropout

        self.q_proj = torch.nn.Linear(emb_dim, num_head * head_dim, bias=attention_bias)
        self.k_proj = torch.nn.Linear(emb_dim, num_head * head_dim, bias=attention_bias)
        self.v_proj = torch.nn.Linear(emb_dim, num_head * head_dim, bias=attention_bias)
        self.o_proj = torch.nn.Linear(num_head * head_dim, emb_dim, bias=attention_bias)

        self.q_norm = DecoderRMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = DecoderRMSNorm(head_dim, eps=rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> Tuple[
        torch.Tensor, None]:
        batch_size, seq_len, _ = hidden_states.shape
        hidden_shape = (batch_size, seq_len, self.num_head, self.head_dim)

        q = self.q_proj(hidden_states).view(hidden_shape)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_proj(hidden_states).view(hidden_shape)
        k = self.k_norm(k).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        att_output = torch.nn.functional.scaled_dot_product_attention(query=q,
                                                                    key=k,
                                                                    value=v,
                                                                    attn_mask=attention_mask,
                                                                    dropout_p=self.dropout_p if self.training else 0.0,
                                                                    is_causal=False)
        att_output = att_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        att_output = self.o_proj(att_output)
        return att_output, None


class DecoderLayer(torch.nn.Module):
    def __init__(self,
                 emb_dim: int,
                 num_head: int,
                 head_dim: int,
                 attention_dropout: float = 0.0,
                 attention_bias: bool = False,
                 rms_norm_eps: float = 1e-6):
        super().__init__()
        self.input_norm = DecoderRMSNorm(emb_dim, eps=rms_norm_eps)
        self.self_attn = DecoderAttention(emb_dim=emb_dim, num_head=num_head, head_dim=head_dim)
        self.post_attn_norm = DecoderRMSNorm(emb_dim, eps=rms_norm_eps)
        self.ffn = DecoderMLP(emb_dim=emb_dim)

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = hidden_states
        hidden_states = residual + self.self_attn(self.input_norm(hidden_states), attention_mask=attention_mask)[0]
        residual = hidden_states
        hidden_states = residual + self.ffn(self.post_attn_norm(hidden_states))
        return hidden_states


class Decoder(torch.nn.Module):
    def __init__(self,
                 emb_dim: int,
                 num_layers: int,
                 num_head: int,
                 head_dim: int,
                 attention_dropout: float = 0.0,
                 attention_bias: bool = False,
                 rms_norm_eps: float = 1e-6):
        super().__init__()
        self.final_norm = DecoderRMSNorm(emb_dim)
        self.layers = torch.nn.ModuleList([DecoderLayer(emb_dim=emb_dim,
                                                        num_head=num_head,
                                                        head_dim=head_dim) for _ in range(num_layers)])

    @staticmethod
    def expand_2d_mask(mask: torch.Tensor) -> torch.Tensor:
        if mask.dim() == 2:
            batch_size, seq_len = mask.shape
            mask = mask.float()
            mask = mask.unsqueeze(1) * mask.unsqueeze(2)
            mask = mask.unsqueeze(1)
        return mask

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
        attention_mask = self.expand_2d_mask(attention_mask)
        for layer in self.layers:
            hidden_states = layer(hidden_states=hidden_states, attention_mask=attention_mask)
        hidden_states = self.final_norm(hidden_states)
        return hidden_states


class HyRankMPNN(torch.nn.Module):
    def __init__(self, num_layer, sbert_emb_dim=None, struct_emb_dim=None, num_head=16, head_dim=128, use_struct_emb=True):
        super().__init__()
        self.num_layer = num_layer
        self.use_struct_emb = use_struct_emb  # bool, 是否拼接 encoder 产出的结构向量
        self.emb_dim = sbert_emb_dim + sbert_emb_dim if use_struct_emb else sbert_emb_dim
        self.encoder = Encoder(emb_dim=sbert_emb_dim) if use_struct_emb else None
        self.decoder = Decoder(emb_dim=self.emb_dim, num_layers=num_layer, num_head=num_head, head_dim=head_dim)
        self.pred_ent_emb = torch.nn.Parameter(torch.randn(1, self.emb_dim))
        self.pred_rel_emb = torch.nn.Parameter(torch.randn(1, self.emb_dim))
        self.role_position_emb = torch.nn.Parameter(torch.randn(5, self.emb_dim))
        self.set_trainable_parameters()
        self.reset_trainable_parameters()

    def forward(self,
                pred_fact_idx,
                pred_fact_pad,
                pred_mask,
                answer_idx,
                which_pred_ent,
                which_pred_rel,
                ent_idx,
                rel_idx,
                ent_rel_emb,
                fact_hrt,
                fact_kv,
                num_er,
                num_f):
        device = next(self.parameters()).device
        pred_fact_idx = pred_fact_idx.to(device)
        pred_fact_pad = pred_fact_pad.to(device)
        pred_mask = pred_mask.to(device)
        answer_idx = answer_idx.to(device)
        which_pred_ent = which_pred_ent.to(device)
        which_pred_rel = which_pred_rel.to(device)
        ent_idx = ent_idx.to(device)
        rel_idx = rel_idx.to(device)
        ent_rel_emb = ent_rel_emb.to(device)
        fact_hrt = fact_hrt.to(device)
        fact_kv = fact_kv.to(device)

        batch_size, fact_len = pred_fact_idx.shape

        if self.use_struct_emb:
            struct_fact_emb, struct_ent_rel_emb = self.encoder(fact_hrt=fact_hrt, fact_kv=fact_kv, num_er=num_er, num_f=num_f)
            # 形状校验：结构向量必须与预计算的 sbert 向量逐维一致，下游才能直接拼接
            assert struct_fact_emb.shape == (num_f, ent_rel_emb.shape[1]), "struct_fact_emb 形状与预计算 fact emb 不一致"
            assert struct_ent_rel_emb.shape == ent_rel_emb.shape, "struct_ent_rel_emb 形状与预计算 ent/rel emb 不一致"
            if ent_rel_emb.dtype != struct_ent_rel_emb.dtype:
                ent_rel_emb = ent_rel_emb.to(struct_ent_rel_emb.dtype)
            cat_emb = torch.cat([ent_rel_emb, struct_ent_rel_emb], dim=1)
        else:
            # 纯 decoder：只用 sbert 的 ent/rel 向量，不引入结构特征
            struct_fact_emb = None
            struct_ent_rel_emb = None
            cat_emb = ent_rel_emb

        position_idx = self.get_seq_index(seq_len=fact_len)
        position_idx = torch.LongTensor(position_idx).to(device=device)
        position_emb = self.role_position_emb[position_idx]

        batch_emb = cat_emb[pred_fact_idx]  # [B, L, hidden_dim]
        batch_size, fact_len, hidden_dim = batch_emb.shape

        pred_ent_mask = pred_mask.clone()
        pred_ent_mask[~which_pred_ent] = False
        batch_emb[pred_ent_mask] = self.pred_ent_emb

        pred_rel_mask = pred_mask.clone()
        pred_rel_mask[~which_pred_rel] = False
        batch_emb[pred_rel_mask] = self.pred_rel_emb

        batch_emb = batch_emb + position_emb
        batch_emb = self.decoder(hidden_states=batch_emb, attention_mask=pred_fact_pad)

        query_emb = batch_emb[pred_mask]
        logits = torch.nn.functional.linear(input=query_emb, weight=cat_emb)

        if rel_idx is not None and which_pred_ent is not None:
            row_idx = which_pred_ent.nonzero(as_tuple=False).squeeze(1)
            logits[row_idx[:, None], rel_idx[None, :]] = float('-inf')
        if ent_idx is not None and which_pred_rel is not None:
            row_idx = which_pred_rel.nonzero(as_tuple=False).squeeze(1)
            logits[row_idx[:, None], ent_idx[None, :]] = float('-inf')

        loss = torch.nn.functional.cross_entropy(input=logits, target=answer_idx)
        return loss, logits, struct_fact_emb, struct_ent_rel_emb

    @staticmethod
    def get_seq_index(seq_len):
        base = [0, 1, 2]
        remaining_len = seq_len - len(base)
        return base + [3 if i % 2 == 0 else 4 for i in range(remaining_len)]

    def set_trainable_parameters(self):
        for name, param in self.named_parameters():
            param.requires_grad = True

    def reset_trainable_parameters(self):
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() == 2:
                torch.nn.init.normal_(param, mean=0.0, std=0.02)
            elif param.dim() == 1:
                if "norm" in name:
                    torch.nn.init.ones_(param)
                else:
                    torch.nn.init.zeros_(param)
            print(f'Reinitialized trainable param: {name}')

    def get_trainable_parameters(self):
        trainable_parameter_list = list(filter(lambda parameter: parameter.requires_grad, self.parameters()))
        return trainable_parameter_list
