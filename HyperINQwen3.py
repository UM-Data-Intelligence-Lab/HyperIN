# ====================================================================
# HyperIN 使用的 Qwen3 源码副本
# 来源：transformers/models/qwen3/modeling_qwen3.py（transformers 5.19）
# 改造：每层加入 fact/ent/rel 外部 K/V 投影，支持 Prefix-KV
# ====================================================================
"""Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team.

Licensed under the Apache License, Version 2.0.
"""
from collections.abc import Callable

import torch
from torch import nn

from transformers import PreTrainedModel, Qwen3Config
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update


EXTERNAL_ENT_MODALITY = 1
EXTERNAL_REL_MODALITY = 2


class HyperINQwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        return hidden_states


class HyperINQwen3MLP(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(in_features=self.hidden_size, out_features=self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(in_features=self.hidden_size, out_features=self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(in_features=self.intermediate_size, out_features=self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_act = self.act_fn(self.gate_proj(hidden_states))
        up_value = self.up_proj(hidden_states)
        hidden_states = self.down_proj(gate_act * up_value)
        return hidden_states


class HyperINQwen3RotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config
        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config)
        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(config: Qwen3Config, **kwargs) -> tuple[torch.Tensor, float]:
        base = config.rope_parameters["rope_theta"]
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        attention_factor = 1.0
        inv_freq = 1.0 / (base ** (torch.arange(start=0, end=head_dim, step=2, dtype=torch.float) / head_dim))
        return inv_freq, attention_factor

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=hidden_states.device, dtype=torch.float)
        emb = torch.cat(tensors=(freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        cos = cos.to(dtype=hidden_states.dtype)
        sin = sin.to(dtype=hidden_states.dtype)
        return cos, sin


def rotate_half(hidden_states: torch.Tensor) -> torch.Tensor:
    first_half = hidden_states[..., : hidden_states.shape[-1] // 2]
    second_half = hidden_states[..., hidden_states.shape[-1] // 2 :]
    hidden_states = torch.cat(tensors=(-second_half, first_half), dim=-1)
    return hidden_states


def apply_rotary_pos_emb(query: torch.Tensor,
                         key: torch.Tensor,
                         cos: torch.Tensor,
                         sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(dim=1)
    sin = sin.unsqueeze(dim=1)
    query_embed = (query * cos) + (rotate_half(query) * sin)
    key_embed = (key * cos) + (rotate_half(key) * sin)
    return query_embed, key_embed


def repeat_kv(hidden_states: torch.Tensor, repeat_count: int) -> torch.Tensor:
    batch_size, num_key_value_heads, sequence_len, head_dim = hidden_states.shape
    if repeat_count == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch_size,
                                                           num_key_value_heads,
                                                           repeat_count,
                                                           sequence_len,
                                                           head_dim)
    hidden_states = hidden_states.reshape(batch_size, num_key_value_heads * repeat_count, sequence_len, head_dim)
    return hidden_states


def build_causal_mask(prompt_attention_mask: torch.Tensor,
                      external_fact_pad: torch.Tensor,
                      external_ent_pad: torch.Tensor,
                      external_rel_pad: torch.Tensor,
                      external_query_start: int = 0) -> torch.Tensor:
    batch_size, prompt_len = prompt_attention_mask.shape
    causal_mask = torch.ones(batch_size,
                             1,
                             prompt_len,
                             prompt_len,
                             dtype=torch.bool,
                             device=prompt_attention_mask.device)
    causal_mask = causal_mask.tril(diagonal=0)
    key_mask = prompt_attention_mask[:, None, None, :].bool()
    query_mask = prompt_attention_mask[:, None, :, None].bool()
    prompt_mask = causal_mask & key_mask & query_mask
    external_pad = torch.cat(tensors=(external_fact_pad.bool(),
                                      external_ent_pad.bool(),
                                      external_rel_pad.bool()),
                             dim=1)
    external_visible = torch.arange(prompt_len, device=prompt_attention_mask.device) >= external_query_start
    external_mask = external_pad[:, None, None, :].bool() & external_visible[None, None, :, None]
    attention_mask = torch.cat(tensors=(external_mask, prompt_mask), dim=-1)
    return attention_mask


def build_decode_attention_mask(external_fact_pad: torch.Tensor,
                                external_ent_pad: torch.Tensor,
                                external_rel_pad: torch.Tensor,
                                prompt_attention_mask: torch.Tensor,
                                generated_count: int) -> torch.Tensor:
    batch_size = prompt_attention_mask.shape[0]
    generated_mask = torch.ones(batch_size, generated_count, dtype=torch.bool, device=prompt_attention_mask.device)
    external_pad = torch.cat(tensors=(external_fact_pad.bool(),
                                      external_ent_pad.bool(),
                                      external_rel_pad.bool()),
                             dim=1)
    decode_key_mask = torch.cat(tensors=(external_pad, prompt_attention_mask.bool(), generated_mask), dim=1)
    decode_attention_mask = decode_key_mask[:, None, None, :]
    return decode_attention_mask


def sdpa_attention_forward(query: torch.Tensor,
                           key: torch.Tensor,
                           value: torch.Tensor,
                           attention_mask: torch.Tensor | None,
                           dropout: float) -> tuple[torch.Tensor, None]:
    attention_output = torch.nn.functional.scaled_dot_product_attention(query=query,
                                                                         key=key,
                                                                         value=value,
                                                                         attn_mask=attention_mask,
                                                                         dropout_p=dropout,
                                                                         is_causal=False)
    attention_output = attention_output.transpose(dim0=1, dim1=2).contiguous()
    return attention_output, None


def eager_attention_forward(query: torch.Tensor,
                            key: torch.Tensor,
                            value: torch.Tensor,
                            attention_mask: torch.Tensor | None,
                            scaling: float,
                            dropout: float) -> tuple[torch.Tensor, torch.Tensor]:
    attention_weight = torch.matmul(query, key.transpose(dim0=2, dim1=3)) * scaling
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            attention_weight = attention_weight.masked_fill(~attention_mask, torch.finfo(attention_weight.dtype).min)
        else:
            attention_weight = attention_weight + attention_mask
    attention_weight = nn.functional.softmax(attention_weight, dim=-1, dtype=torch.float32).to(query.dtype)
    attention_weight = nn.functional.dropout(attention_weight, p=dropout, training=dropout > 0)
    attention_output = torch.matmul(attention_weight, value)
    attention_output = attention_output.transpose(dim0=1, dim1=2).contiguous()
    return attention_output, attention_weight


class HyperINQwen3Attention(nn.Module):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.external_dim = getattr(config, "hyperin_external_dim", 768)
        self.attention_implementation = getattr(config, "hyperin_attention_implementation", "sdpa")

        self.q_proj = nn.Linear(in_features=config.hidden_size,
                                out_features=config.num_attention_heads * self.head_dim,
                                bias=config.attention_bias)
        self.k_proj = nn.Linear(in_features=config.hidden_size,
                                out_features=config.num_key_value_heads * self.head_dim,
                                bias=config.attention_bias)
        self.v_proj = nn.Linear(in_features=config.hidden_size,
                                out_features=config.num_key_value_heads * self.head_dim,
                                bias=config.attention_bias)
        self.o_proj = nn.Linear(in_features=config.num_attention_heads * self.head_dim,
                                out_features=config.hidden_size,
                                bias=config.attention_bias)
        self.q_norm = HyperINQwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = HyperINQwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        external_output_dim = config.num_key_value_heads * self.head_dim
        self.fact_k_proj = nn.Linear(in_features=self.external_dim, out_features=external_output_dim, bias=False)
        self.fact_v_proj = nn.Linear(in_features=self.external_dim, out_features=external_output_dim, bias=False)
        self.ent_k_proj = nn.Linear(in_features=self.external_dim, out_features=external_output_dim, bias=False)
        self.ent_v_proj = nn.Linear(in_features=self.external_dim, out_features=external_output_dim, bias=False)
        self.rel_k_proj = nn.Linear(in_features=self.external_dim, out_features=external_output_dim, bias=False)
        self.rel_v_proj = nn.Linear(in_features=self.external_dim, out_features=external_output_dim, bias=False)

    def reset_external_parameters(self) -> None:
        for projection in (self.fact_k_proj,
                           self.fact_v_proj,
                           self.ent_k_proj,
                           self.ent_v_proj,
                           self.rel_k_proj,
                           self.rel_v_proj):
            nn.init.normal_(projection.weight, mean=0.0, std=0.02)

    def build_external_key_value(self,
                                 external_fact_emb: torch.Tensor,
                                 external_ent_emb: torch.Tensor,
                                 external_rel_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        external_key = torch.cat(tensors=(self.fact_k_proj(external_fact_emb),
                                          self.ent_k_proj(external_ent_emb),
                                          self.rel_k_proj(external_rel_emb)),
                                 dim=1)
        external_value = torch.cat(tensors=(self.fact_v_proj(external_fact_emb),
                                            self.ent_v_proj(external_ent_emb),
                                            self.rel_v_proj(external_rel_emb)),
                                   dim=1)
        batch_size, external_len, _ = external_key.shape
        external_key = external_key.view(batch_size,
                                         external_len,
                                         self.config.num_key_value_heads,
                                         self.head_dim)
        external_key = self.k_norm(external_key).transpose(dim0=1, dim1=2)
        external_value = external_value.view(batch_size,
                                             external_len,
                                             self.config.num_key_value_heads,
                                             self.head_dim)
        external_value = external_value.transpose(dim0=1, dim1=2)
        return external_key, external_value

    def forward(self,
                hidden_states: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: torch.Tensor | None,
                past_key_values: Cache | None = None,
                external_fact_emb: torch.Tensor | None = None,
                external_ent_emb: torch.Tensor | None = None,
                external_rel_emb: torch.Tensor | None = None,
                external_kv_cache: list | None = None,
                **kwargs) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(dim0=1, dim1=2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(dim0=1, dim1=2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(dim0=1, dim1=2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query=query_states,
                                                        key=key_states,
                                                        cos=cos,
                                                        sin=sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        external_key, external_value = None, None
        if external_kv_cache is not None and len(external_kv_cache) > self.layer_idx:
            external_key_value = external_kv_cache[self.layer_idx]
            if external_key_value is not None:
                external_key, external_value = external_key_value
        if external_key is None:
            external_key, external_value = self.build_external_key_value(external_fact_emb=external_fact_emb,
                                                                         external_ent_emb=external_ent_emb,
                                                                         external_rel_emb=external_rel_emb)
            if external_kv_cache is not None:
                while len(external_kv_cache) <= self.layer_idx:
                    external_kv_cache.append(None)
                external_kv_cache[self.layer_idx] = (external_key, external_value)

        key_states = torch.cat(tensors=(external_key, key_states), dim=2)
        value_states = torch.cat(tensors=(external_value, value_states), dim=2)

        key_states = repeat_kv(hidden_states=key_states, repeat_count=self.num_key_value_groups)
        value_states = repeat_kv(hidden_states=value_states, repeat_count=self.num_key_value_groups)
        dropout = 0.0 if not self.training else self.attention_dropout
        if self.attention_implementation == "eager":
            attention_output, attention_weight = eager_attention_forward(query=query_states,
                                                                        key=key_states,
                                                                        value=value_states,
                                                                        attention_mask=attention_mask,
                                                                        scaling=self.scaling,
                                                                        dropout=dropout)
        else:
            attention_output, attention_weight = sdpa_attention_forward(query=query_states,
                                                                        key=key_states,
                                                                        value=value_states,
                                                                        attention_mask=attention_mask,
                                                                        dropout=dropout)
        attention_output = attention_output.reshape(*input_shape, -1).contiguous()
        attention_output = self.o_proj(attention_output)
        return attention_output, attention_weight


class HyperINQwen3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = HyperINQwen3Attention(config=config, layer_idx=layer_idx)
        self.mlp = HyperINQwen3MLP(config)
        self.input_layernorm = HyperINQwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = HyperINQwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self,
                hidden_states: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                position_ids: torch.LongTensor | None = None,
                past_key_values: Cache | None = None,
                use_cache: bool | None = False,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                external_fact_emb: torch.Tensor | None = None,
                external_ent_emb: torch.Tensor | None = None,
                external_rel_emb: torch.Tensor | None = None,
                external_kv_cache: list | None = None,
                **kwargs) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(hidden_states=hidden_states,
                                          attention_mask=attention_mask,
                                          position_ids=position_ids,
                                          past_key_values=past_key_values,
                                          use_cache=use_cache,
                                          position_embeddings=position_embeddings,
                                          external_fact_emb=external_fact_emb,
                                          external_ent_emb=external_ent_emb,
                                          external_rel_emb=external_rel_emb,
                                          external_kv_cache=external_kv_cache)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class HyperINQwen3PreTrainedModel(PreTrainedModel):
    config_class = Qwen3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["HyperINQwen3DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_sdpa = True
    _supports_flash_attn = False
    _supports_flex_attn = False
    _supports_attention_backend = False


class HyperINQwen3Model(HyperINQwen3PreTrainedModel):
    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([HyperINQwen3DecoderLayer(config, layer_idx)
                                     for layer_idx in range(config.num_hidden_layers)])
        self.norm = HyperINQwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = HyperINQwen3RotaryEmbedding(config=config)
        self.post_init()

    def forward(self,
                input_ids: torch.LongTensor | None = None,
                attention_mask: torch.Tensor | None = None,
                position_ids: torch.LongTensor | None = None,
                past_key_values: Cache | None = None,
                inputs_embeds: torch.FloatTensor | None = None,
                use_cache: bool | None = None,
                external_fact_emb: torch.Tensor | None = None,
                external_ent_emb: torch.Tensor | None = None,
                external_rel_emb: torch.Tensor | None = None,
                external_fact_pad: torch.Tensor | None = None,
                external_ent_pad: torch.Tensor | None = None,
                external_rel_pad: torch.Tensor | None = None,
                external_kv_cache: list | None = None,
                **kwargs) -> BaseModelOutputWithPast:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(dim=0)

        causal_mask = attention_mask
        if causal_mask is not None and causal_mask.dim() == 2:
            causal_mask = build_causal_mask(prompt_attention_mask=causal_mask,
                                            external_fact_pad=external_fact_pad,
                                            external_ent_pad=external_ent_pad,
                                            external_rel_pad=external_rel_pad)
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(hidden_states,
                                          attention_mask=causal_mask,
                                          position_embeddings=position_embeddings,
                                          position_ids=position_ids,
                                          past_key_values=past_key_values,
                                          use_cache=use_cache,
                                          external_fact_emb=external_fact_emb,
                                          external_ent_emb=external_ent_emb,
                                          external_rel_emb=external_rel_emb,
                                          external_kv_cache=external_kv_cache)
        hidden_states = self.norm(hidden_states)
        output = BaseModelOutputWithPast(last_hidden_state=hidden_states,
                                         past_key_values=past_key_values if use_cache else None)
        return output


class HyperINQwen3ForCausalLM(HyperINQwen3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.model = HyperINQwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(in_features=config.hidden_size, out_features=config.vocab_size, bias=False)
        self.post_init()

    def forward(self,
                input_ids: torch.LongTensor | None = None,
                attention_mask: torch.Tensor | None = None,
                position_ids: torch.LongTensor | None = None,
                past_key_values: Cache | None = None,
                inputs_embeds: torch.FloatTensor | None = None,
                labels: torch.LongTensor | None = None,
                use_cache: bool | None = None,
                logits_to_keep: int = 0,
                external_fact_emb: torch.Tensor | None = None,
                external_ent_emb: torch.Tensor | None = None,
                external_rel_emb: torch.Tensor | None = None,
                external_fact_pad: torch.Tensor | None = None,
                external_ent_pad: torch.Tensor | None = None,
                external_rel_pad: torch.Tensor | None = None,
                external_kv_cache: list | None = None,
                **kwargs) -> CausalLMOutputWithPast:
        outputs = self.model(input_ids=input_ids,
                             attention_mask=attention_mask,
                             position_ids=position_ids,
                             past_key_values=past_key_values,
                             inputs_embeds=inputs_embeds,
                             use_cache=use_cache,
                             external_fact_emb=external_fact_emb,
                             external_ent_emb=external_ent_emb,
                             external_rel_emb=external_rel_emb,
                             external_fact_pad=external_fact_pad,
                             external_ent_pad=external_ent_pad,
                             external_rel_pad=external_rel_pad,
                             external_kv_cache=external_kv_cache)
        hidden_states = outputs.last_hidden_state
        hidden_states = hidden_states[:, -logits_to_keep:, :] if logits_to_keep > 0 else hidden_states
        logits = self.lm_head(hidden_states)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = torch.nn.functional.cross_entropy(input=shift_logits.view(-1, self.vocab_size),
                                                     target=shift_labels.view(-1),
                                                     ignore_index=-100)
        output = CausalLMOutputWithPast(loss=loss,
                                        logits=logits,
                                        past_key_values=outputs.past_key_values,
                                        hidden_states=outputs.hidden_states,
                                        attentions=outputs.attentions)
        return output


__all__ = ["HyperINQwen3Attention",
           "HyperINQwen3DecoderLayer",
           "HyperINQwen3Model",
           "HyperINQwen3ForCausalLM",
           "build_causal_mask",
           "build_decode_attention_mask",
           "EXTERNAL_ENT_MODALITY",
           "EXTERNAL_REL_MODALITY"]
