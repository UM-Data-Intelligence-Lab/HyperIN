# ====================================================================
# HyperIN 框架层：冻结 Qwen3，只训练外部 token 的 K/V 投影
# ====================================================================
from pathlib import Path

import torch
from transformers import Qwen3Config
from transformers.cache_utils import DynamicCache

from HyperINQwen3 import (HyperINQwen3ForCausalLM,
                          build_causal_mask,
                          build_decode_attention_mask)

TRAINABLE_KEYWORD_LIST = ("fact_k_proj", "fact_v_proj",
                          "ent_k_proj", "ent_v_proj",
                          "rel_k_proj", "rel_v_proj")


class HyperIN(torch.nn.Module):
    def __init__(self, llm_name: str, external_dim: int, attention_implementation: str = "sdpa"):
        super().__init__()
        self.external_dim = external_dim
        model_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        config = Qwen3Config.from_pretrained(llm_name)
        config.hyperin_external_dim = external_dim
        config.hyperin_attention_implementation = attention_implementation
        self.llm, loading_info = HyperINQwen3ForCausalLM.from_pretrained(llm_name,
                                                                        config=config,
                                                                        torch_dtype=model_dtype,
                                                                        ignore_mismatched_sizes=True,
                                                                        output_loading_info=True)
        unexpected_key_list = sorted(loading_info["unexpected_keys"])
        missing_key_list = [key for key in loading_info["missing_keys"]
                            if not any(keyword in key for keyword in TRAINABLE_KEYWORD_LIST)]
        mismatched_key_list = [key for key, _, _ in loading_info["mismatched_keys"]
                               if not any(keyword in key for keyword in TRAINABLE_KEYWORD_LIST)]
        if unexpected_key_list or missing_key_list or mismatched_key_list or loading_info["error_msgs"]:
            raise RuntimeError(f"Qwen3 权重加载异常：unexpected={unexpected_key_list}，"
                               f"missing={missing_key_list}，mismatched={mismatched_key_list}，"
                               f"error={loading_info['error_msgs']}")
        for decoder_layer in self.llm.model.layers:
            decoder_layer.self_attn.reset_external_parameters()
        self.set_trainable_parameters()

    def set_trainable_parameters(self) -> None:
        for parameter in self.parameters():
            parameter.requires_grad = False
        for name, parameter in self.named_parameters():
            if any(keyword in name for keyword in TRAINABLE_KEYWORD_LIST):
                parameter.requires_grad = True

    def get_trainable_parameters(self) -> list[torch.nn.Parameter]:
        parameter_list = [parameter for parameter in self.parameters() if parameter.requires_grad]
        return parameter_list

    def get_trainable_state_dict(self) -> dict[str, torch.Tensor]:
        state_dict = {name: parameter.detach().cpu()
                      for name, parameter in self.named_parameters() if parameter.requires_grad}
        return state_dict

    def load_trainable_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        parameter_dict = dict(self.named_parameters())
        for name, value in state_dict.items():
            parameter_dict[name].data.copy_(value.to(device=parameter_dict[name].device))

    def build_text_input(self,
                         instruct_id: torch.Tensor,
                         instruct_pad: torch.Tensor,
                         query_id: torch.Tensor,
                         query_pad: torch.Tensor,
                         candidate_id: torch.Tensor,
                         candidate_pad: torch.Tensor,
                         answer_id: torch.Tensor,
                         answer_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        text_id = torch.cat(tensors=(instruct_id, query_id, candidate_id, answer_id), dim=1)
        text_pad = torch.cat(tensors=(instruct_pad, query_pad, candidate_pad, answer_pad), dim=1)
        labels = torch.full_like(text_id, -100)
        answer_start = instruct_id.shape[1] + query_id.shape[1] + candidate_id.shape[1]
        if answer_id.shape[1] > 0:
            answer_label = torch.where(answer_pad, answer_id, torch.full_like(answer_id, -100))
            labels[:, answer_start:] = answer_label
        position_ids = text_pad.cumsum(dim=1) - 1
        position_ids = position_ids.clamp(min=0)
        return text_id, text_pad, labels, position_ids

    def forward(self,
                instruct_id: torch.Tensor,
                instruct_pad: torch.Tensor,
                query_id: torch.Tensor,
                query_pad: torch.Tensor,
                candidate_id: torch.Tensor,
                candidate_pad: torch.Tensor,
                answer_id: torch.Tensor,
                answer_pad: torch.Tensor,
                external_fact_emb: torch.Tensor,
                external_fact_pad: torch.Tensor,
                external_ent_emb: torch.Tensor,
                external_ent_pad: torch.Tensor,
                external_rel_emb: torch.Tensor,
                external_rel_pad: torch.Tensor):
        device = next(self.parameters()).device
        model_dtype = self.llm.model.embed_tokens.weight.dtype
        text_id, text_pad, labels, position_ids = self.build_text_input(instruct_id=instruct_id,
                                                                       instruct_pad=instruct_pad,
                                                                       query_id=query_id,
                                                                       query_pad=query_pad,
                                                                       candidate_id=candidate_id,
                                                                       candidate_pad=candidate_pad,
                                                                       answer_id=answer_id,
                                                                       answer_pad=answer_pad)
        attention_mask = build_causal_mask(prompt_attention_mask=text_pad,
                                           external_fact_pad=external_fact_pad,
                                           external_ent_pad=external_ent_pad,
                                           external_rel_pad=external_rel_pad,
                                           external_query_start=instruct_id.shape[1])
        output = self.llm(input_ids=text_id.to(device),
                          attention_mask=attention_mask.to(device),
                          position_ids=position_ids.to(device),
                          labels=labels.to(device),
                          external_fact_emb=external_fact_emb.to(device=device, dtype=model_dtype),
                          external_fact_pad=external_fact_pad.to(device),
                          external_ent_emb=external_ent_emb.to(device=device, dtype=model_dtype),
                          external_ent_pad=external_ent_pad.to(device),
                          external_rel_emb=external_rel_emb.to(device=device, dtype=model_dtype),
                          external_rel_pad=external_rel_pad.to(device))
        return output

    @torch.inference_mode()
    def generate(self,
                 instruct_id: torch.Tensor,
                 instruct_pad: torch.Tensor,
                 query_id: torch.Tensor,
                 query_pad: torch.Tensor,
                 candidate_id: torch.Tensor,
                 candidate_pad: torch.Tensor,
                 external_fact_emb: torch.Tensor,
                 external_fact_pad: torch.Tensor,
                 external_ent_emb: torch.Tensor,
                 external_ent_pad: torch.Tensor,
                 external_rel_emb: torch.Tensor,
                 external_rel_pad: torch.Tensor,
                 max_new_tokens: int,
                 eos_token_id: int,
                 pad_token_id: int) -> torch.Tensor:
        device = next(self.parameters()).device
        model_dtype = self.llm.model.embed_tokens.weight.dtype
        batch_size = instruct_id.shape[0]
        answer_id = torch.zeros(batch_size, 0, dtype=torch.long)
        answer_pad = torch.zeros(batch_size, 0, dtype=torch.bool)
        text_id, text_pad, _, position_ids = self.build_text_input(instruct_id=instruct_id,
                                                                   instruct_pad=instruct_pad,
                                                                   query_id=query_id,
                                                                   query_pad=query_pad,
                                                                   candidate_id=candidate_id,
                                                                   candidate_pad=candidate_pad,
                                                                   answer_id=answer_id,
                                                                   answer_pad=answer_pad)
        attention_mask = build_causal_mask(prompt_attention_mask=text_pad,
                                           external_fact_pad=external_fact_pad,
                                           external_ent_pad=external_ent_pad,
                                           external_rel_pad=external_rel_pad,
                                           external_query_start=instruct_id.shape[1])
        text_id = text_id.to(device)
        text_pad = text_pad.to(device)
        attention_mask = attention_mask.to(device)
        position_ids = position_ids.to(device)
        external_fact_emb = external_fact_emb.to(device=device, dtype=model_dtype)
        external_fact_pad = external_fact_pad.to(device)
        external_ent_emb = external_ent_emb.to(device=device, dtype=model_dtype)
        external_ent_pad = external_ent_pad.to(device)
        external_rel_emb = external_rel_emb.to(device=device, dtype=model_dtype)
        external_rel_pad = external_rel_pad.to(device)

        past_key_values = DynamicCache(config=self.llm.config)
        external_kv_cache = []
        output = self.llm(input_ids=text_id,
                          attention_mask=attention_mask,
                          position_ids=position_ids,
                          past_key_values=past_key_values,
                          use_cache=True,
                          logits_to_keep=1,
                          external_fact_emb=external_fact_emb,
                          external_fact_pad=external_fact_pad,
                          external_ent_emb=external_ent_emb,
                          external_ent_pad=external_ent_pad,
                          external_rel_emb=external_rel_emb,
                          external_rel_pad=external_rel_pad,
                          external_kv_cache=external_kv_cache)
        prompt_real_len = text_pad.sum(dim=1)
        generated_id_list = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        for step in range(max_new_tokens):
            next_token = output.logits[:, -1, :].argmax(dim=-1)
            next_token = torch.where(finished, torch.full_like(next_token, pad_token_id), next_token)
            generated_id_list.append(next_token)
            finished = finished | (next_token == eos_token_id)
            if finished.all():
                break
            decode_attention_mask = build_decode_attention_mask(external_fact_pad=external_fact_pad,
                                                                external_ent_pad=external_ent_pad,
                                                                external_rel_pad=external_rel_pad,
                                                                prompt_attention_mask=text_pad,
                                                                generated_count=step + 1)
            next_position_id = (prompt_real_len + step).unsqueeze(dim=1)
            output = self.llm(input_ids=next_token.unsqueeze(dim=1),
                              attention_mask=decode_attention_mask,
                              position_ids=next_position_id,
                              past_key_values=past_key_values,
                              use_cache=True,
                              logits_to_keep=1,
                              external_fact_emb=external_fact_emb,
                              external_fact_pad=external_fact_pad,
                              external_ent_emb=external_ent_emb,
                              external_ent_pad=external_ent_pad,
                              external_rel_emb=external_rel_emb,
                              external_rel_pad=external_rel_pad,
                              external_kv_cache=external_kv_cache)
        generated_id = torch.stack(generated_id_list, dim=1)
        return generated_id

    def save_checkpoint(self, filepath: Path) -> None:
        checkpoint = {"model_state_dict": self.get_trainable_state_dict(),
                      "external_dim": self.external_dim}
        torch.save(checkpoint, filepath)

    def load_checkpoint(self, filepath: Path) -> None:
        checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
        self.load_trainable_state_dict(state_dict=checkpoint["model_state_dict"])
