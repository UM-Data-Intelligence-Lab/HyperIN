# ====================================================================
# HyperIN 数据集：读取已写回候选的 pred JSONL，构造 prompt 和外部 token
# ====================================================================
import json
import random
from collections.abc import Iterator
from pathlib import Path

import torch
from transformers import AutoTokenizer

from HyperINQwen3 import EXTERNAL_ENT_MODALITY, EXTERNAL_REL_MODALITY

BLANK_IDX = -100


class HyperINWikidata:
    def __init__(self, data_directory: Path, sbert_name: str, tokenizer_name: str,
                 seed: int, prompt_candidate_count: int, answer_name_count: int,
                 neighbor_token_count: int, max_prompt_length: int, max_answer_length: int):
        self.data_directory = Path(__file__).resolve().parent / Path(data_directory)
        self.sbert_name = sbert_name
        self.prompt_candidate_count = prompt_candidate_count
        self.answer_name_count = answer_name_count
        self.neighbor_token_count = neighbor_token_count
        self.max_prompt_length = max_prompt_length
        self.max_answer_length = max_answer_length
        self.random = random.Random(seed)

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.tokenizer.padding_side = "right"

        self.ent_name_list = self.load_ent_name()
        self.rel_name_list = self.load_rel_name()
        self.num_ent = len(self.ent_name_list)
        self.num_rel = len(self.rel_name_list)
        self.ent_rel_emb = self.load_ent_rel_embedding()
        self.fact_emb = self.load_fact_embedding()
        struct_fact_emb, struct_ent_rel_emb = self.load_struct_embedding()
        self.fact_cat_emb = torch.cat(tensors=(self.fact_emb, struct_fact_emb), dim=1)
        self.ent_rel_cat_emb = torch.cat(tensors=(self.ent_rel_emb, struct_ent_rel_emb), dim=1)
        self.external_dim = self.ent_rel_cat_emb.shape[1]
        self.pred_sample = {split_name: self.load_pred_sample(split_name=split_name)
                            for split_name in ("train", "valid", "test")}
        self.num_train_sample = sum(len(sample_idx_dict) for sample_idx_dict in self.pred_sample["train"].values())
        self.num_valid_sample = sum(len(sample_idx_dict) for sample_idx_dict in self.pred_sample["valid"].values())
        # 无放回采样的待取样本队列，按 split 各一份
        self.pending_sample_key_dict = {split_name: [] for split_name in ("train", "valid")}

    def load_ent_name(self) -> list[str]:
        name_list = []
        with open(file=self.data_directory / "entity.jsonl", mode="r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                entity = json.loads(line)
                name_list.append(entity["ent_name"])
        return name_list

    def load_rel_name(self) -> list[str]:
        name_list = []
        with open(file=self.data_directory / "relation.jsonl", mode="r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                relation = json.loads(line)
                name_list.append(relation["rel_name"])
        return name_list

    def load_ent_rel_embedding(self) -> torch.Tensor:
        ent_emb_dict = torch.load(self.data_directory / "ent_emb.pth", map_location="cpu", weights_only=False)
        rel_emb_dict = torch.load(self.data_directory / "rel_emb.pth", map_location="cpu", weights_only=False)
        ent_emb = ent_emb_dict[self.sbert_name]
        rel_emb = rel_emb_dict[self.sbert_name]
        ent_rel_emb = torch.cat(tensors=(ent_emb, rel_emb), dim=0)
        return ent_rel_emb

    def load_fact_embedding(self) -> torch.Tensor:
        fact_emb_dict = torch.load(self.data_directory / "fact_emb.pth", map_location="cpu", weights_only=False)
        fact_emb = fact_emb_dict[self.sbert_name]
        return fact_emb

    def load_struct_embedding(self) -> tuple[torch.Tensor, torch.Tensor]:
        struct_fact_emb_dict = torch.load(self.data_directory / "struct_fact_emb.pth",
                                          map_location="cpu",
                                          weights_only=False)
        struct_ent_rel_emb_dict = torch.load(self.data_directory / "struct_ent_rel_emb.pth",
                                             map_location="cpu",
                                             weights_only=False)
        struct_fact_emb = struct_fact_emb_dict[self.sbert_name]
        struct_ent_rel_emb = struct_ent_rel_emb_dict[self.sbert_name]
        return struct_fact_emb, struct_ent_rel_emb

    def load_pred_sample(self, split_name: str) -> dict[str, dict[int, dict]]:
        split_directory = self.data_directory / split_name
        pred_sample_dict = {}
        for filepath in sorted(split_directory.glob("pred_*.jsonl")):
            with open(file=filepath, mode="r", encoding="utf-8") as file:
                for line in file:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    pred_type = record["pred_type"]
                    pred_sample_dict.setdefault(pred_type, {})[record["sample_idx"]] = record
        return pred_sample_dict

    def get_name(self, idx: int) -> str:
        if idx < self.num_ent:
            name = self.ent_name_list[idx]
        else:
            name = self.rel_name_list[idx - self.num_ent]
        return name

    @staticmethod
    def is_ent_pred(pred_type: str) -> bool:
        is_ent = pred_type in ("h", "t") or pred_type.startswith("v")
        return is_ent

    def get_unique_candidate_name(self, record: dict) -> list[str]:
        name_list = []
        name_set = set()
        for idx in record["candidate_idx"]:
            name = self.get_name(idx)
            name_key = name.casefold()
            if name_key not in name_set:
                name_set.add(name_key)
                name_list.append(name)
        return name_list

    def build_fact_desc(self, record: dict) -> str:
        text_list = []
        for idx in record["triple"]["idx"]:
            text_list.append("____" if idx == BLANK_IDX else self.get_name(idx))
        for k_idx, v_idx in record["qualifiers"]["idx"]:
            text_list.append("____" if k_idx == BLANK_IDX else self.get_name(k_idx))
            text_list.append("____" if v_idx == BLANK_IDX else self.get_name(v_idx))
        fact_desc = ", ".join(text_list)
        return fact_desc

    def build_text_segment(self, record: dict, include_answer: bool) -> tuple[str, str, str, str]:
        candidate_name_list = self.get_unique_candidate_name(record=record)[:self.prompt_candidate_count]
        item_type = "entity" if self.is_ent_pred(pred_type=record["pred_type"]) else "relation"
        instruction_text = ("You are given an incomplete hyper-relational fact and a candidate list from an initial retriever.\n"
                            "Do not analyze or explain.\n"
                            f"The missing item is an {item_type}.\n"
                            "Choose the most likely answers from the candidates and order them from most likely to least likely, "
                            "one name per line.\n"
                            "If the correct answer is not in the candidate list, still output it first.\n\n")
        fact_text = "Incomplete fact:\n" + self.build_fact_desc(record=record) + "\n\n"
        candidate_line_text = "\n".join(f"{idx + 1}. {name}" for idx, name in enumerate(candidate_name_list))
        candidate_text = "Candidates:\n" + candidate_line_text + "\n\nAnswer:\n"
        answer_text = self.build_answer(record=record) if include_answer else ""
        return instruction_text, fact_text, candidate_text, answer_text

    def build_answer(self, record: dict) -> str:
        answer_name = self.get_name(record["answer"]["idx"])
        candidate_name_list = self.get_unique_candidate_name(record=record)[:self.prompt_candidate_count]
        answer_name_list = [answer_name]
        for name in candidate_name_list:
            if len(answer_name_list) >= self.answer_name_count:
                break
            if name.casefold() != answer_name.casefold():
                answer_name_list.append(name)
        answer_text = "\n".join(answer_name_list)
        return answer_text

    def encode_segment(self, text_list: list[str], max_length: int, padding_side: str) -> tuple[torch.Tensor, torch.Tensor]:
        self.tokenizer.padding_side = padding_side
        encoded = self.tokenizer(text_list,
                                 add_special_tokens=False,
                                 padding=True,
                                 truncation=True,
                                 max_length=max_length,
                                 return_tensors="pt")
        self.tokenizer.padding_side = "right"
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        return input_ids, attention_mask

    def encode_answer_segment(self, answer_text_list: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        answer_id_list = self.tokenizer(answer_text_list,
                                        add_special_tokens=False,
                                        truncation=True,
                                        max_length=self.max_answer_length)["input_ids"]
        answer_id_list = [answer_id + [self.tokenizer.eos_token_id] for answer_id in answer_id_list]
        max_len = max(len(answer_id) for answer_id in answer_id_list)
        batch_size = len(answer_text_list)
        answer_ids = torch.full((batch_size, max_len), self.tokenizer.pad_token_id, dtype=torch.long)
        answer_pad = torch.zeros(batch_size, max_len, dtype=torch.bool)
        for row, answer_id in enumerate(answer_id_list):
            answer_len = len(answer_id)
            answer_ids[row, :answer_len] = torch.tensor(answer_id, dtype=torch.long)
            answer_pad[row, :answer_len] = True
        return answer_ids, answer_pad

    def pad_external_emb(self, emb_list: list[list[torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = len(emb_list)
        max_len = max((len(emb) for emb in emb_list), default=0)
        external_emb = torch.zeros(batch_size, max_len, self.external_dim)
        external_pad = torch.zeros(batch_size, max_len, dtype=torch.bool)
        for row, emb in enumerate(emb_list):
            if not emb:
                continue
            emb_len = len(emb)
            external_emb[row, :emb_len] = torch.stack(emb)
            external_pad[row, :emb_len] = True
        return external_emb, external_pad

    def build_external_tensor(self, record_list: list[dict]) -> dict:
        fact_emb_list = []
        ent_emb_list = []
        rel_emb_list = []
        for record in record_list:
            neighbor_fact_idx_list = record["neighbor_fact_idx"].get("1_hop", [])[:self.neighbor_token_count]
            fact_emb_list.append([self.fact_cat_emb[fact_idx] for fact_idx in neighbor_fact_idx_list])

            ent_emb = []
            rel_emb = []
            triple_modality_list = (EXTERNAL_ENT_MODALITY, EXTERNAL_REL_MODALITY, EXTERNAL_ENT_MODALITY)
            for idx, modality in zip(record["triple"]["idx"], triple_modality_list):
                if idx == BLANK_IDX:
                    continue
                if modality == EXTERNAL_ENT_MODALITY:
                    ent_emb.append(self.ent_rel_cat_emb[idx])
                else:
                    rel_emb.append(self.ent_rel_cat_emb[idx])
            for k_idx, v_idx in record["qualifiers"]["idx"]:
                if k_idx != BLANK_IDX:
                    rel_emb.append(self.ent_rel_cat_emb[k_idx])
                if v_idx != BLANK_IDX:
                    ent_emb.append(self.ent_rel_cat_emb[v_idx])
            ent_emb_list.append(ent_emb)
            rel_emb_list.append(rel_emb)

        external_fact_emb, external_fact_pad = self.pad_external_emb(emb_list=fact_emb_list)
        external_ent_emb, external_ent_pad = self.pad_external_emb(emb_list=ent_emb_list)
        external_rel_emb, external_rel_pad = self.pad_external_emb(emb_list=rel_emb_list)
        external_tensor_dict = {"external_fact_emb": external_fact_emb,
                                "external_fact_pad": external_fact_pad,
                                "external_ent_emb": external_ent_emb,
                                "external_ent_pad": external_ent_pad,
                                "external_rel_emb": external_rel_emb,
                                "external_rel_pad": external_rel_pad}
        return external_tensor_dict

    def build_train_batch(self, record_list: list[dict], sample_key_list: list[tuple[str, int]]) -> dict:
        segment_text_list = [self.build_text_segment(record=record, include_answer=True) for record in record_list]
        instruction_list = [segment[0] for segment in segment_text_list]
        fact_list = [segment[1] for segment in segment_text_list]
        candidate_list = [segment[2] for segment in segment_text_list]
        answer_list = [segment[3] for segment in segment_text_list]

        instruct_id, instruct_pad = self.encode_segment(text_list=instruction_list,
                                                        max_length=self.max_prompt_length,
                                                        padding_side="right")
        query_id, query_pad = self.encode_segment(text_list=fact_list,
                                                  max_length=self.max_prompt_length,
                                                  padding_side="right")
        candidate_id, candidate_pad = self.encode_segment(text_list=candidate_list,
                                                          max_length=self.max_prompt_length,
                                                          padding_side="right")
        answer_id, answer_pad = self.encode_answer_segment(answer_text_list=answer_list)

        external_tensor_dict = self.build_external_tensor(record_list=record_list)
        model_input_by_name = {"instruct_id": instruct_id,
                               "instruct_pad": instruct_pad,
                               "query_id": query_id,
                               "query_pad": query_pad,
                               "candidate_id": candidate_id,
                               "candidate_pad": candidate_pad,
                               "answer_id": answer_id,
                               "answer_pad": answer_pad}
        model_input_by_name.update(external_tensor_dict)
        batch = {"pred_sample_list": record_list,
                 "sample_key_list": sample_key_list,
                 "model_input_by_name": model_input_by_name}
        return batch

    def build_eval_batch(self, record_list: list[dict], sample_key_list: list[tuple[str, int]]) -> dict:
        segment_text_list = [self.build_text_segment(record=record, include_answer=False) for record in record_list]
        instruction_list = [segment[0] for segment in segment_text_list]
        fact_list = [segment[1] for segment in segment_text_list]
        candidate_list = [segment[2] for segment in segment_text_list]

        instruct_id, instruct_pad = self.encode_segment(text_list=instruction_list,
                                                        max_length=self.max_prompt_length,
                                                        padding_side="left")
        query_id, query_pad = self.encode_segment(text_list=fact_list,
                                                  max_length=self.max_prompt_length,
                                                  padding_side="left")
        candidate_id, candidate_pad = self.encode_segment(text_list=candidate_list,
                                                          max_length=self.max_prompt_length,
                                                          padding_side="left")
        batch_size = len(record_list)
        answer_id = torch.zeros(batch_size, 0, dtype=torch.long)
        answer_pad = torch.zeros(batch_size, 0, dtype=torch.bool)

        external_tensor_dict = self.build_external_tensor(record_list=record_list)
        model_input_by_name = {"instruct_id": instruct_id,
                               "instruct_pad": instruct_pad,
                               "query_id": query_id,
                               "query_pad": query_pad,
                               "candidate_id": candidate_id,
                               "candidate_pad": candidate_pad,
                               "answer_id": answer_id,
                               "answer_pad": answer_pad}
        model_input_by_name.update(external_tensor_dict)
        batch = {"pred_sample_list": record_list,
                 "sample_key_list": sample_key_list,
                 "model_input_by_name": model_input_by_name}
        return batch

    # 采样阶段：整池打乱后逐批取用，一轮取完之前不重复；取空再重新洗牌
    def refill_pending_sample_key_list(self, split_name: str) -> None:
        sample_key_list = [(pred_type, sample_idx)
                           for pred_type, sample_idx_dict in self.pred_sample[split_name].items()
                           for sample_idx in sample_idx_dict]
        self.random.shuffle(sample_key_list)
        self.pending_sample_key_dict[split_name] = sample_key_list

    def sample_random_batch(self, split_name: str, batch_size: int) -> tuple[list[dict], list[tuple[str, int]]]:
        pending_sample_key_list = self.pending_sample_key_dict[split_name]
        if len(pending_sample_key_list) < batch_size:
            self.refill_pending_sample_key_list(split_name=split_name)
            pending_sample_key_list = self.pending_sample_key_dict[split_name]
        selected_key_list = pending_sample_key_list[:batch_size]
        self.pending_sample_key_dict[split_name] = pending_sample_key_list[batch_size:]
        record_list = []
        sample_key_list = []
        for pred_type, sample_idx in selected_key_list:
            record_list.append(self.pred_sample[split_name][pred_type][sample_idx])
            sample_key_list.append((pred_type, sample_idx))
        return record_list, sample_key_list

    def sample_batch(self, split_name: str, batch_size: int, num_step: int | None = None) -> Iterator[dict]:
        if split_name == "test":
            record_list = []
            sample_key_list = []
            for pred_type, sample_idx_dict in self.pred_sample["test"].items():
                for sample_idx, record in sample_idx_dict.items():
                    record_list.append(record)
                    sample_key_list.append((pred_type, sample_idx))
            for start in range(0, len(record_list), batch_size):
                batch_record_list = record_list[start:start + batch_size]
                batch_key_list = sample_key_list[start:start + batch_size]
                yield self.build_eval_batch(record_list=batch_record_list, sample_key_list=batch_key_list)
            return

        for _ in range(num_step):
            record_list, sample_key_list = self.sample_random_batch(split_name=split_name, batch_size=batch_size)
            yield self.build_train_batch(record_list=record_list, sample_key_list=sample_key_list)
