# ====================================================================
# Wiki 系数据集公共读取：WD50K / WD50K33 / WD50K66 / WD50K100 / WIKIPEOPLE
# 文件 schema 相同，只有数据目录、实体关系数和最大 qualifier 数不同
# ====================================================================
import json
import random
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import torch

SPLIT_NAME_LIST = ["train", "valid", "test"]
HRT_PRED_TYPE_LIST = ("h", "r", "t")


class Wikidata:
    def __init__(self, data_directory: Path, sbert_name: str, seed: int):
        self.data_directory = Path(data_directory)
        self.dataset_name = self.data_directory.name
        self.sbert_name = sbert_name
        self.random = random.Random(seed)

        # 路径变量统一在初始化阶段确定
        self.ent_filepath = self.data_directory / "entity.jsonl"
        self.rel_filepath = self.data_directory / "relation.jsonl"
        self.ent_emb_filepath = self.data_directory / "ent_emb.pth"
        self.rel_emb_filepath = self.data_directory / "rel_emb.pth"
        self.fact_filepath = {split_name: self.data_directory / f"{split_name}_fact.jsonl"
                                  for split_name in SPLIT_NAME_LIST}
        self.pred_filepath = {split_name: self.data_directory / f"{split_name}_pred.json"
                                        for split_name in SPLIT_NAME_LIST}

        self.ent_idx, self.rel_idx = self.load_ent_rel_idx()
        self.num_ent = self.ent_idx.shape[0]
        self.num_rel = self.rel_idx.shape[0]
        self.ent_rel_emb = self.load_ent_rel_embedding()

        self.fact_sample = {split_name: self.load_fact_sample(split_name=split_name)
                            for split_name in SPLIT_NAME_LIST}
        self.pred_sample = {split_name: self.load_pred_sample(split_name=split_name)
                            for split_name in SPLIT_NAME_LIST}
        # 固定规模：item 表总行数与训练事实数，由数据集直接给出，模型不做推断
        self.num_er = self.num_ent + self.num_rel
        self.num_f = len(self.fact_sample["train"])
        # 事实级采样所需索引：pred 样本按 fact_idx 聚合，事实按有无 qualifier 分成两类
        self.pred_sample_per_fact = {split_name: self.build_pred_sample_per_fact(split_name=split_name)
                                     for split_name in ("train", "valid")}
        self.fact_type_fact_idx = {split_name: self.split_fact_idx_by_qualifier(split_name=split_name)
                                   for split_name in ("train", "valid")}
        # 全部训练事实构成的固定消息图；valid/test 直接用，train 按 batch 过滤
        self.fact_hrt, self.fact_kv = self.get_fhrt_fkv()

    # 读取阶段：从 entity.jsonl / relation.jsonl 读取真实 idx
    def load_ent_rel_idx(self) -> tuple[torch.Tensor, torch.Tensor]:
        ent_idx_list = []
        with open(file=self.ent_filepath, mode="r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                entity = json.loads(line)
                ent_idx_list.append(entity["ent_idx"])
        rel_idx_list = []
        with open(file=self.rel_filepath, mode="r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                relation = json.loads(line)
                rel_idx_list.append(relation["rel_idx"])
        ent_idx = torch.tensor(ent_idx_list, dtype=torch.long)
        rel_idx = torch.tensor(rel_idx_list, dtype=torch.long)
        return ent_idx, rel_idx

    # ent_emb 与 rel_emb 按 idx 顺序拼成固定向量表
    def load_ent_rel_embedding(self) -> torch.Tensor:
        ent_emb_dict = torch.load(self.ent_emb_filepath, map_location="cpu", weights_only=False)
        rel_emb_dict = torch.load(self.rel_emb_filepath, map_location="cpu", weights_only=False)
        ent_emb = ent_emb_dict[self.sbert_name]
        rel_emb = rel_emb_dict[self.sbert_name]
        ent_rel_emb = torch.cat(tensors=[ent_emb, rel_emb], dim=0)
        return ent_rel_emb

    def load_fact_sample(self, split_name: str) -> list[dict]:
        filepath = self.fact_filepath[split_name]
        fact_sample_list = []
        with open(file=filepath, mode="r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                fact = json.loads(line)
                fact_sample_list.append(fact)
        return fact_sample_list

    # 读取阶段：{split}_pred.json 已经是 {pred_type: {sample_idx: pred_sample}}，直接加载
    def load_pred_sample(self, split_name: str) -> dict[str, dict[int, dict]]:
        index_filepath = self.pred_filepath[split_name]
        with open(file=index_filepath, mode="r", encoding="utf-8") as file:
            pred_sample_per_pred_type = json.load(fp=file)
        pred_sample_dict = {}
        for pred_type, sample_idx_dict in pred_sample_per_pred_type.items():
            pred_type_sample = {}
            for sample_idx, pred_sample in sample_idx_dict.items():
                pred_sample["pred_type"] = pred_type
                pred_type_sample[int(sample_idx)] = pred_sample
            pred_sample_dict[pred_type] = pred_type_sample
        return pred_sample_dict

    # 预测 h/t/v 时只能在实体里选，预测 r/k 时只能在关系里选
    @staticmethod
    def is_ent_pred(pred_type: str) -> bool:
        is_ent = pred_type in ("h", "t") or pred_type.startswith("v")
        return is_ent

    # 读取阶段：把 pred 样本按 fact_idx 聚合，采样时一行只取一个位置
    def build_pred_sample_per_fact(self, split_name: str) -> dict:
        pred_sample_per_fact = {}
        for sample_idx_dict in self.pred_sample[split_name].values():
            for pred_sample in sample_idx_dict.values():
                pred_sample_per_fact.setdefault(pred_sample["fact_idx"], {})[pred_sample["pred_type"]] = pred_sample
        return pred_sample_per_fact

    # 读取阶段：按有无 qualifier 把事实分成两类，采样时两类各占一半
    def split_fact_idx_by_qualifier(self, split_name: str) -> tuple[list, list]:
        triple_fact_idx_list = []
        hyper_fact_idx_list = []
        for fact in self.fact_sample[split_name]:
            if fact["qualifiers"]["idx"]:
                hyper_fact_idx_list.append(fact["fact_idx"])
            else:
                triple_fact_idx_list.append(fact["fact_idx"])
        return triple_fact_idx_list, hyper_fact_idx_list

    # 采样阶段：一半来自无 qualifier 事实、一半来自有 qualifier 事实；有 qualifier 的行按 hrt / kv 交替挖空
    def sample_fact_record(self, split_name: str, batch_size: int) -> tuple[list, list]:
        pred_sample_per_fact = self.pred_sample_per_fact[split_name]
        triple_fact_idx_list, hyper_fact_idx_list = self.fact_type_fact_idx[split_name]
        half_batch_size = batch_size // 2
        record_list = []
        sample_key_list = []
        for _ in range(half_batch_size):
            fact_idx = self.random.choice(triple_fact_idx_list)
            pred_type = self.random.choice(HRT_PRED_TYPE_LIST)
            pred_sample = pred_sample_per_fact[fact_idx][pred_type]
            record_list.append(pred_sample)
            sample_key_list.append((pred_type, pred_sample["sample_idx"]))
        kv_count = 0
        for _ in range(batch_size - half_batch_size):
            fact_idx = self.random.choice(hyper_fact_idx_list)
            pred_type_list = list(pred_sample_per_fact[fact_idx].keys())
            if kv_count % 2 == 0:
                candidate_pred_type_list = HRT_PRED_TYPE_LIST
            else:
                candidate_pred_type_list = [pred_type for pred_type in pred_type_list if pred_type not in HRT_PRED_TYPE_LIST]
            pred_type = self.random.choice(candidate_pred_type_list)
            pred_sample = pred_sample_per_fact[fact_idx][pred_type]
            record_list.append(pred_sample)
            sample_key_list.append((pred_type, pred_sample["sample_idx"]))
            kv_count = kv_count + 1
        return record_list, sample_key_list

    # 采样并构造模型输入：train/valid 按事实采样 num_step 个 batch；test 全量遍历
    def sample_batch(self, split_name: str, batch_size: int, num_step: int | None = None) -> Iterator[dict]:
        if split_name == "test":
            record_list = []
            sample_key_list = []
            for pred_type, sample_idx_dict in self.pred_sample["test"].items():
                for sample_idx, pred_sample in sample_idx_dict.items():
                    record_list.append(pred_sample)
                    sample_key_list.append((pred_type, sample_idx))
            for start in range(0, len(record_list), batch_size):
                batch_record_list = record_list[start:start + batch_size]
                batch_key_list = sample_key_list[start:start + batch_size]
                model_input_by_name = self.build_model_input(pred_sample_list=batch_record_list, split_name=split_name)
                batch = {"pred_sample_list": batch_record_list,
                         "sample_key_list": batch_key_list,
                         "model_input_by_name": model_input_by_name}
                yield batch
            return

        for _ in range(num_step):
            record_list, sample_key_list = self.sample_fact_record(split_name=split_name, batch_size=batch_size)
            model_input_by_name = self.build_model_input(pred_sample_list=record_list, split_name=split_name)
            batch = {"pred_sample_list": record_list,
                     "sample_key_list": sample_key_list,
                     "model_input_by_name": model_input_by_name}
            yield batch

    # 组输入阶段：把 pred sample 列表转成 HyRankMPNN forward 需要的张量
    def build_model_input(self, pred_sample_list: list[dict], split_name: str) -> dict:
        pred_source_fact_idx_list = []
        sequence_list = []
        answer_idx_list = []
        ent_pred_list = []
        for pred_sample in pred_sample_list:
            sequence = list(pred_sample["triple_idx"])
            for kv_pair in pred_sample["kv_idx"]:
                sequence.extend(kv_pair)
            pred_source_fact_idx_list.append(pred_sample["fact_idx"])
            sequence_list.append(sequence)
            answer_idx_list.append(pred_sample["answer_idx"])
            ent_pred_list.append(self.is_ent_pred(pred_type=pred_sample["pred_type"]))

        fact_df = pd.DataFrame(sequence_list)
        pred_fact_pad = torch.tensor(fact_df.notna().values, dtype=torch.bool)
        pred_fact_idx = torch.tensor(fact_df.fillna(0).values, dtype=torch.long)
        pred_mask = torch.tensor((fact_df == -100).values, dtype=torch.bool)
        pred_fact_idx[pred_fact_idx == -100] = 0
        answer_idx = torch.tensor(answer_idx_list, dtype=torch.long)
        which_pred_ent = torch.tensor(ent_pred_list, dtype=torch.bool)
        which_pred_rel = ~which_pred_ent

        fact_hrt = self.fact_hrt
        fact_kv = self.fact_kv
        if split_name == "train":
            pred_source_fact_idx = torch.tensor(pred_source_fact_idx_list, dtype=torch.long)
            fact_hrt = fact_hrt[~torch.isin(fact_hrt[:, 0], pred_source_fact_idx)]
            fact_kv = fact_kv[~torch.isin(fact_kv[:, 0], pred_source_fact_idx)]

        model_input_by_name = {"pred_fact_idx": pred_fact_idx,
                               "pred_fact_pad": pred_fact_pad,
                               "pred_mask": pred_mask,
                               "answer_idx": answer_idx,
                               "which_pred_ent": which_pred_ent,
                               "which_pred_rel": which_pred_rel,
                               "ent_idx": self.ent_idx,
                               "rel_idx": self.rel_idx,
                               "ent_rel_emb": self.ent_rel_emb,
                               "fact_hrt": fact_hrt,
                               "fact_kv": fact_kv,
                               "num_er": self.num_er,
                               "num_f": self.num_f}
        return model_input_by_name

    # 初始化阶段：全部训练事实构成固定消息图，fact 节点 id 直接用原始 fact_idx
    def get_fhrt_fkv(self) -> tuple[torch.Tensor, torch.Tensor]:
        fact_hrt_list = []
        fact_kv_list = []
        for fact in self.fact_sample["train"]:
            fact_idx = fact["fact_idx"]
            head_idx, rel_idx, tail_idx = fact["triple"]["idx"]
            fact_hrt_list.append([fact_idx, head_idx, rel_idx, tail_idx])
            for k_idx, v_idx in fact["qualifiers"]["idx"]:
                fact_kv_list.append([fact_idx, k_idx, v_idx])
        fact_hrt = torch.tensor(fact_hrt_list, dtype=torch.long)
        fact_kv = torch.zeros((0, 3), dtype=torch.long) if not fact_kv_list else torch.tensor(fact_kv_list, dtype=torch.long)
        return fact_hrt, fact_kv

    # 组输入阶段：valid/test 直接用全训练图；train 用 bool 索引过滤掉本 batch 的源事实
