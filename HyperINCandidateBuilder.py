# ====================================================================
# HyperIN 候选构建：用 HyRankMPNN 给每个 pred sample 写回 top-k 候选
# ====================================================================
import json
import os
from pathlib import Path
import logging

import torch

from HyRankMPNN import HyRankMPNN
from HyRankMPNNWikidata import Wikidata


SPLIT_NAME_LIST = ["train", "valid", "test"]


class HyperINCandidateBuilder:
    def __init__(self, config: dict, experiment_directory: Path, logger: logging.Logger):
        self.config = config
        self.experiment_directory = experiment_directory
        self.logger = logger
        self.stage_name = "HyperINCandidateBuilder"
        self.stage_config = self.config[self.stage_name]
        self.stage_directory = self.experiment_directory / self.stage_name
        self.data_directory = Path(__file__).resolve().parent / self.config["data_dir"]
        self.candidate_count = self.stage_config["candidate_count"]
        self.batch_size = self.stage_config["batch_size"]
        self.signature_filepath = self.data_directory / "cache" / "hyperin_candidate_signature.json"
        self.struct_fact_emb_filepath = self.data_directory / "struct_fact_emb.pth"
        self.struct_ent_rel_emb_filepath = self.data_directory / "struct_ent_rel_emb.pth"

    def run(self) -> None:
        self.stage_directory.mkdir(parents=True, exist_ok=True)
        checkpoint_path = Path(self.stage_config["hyrank_checkpoint"])
        if not checkpoint_path.is_absolute():
            # 相对路径按项目根目录解析，便于跨实验目录复用同一份 HyRank checkpoint
            checkpoint_path = Path(__file__).resolve().parent / checkpoint_path
        expected_signature = {"hyrank_checkpoint": str(checkpoint_path),
                              "checkpoint_mtime": checkpoint_path.stat().st_mtime,
                              "embedding_name": self.config["embedding_name"],
                              "candidate_count": self.candidate_count,
                              "split_name_list": list(SPLIT_NAME_LIST)}
        if self.signature_is_valid(expected_signature=expected_signature):
            self.logger.info(f"跳过 {self.stage_name}：候选字段已存在且签名一致")
            return

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dataset = Wikidata(data_directory=self.data_directory,
                           sbert_name=self.config["embedding_name"],
                           seed=self.config["seed"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = HyRankMPNN(num_layer=checkpoint["num_layer"], sbert_emb_dim=dataset.ent_rel_emb.shape[1], use_struct_emb=checkpoint.get("use_struct_emb", True))
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device=device)
        model.eval()
        self.save_struct_embedding(dataset=dataset, model=model)

        self.logger.info(f"开始 {self.stage_name}：candidate_count={self.candidate_count}，"
                         f"batch_size={self.batch_size}，checkpoint={checkpoint_path}")
        split_metric = {}
        for split_name in SPLIT_NAME_LIST:
            split_metric[split_name] = self.build_split(split_name=split_name,
                                                        dataset=dataset,
                                                        model=model)
        build_metric = {"candidate_count": self.candidate_count,
                        "split": split_metric}
        metric_filepath = self.stage_directory / "build_metrics.json"
        with open(file=metric_filepath, mode="w", encoding="utf-8") as file:
            json.dump(build_metric, file, ensure_ascii=False, indent=2)
        self.write_signature(expected_signature=expected_signature)
        self.logger.info(f"完成 {self.stage_name}：metric={build_metric}，output={metric_filepath}")

    def save_struct_embedding(self, dataset: Wikidata, model: HyRankMPNN) -> None:
        if not model.use_struct_emb:
            # 纯 decoder 版本没有结构分支，不产出 struct 向量；HyperIN 阶段依赖这两个文件
            self.logger.info(f"跳过 {self.stage_name} 的结构向量：模型未使用 encoder")
            return
        device = next(model.parameters()).device
        fact_hrt = dataset.fact_hrt.to(device)
        fact_kv = dataset.fact_kv.to(device)
        with torch.no_grad():
            struct_fact_emb, struct_ent_rel_emb = model.encoder(fact_hrt=fact_hrt,
                                                                fact_kv=fact_kv,
                                                                num_er=dataset.num_er,
                                                                num_f=dataset.num_f)
        self.save_tensor_dict(filepath=self.struct_fact_emb_filepath, tensor=struct_fact_emb)
        self.save_tensor_dict(filepath=self.struct_ent_rel_emb_filepath, tensor=struct_ent_rel_emb)
        self.logger.info(f"{self.stage_name} 已写出 struct embedding："
                         f"fact={tuple(struct_fact_emb.shape)}，ent_rel={tuple(struct_ent_rel_emb.shape)}")

    def save_tensor_dict(self, filepath: Path, tensor: torch.Tensor) -> None:
        temp_filepath = filepath.with_name(filepath.name + ".tmp")
        torch.save({self.config["embedding_name"]: tensor.cpu()}, temp_filepath)
        os.replace(temp_filepath, filepath)

    def build_split(self, split_name: str, dataset: Wikidata, model: HyRankMPNN) -> dict:
        split_directory = self.data_directory / split_name
        record_per_pred_type = {}
        record_per_fact = {}
        for filepath in sorted(split_directory.glob("pred_*.jsonl")):
            with open(file=filepath, mode="r", encoding="utf-8") as file:
                for line in file:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    pred_type = record["pred_type"]
                    record_per_pred_type.setdefault(pred_type, []).append(record)
                    record_per_fact.setdefault(record["fact_idx"], []).append(record)

        batch_record_list = []
        batch_count = 0
        sample_count = 0
        covered_count = 0
        answer_rank_sum = 0
        total_sample_count = sum(len(record_list) for record_list in record_per_pred_type.values())
        for fact_idx, fact_record_list in record_per_fact.items():
            if batch_record_list and len(batch_record_list) + len(fact_record_list) > self.batch_size:
                metric = self.fill_candidate(batch_record_list=batch_record_list,
                                             split_name=split_name,
                                             dataset=dataset,
                                             model=model)
                sample_count = sample_count + metric["sample_count"]
                covered_count = covered_count + metric["covered_count"]
                answer_rank_sum = answer_rank_sum + metric["answer_rank_sum"]
                batch_count = batch_count + 1
                batch_record_list = []
                if batch_count % 20 == 0:
                    self.logger.info(f"{self.stage_name} {split_name} 进度：batch={batch_count}，"
                                     f"sample={sample_count}/{total_sample_count}")
            batch_record_list.extend(fact_record_list)
        if batch_record_list:
            metric = self.fill_candidate(batch_record_list=batch_record_list,
                                         split_name=split_name,
                                         dataset=dataset,
                                         model=model)
            sample_count = sample_count + metric["sample_count"]
            covered_count = covered_count + metric["covered_count"]
            answer_rank_sum = answer_rank_sum + metric["answer_rank_sum"]
            batch_count = batch_count + 1

        self.write_split(record_per_pred_type=record_per_pred_type, split_directory=split_directory)
        split_metric = {"sample_count": sample_count,
                        "batch_count": batch_count,
                        "covered_count": covered_count,
                        "coverage": covered_count / sample_count,
                        "mean_answer_rank": answer_rank_sum / sample_count}
        self.logger.info(f"{self.stage_name} {split_name} 完成：{split_metric}")
        return split_metric

    def fill_candidate(self, batch_record_list: list[dict], split_name: str,
                       dataset: Wikidata, model: HyRankMPNN) -> dict:
        pred_sample_list = []
        for record in batch_record_list:
            pred_sample_list.append({"fact_idx": record["fact_idx"],
                                     "pred_type": record["pred_type"],
                                     "triple_idx": record["triple"]["idx"],
                                     "kv_idx": record["qualifiers"]["idx"],
                                     "answer_idx": record["answer"]["idx"]})
        model_input_by_name = dataset.build_model_input(pred_sample_list=pred_sample_list, split_name=split_name)
        with torch.no_grad():
            _, logits, _, _ = model(**model_input_by_name)

        num_ent = dataset.num_ent
        num_rel = dataset.num_rel
        sample_count = 0
        covered_count = 0
        answer_rank_sum = 0
        for row, record in enumerate(batch_record_list):
            answer_idx = record["answer"]["idx"]
            is_ent_pred = dataset.is_ent_pred(pred_type=record["pred_type"])
            if is_ent_pred:
                candidate_score = logits[row, :num_ent]
                candidate_idx = torch.topk(candidate_score, k=min(self.candidate_count, num_ent)).indices
            else:
                candidate_score = logits[row, num_ent:num_ent + num_rel]
                candidate_idx = torch.topk(candidate_score, k=min(self.candidate_count, num_rel)).indices + num_ent
            answer_rank = int((logits[row] > logits[row, answer_idx]).sum().item()) + 1
            record["candidate_idx"] = candidate_idx.tolist()
            record["answer_rank"] = answer_rank
            sample_count = sample_count + 1
            answer_rank_sum = answer_rank_sum + answer_rank
            if answer_rank <= self.candidate_count:
                covered_count = covered_count + 1
        metric = {"sample_count": sample_count,
                  "covered_count": covered_count,
                  "answer_rank_sum": answer_rank_sum}
        return metric

    def write_split(self, record_per_pred_type: dict[str, list[dict]], split_directory: Path) -> None:
        for pred_type, record_list in record_per_pred_type.items():
            record_list.sort(key=lambda record: record["sample_idx"])
            filepath = split_directory / f"pred_{pred_type}.jsonl"
            temp_filepath = filepath.with_name(filepath.name + ".tmp")
            with open(file=temp_filepath, mode="w", encoding="utf-8") as file:
                for record in record_list:
                    file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            os.replace(temp_filepath, filepath)

    def signature_is_valid(self, expected_signature: dict) -> bool:
        if not self.signature_filepath.exists():
            return False
        if not self.struct_fact_emb_filepath.exists() or not self.struct_ent_rel_emb_filepath.exists():
            return False
        with open(file=self.signature_filepath, mode="r", encoding="utf-8") as file:
            signature = json.load(file)
        if signature != expected_signature:
            return False
        for split_name in SPLIT_NAME_LIST:
            split_directory = self.data_directory / split_name
            for filepath in sorted(split_directory.glob("pred_*.jsonl")):
                with open(file=filepath, mode="r", encoding="utf-8") as file:
                    for line in file:
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        if "candidate_idx" not in record or "answer_rank" not in record:
                            return False
                        break
        return True

    def write_signature(self, expected_signature: dict) -> None:
        self.signature_filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(file=self.signature_filepath, mode="w", encoding="utf-8") as file:
            json.dump(expected_signature, file, ensure_ascii=False, indent=2)
