# ====================================================================
# HyperIN 评估器：生成候选名称并前移，按名称位置计算 MRR/Hits
# ====================================================================
import json
import re
from pathlib import Path
import logging

import torch

from debug_utils import IS_DEBUG
from HyperIN import HyperIN
from HyperINWikidata import HyperINWikidata
from SendEmail import send_email


class HyperINEvaluator:
    def __init__(self, config: dict, experiment_directory: Path, logger: logging.Logger):
        self.config = config
        self.experiment_directory = experiment_directory
        self.logger = logger
        self.rank_list_per_pred_type = {}
        self.baseline_rank_list_per_pred_type = {}
        self.covered_rank_list = []
        self.covered_baseline_rank_list = []
        self.name_pattern_dict = {}

    def run(self) -> None:
        stage_name = "HyperINEvaluator"
        stage_config = self.config[stage_name]
        stage_directory = self.experiment_directory / stage_name
        stage_directory.mkdir(parents=True, exist_ok=True)
        metric_filepath = stage_directory / "metrics.json"
        if metric_filepath.exists():
            self.logger.info(f"跳过 {stage_name}：输出已存在")
            return

        data_directory = self.config["data_dir"]
        llm_name = stage_config["debug_llm_name"] if IS_DEBUG else stage_config["llm_name"]
        batch_size = min(stage_config["batch_size"], 8) if IS_DEBUG else stage_config["batch_size"]
        max_new_tokens = min(stage_config["max_new_tokens"], 16) if IS_DEBUG else stage_config["max_new_tokens"]
        dataset = HyperINWikidata(data_directory=data_directory,
                                  sbert_name=self.config["embedding_name"],
                                  tokenizer_name=llm_name,
                                  seed=self.config["seed"],
                                  prompt_candidate_count=stage_config["prompt_candidate_count"],
                                  answer_name_count=stage_config["answer_name_count"],
                                  neighbor_token_count=stage_config["neighbor_token_count"],
                                  max_prompt_length=stage_config["max_prompt_length"],
                                  max_answer_length=stage_config["max_answer_length"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = HyperIN(llm_name=llm_name,
                        external_dim=dataset.external_dim,
                        attention_implementation=stage_config["attention_implementation"])
        checkpoint_path = self.experiment_directory / "HyperINTrainer" / "best.ckpt"
        model.load_checkpoint(filepath=checkpoint_path)
        model = model.to(device=device)
        model.eval()

        self.logger.info(f"开始 {stage_name}：llm={llm_name}，batch_size={batch_size}，"
                         f"max_new_tokens={max_new_tokens}，device={device}，debug={IS_DEBUG}")
        batch_count = 0
        sample_count = 0
        covered_count = 0
        for test_batch in dataset.sample_batch(split_name="test", batch_size=batch_size):
            model_input_by_name = test_batch["model_input_by_name"]
            generated_id = model.generate(instruct_id=model_input_by_name["instruct_id"],
                                          instruct_pad=model_input_by_name["instruct_pad"],
                                          query_id=model_input_by_name["query_id"],
                                          query_pad=model_input_by_name["query_pad"],
                                          candidate_id=model_input_by_name["candidate_id"],
                                          candidate_pad=model_input_by_name["candidate_pad"],
                                          external_fact_emb=model_input_by_name["external_fact_emb"],
                                          external_fact_pad=model_input_by_name["external_fact_pad"],
                                          external_ent_emb=model_input_by_name["external_ent_emb"],
                                          external_ent_pad=model_input_by_name["external_ent_pad"],
                                          external_rel_emb=model_input_by_name["external_rel_emb"],
                                          external_rel_pad=model_input_by_name["external_rel_pad"],
                                          max_new_tokens=max_new_tokens,
                                          eos_token_id=dataset.tokenizer.eos_token_id,
                                          pad_token_id=dataset.tokenizer.pad_token_id)
            generated_text_list = dataset.tokenizer.batch_decode(generated_id, skip_special_tokens=True)
            for record, generated_text in zip(test_batch["pred_sample_list"], generated_text_list):
                rerank_rank, baseline_rank, covered = self.accumulate_rank(record=record,
                                                                           generated_text=generated_text,
                                                                           dataset=dataset)
                pred_type = record["pred_type"]
                self.rank_list_per_pred_type.setdefault(pred_type, []).append(rerank_rank)
                self.baseline_rank_list_per_pred_type.setdefault(pred_type, []).append(baseline_rank)
                if covered:
                    self.covered_rank_list.append(rerank_rank)
                    self.covered_baseline_rank_list.append(baseline_rank)
                    covered_count = covered_count + 1
                sample_count = sample_count + 1
            batch_count = batch_count + 1
            if batch_count % 10 == 0:
                self.logger.info(f"{stage_name} 进度：batch={batch_count}，sample={sample_count}")
            if IS_DEBUG and batch_count >= 2:
                break

        rerank_metric = self.compute_mrr_hits(rank_list_per_pred_type=self.rank_list_per_pred_type)
        baseline_metric = self.compute_mrr_hits(rank_list_per_pred_type=self.baseline_rank_list_per_pred_type)
        covered_metric = self.calculate_mrr_hits(rank_tensor=torch.tensor(self.covered_rank_list, dtype=torch.long))
        covered_baseline_metric = self.calculate_mrr_hits(rank_tensor=torch.tensor(self.covered_baseline_rank_list,
                                                                                   dtype=torch.long))
        test_metric = {"debug": IS_DEBUG,
                       "llm_name": llm_name,
                       "batch_size": batch_size,
                       "max_new_tokens": max_new_tokens,
                       "batch_count": batch_count,
                       "sample_count": sample_count,
                       "covered_count": covered_count,
                       "coverage": covered_count / sample_count,
                       "rerank": rerank_metric,
                       "baseline": baseline_metric,
                       "covered": {"rerank": covered_metric, "baseline": covered_baseline_metric}}
        with open(file=metric_filepath, mode="w", encoding="utf-8") as file:
            json.dump(test_metric, file, ensure_ascii=False, indent=2)
        self.logger.info(f"完成 {stage_name}：rerank={rerank_metric['overall']}，"
                         f"baseline={baseline_metric['overall']}，coverage={covered_count / sample_count:.6f}，"
                         f"output={metric_filepath}")
        send_email(subject=f"{stage_name} 完成",
                   body=f"实验目录：{self.experiment_directory}\n"
                        f"sample_count={sample_count}，coverage={covered_count / sample_count:.6f}\n"
                        f"rerank_mrr={rerank_metric['overall']['mrr']:.6f}，"
                        f"rerank_hits@10={rerank_metric['overall']['hits@10']:.6f}\n"
                        f"baseline_mrr={baseline_metric['overall']['mrr']:.6f}，"
                        f"baseline_hits@10={baseline_metric['overall']['hits@10']:.6f}")

    def get_name_pattern(self, pred_type: str, dataset: HyperINWikidata) -> re.Pattern:
        name_type = "entity" if dataset.is_ent_pred(pred_type=pred_type) else "relation"
        if name_type not in self.name_pattern_dict:
            name_list = dataset.ent_name_list if name_type == "entity" else dataset.rel_name_list
            name_list = sorted(set(name_list), key=len, reverse=True)
            reg_parts = [re.escape(name) for name in name_list]
            pattern = re.compile(r'(?<!\S)(' + "|".join(reg_parts) + r')(?!\S)')
            self.name_pattern_dict[name_type] = pattern
        name_pattern = self.name_pattern_dict[name_type]
        return name_pattern

    def get_ordered_name(self, generated_text: str, pred_type: str, dataset: HyperINWikidata) -> list[str]:
        pattern = self.get_name_pattern(pred_type=pred_type, dataset=dataset)
        name_list = []
        name_set = set()
        for hit in pattern.finditer(generated_text):
            name = hit.group(1)
            if name not in name_set:
                name_set.add(name)
                name_list.append(name)
        return name_list

    def accumulate_rank(self, record: dict, generated_text: str, dataset: HyperINWikidata) -> tuple[int, int, bool]:
        candidate_name_list = dataset.get_unique_candidate_name(record=record)
        candidate_key_dict = {name.casefold(): name for name in candidate_name_list}
        ordered_name_list = self.get_ordered_name(generated_text=generated_text,
                                                  pred_type=record["pred_type"],
                                                  dataset=dataset)
        generated_name_list = []
        generated_key_set = set()
        for name in ordered_name_list:
            name_key = name.casefold()
            if name_key in candidate_key_dict and name_key not in generated_key_set:
                generated_key_set.add(name_key)
                generated_name_list.append(candidate_key_dict[name_key])
        final_name_list = generated_name_list + [name for name in candidate_name_list
                                                 if name.casefold() not in generated_key_set]
        final_key_list = [name.casefold() for name in final_name_list]
        answer_name = dataset.get_name(record["answer"]["idx"])
        answer_key = answer_name.casefold()
        baseline_rank = int(record["answer_rank"])
        covered = baseline_rank <= len(record["candidate_idx"])
        if answer_key in final_key_list:
            rerank_rank = final_key_list.index(answer_key) + 1
        else:
            rerank_rank = baseline_rank
        return rerank_rank, baseline_rank, covered

    def compute_mrr_hits(self, rank_list_per_pred_type: dict[str, list[int]]) -> dict:
        metric_per_pred_type = {}
        overall_rank_list = []
        for pred_type, rank_list in rank_list_per_pred_type.items():
            rank_tensor = torch.tensor(rank_list, dtype=torch.long)
            metric_per_pred_type[pred_type] = self.calculate_mrr_hits(rank_tensor=rank_tensor)
            overall_rank_list.extend(rank_list)
        overall_rank_tensor = torch.tensor(overall_rank_list, dtype=torch.long)
        metric_per_pred_type["overall"] = self.calculate_mrr_hits(rank_tensor=overall_rank_tensor)
        return metric_per_pred_type

    @staticmethod
    def calculate_mrr_hits(rank_tensor: torch.Tensor) -> dict:
        if rank_tensor.numel() == 0:
            metric_dict = {"count": 0,
                           "mrr": 0.0,
                           "hits@1": 0.0,
                           "hits@3": 0.0,
                           "hits@10": 0.0}
            return metric_dict
        rank_float = rank_tensor.float()
        metric_dict = {"count": int(rank_tensor.numel()),
                       "mrr": float((1.0 / rank_float).mean()),
                       "hits@1": float((rank_tensor <= 1).float().mean()),
                       "hits@3": float((rank_tensor <= 3).float().mean()),
                       "hits@10": float((rank_tensor <= 10).float().mean())}
        return metric_dict
