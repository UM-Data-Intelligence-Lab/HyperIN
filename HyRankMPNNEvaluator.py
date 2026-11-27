# ====================================================================
# Wikidata + HyRankMPNN 评估器：测试循环与 MRR/Hits
# ====================================================================
import json
from pathlib import Path
import logging

import torch

from debug_utils import IS_DEBUG
from HyRankMPNN import HyRankMPNN
from HyRankMPNNWikidata import Wikidata
from SendEmail import send_email


class HyRankMPNNEvaluator:
    def __init__(self, config: dict, experiment_directory: Path, logger: logging.Logger):
        self.config = config
        self.experiment_directory = experiment_directory
        self.logger = logger
        self.rank_list_per_pred_type = {}

    def reset(self) -> None:
        self.rank_list_per_pred_type = {}

    def run(self) -> None:
        stage_name = "HyRankMPNNEvaluator"
        stage_config = self.config[stage_name]
        stage_directory = self.experiment_directory / stage_name
        stage_directory.mkdir(parents=True, exist_ok=True)
        output_filepath_list = [stage_directory / output_filename for output_filename in stage_config["output_file_list"]]
        if all(output_filepath.exists() for output_filepath in output_filepath_list):
            self.logger.info(f"跳过 {stage_name}：输出已存在")
            return

        data_directory = Path(__file__).resolve().parent / self.config["data_dir"]
        dataset = Wikidata(data_directory=data_directory,
                           sbert_name=self.config["embedding_name"],
                           seed=self.config["seed"])
        checkpoint_path = self.experiment_directory / "HyRankMPNNTrainer" / "best.ckpt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = HyRankMPNN(num_layer=checkpoint["num_layer"], sbert_emb_dim=dataset.ent_rel_emb.shape[1], use_struct_emb=checkpoint.get("use_struct_emb", True))
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device=device)
        model.eval()

        batch_size = min(stage_config["batch_size"], 64) if IS_DEBUG else stage_config["batch_size"]
        self.logger.info(f"开始 {stage_name}：batch_size={batch_size}，debug={IS_DEBUG}")
        self.reset()
        test_total_count = sum(len(pred_type_sample) for pred_type_sample in dataset.pred_sample["test"].values())
        test_loss_sum = 0.0
        test_sample_count = 0
        batch_count = 0
        for test_batch in dataset.sample_batch(split_name="test", batch_size=batch_size):
            test_pred_sample_list = test_batch["pred_sample_list"]
            test_model_input_by_name = test_batch["model_input_by_name"]
            with torch.no_grad():
                test_loss_tensor, test_logits, _, _ = model(**test_model_input_by_name)
            self.accumulate_rank(pred_sample_list=test_pred_sample_list,
                                 logits=test_logits,
                                 answer_idx=test_model_input_by_name["answer_idx"])
            batch_sample_count = len(test_pred_sample_list)
            test_loss_sum = test_loss_sum + float(test_loss_tensor.item()) * batch_sample_count
            test_sample_count = test_sample_count + batch_sample_count
            batch_count = batch_count + 1
            if batch_count % 10 == 0:
                self.logger.info(f"{stage_name} 进度：batch={batch_count}，done={test_sample_count}/{test_total_count}")
        test_loss = test_loss_sum / test_sample_count
        metric_per_pred_type = self.compute_mrr_hits()
        test_position_count = self.position_count_per_pred_type()
        test_metrics = {"debug": IS_DEBUG,
                        "batch_size": batch_size,
                        "batch_count": batch_count,
                        "loss": test_loss,
                        "sample_count": test_sample_count,
                        "position_count": test_position_count,
                        "metric": metric_per_pred_type}
        with open(file=output_filepath_list[0], mode="w", encoding="utf-8") as file:
            json.dump(test_metrics, file, ensure_ascii=False, indent=2)
        self.logger.info(f"完成 {stage_name}：loss={test_loss:.6f}，metric={metric_per_pred_type['overall']}，"
                         f"output={output_filepath_list[0]}")
        overall_metric = metric_per_pred_type["overall"]
        send_email(subject=f"{stage_name} 完成",
                   body=f"实验目录：{self.experiment_directory}\n"
                        f"loss={test_loss:.6f}，sample_count={test_sample_count}\n"
                        f"mrr={overall_metric['mrr']:.6f}，hits@1={overall_metric['hits@1']:.6f}，"
                        f"hits@3={overall_metric['hits@3']:.6f}，hits@10={overall_metric['hits@10']:.6f}")

    def accumulate_rank(self, pred_sample_list: list[dict], logits: torch.Tensor, answer_idx: torch.Tensor) -> None:
        row_idx = torch.arange(answer_idx.shape[0])
        ground_truth_score = logits[row_idx, answer_idx]
        rank_tensor = (logits > ground_truth_score.unsqueeze(dim=1)).sum(dim=1) + 1
        rank_list = rank_tensor.tolist()
        for pred_sample, rank_value in zip(pred_sample_list, rank_list):
            self.rank_list_per_pred_type.setdefault(pred_sample["pred_type"], []).append(int(rank_value))

    def compute_mrr_hits(self) -> dict:
        metric_per_pred_type = {}
        overall_rank_list = []
        for pred_type, rank_list in self.rank_list_per_pred_type.items():
            rank_tensor = torch.tensor(rank_list, dtype=torch.long)
            metric_per_pred_type[pred_type] = self.calculate_mrr_hits(rank_tensor=rank_tensor)
            overall_rank_list.extend(rank_list)
        overall_rank_tensor = torch.tensor(overall_rank_list, dtype=torch.long)
        metric_per_pred_type["overall"] = self.calculate_mrr_hits(rank_tensor=overall_rank_tensor)
        return metric_per_pred_type

    def position_count_per_pred_type(self) -> dict:
        position_count_per_pred_type = {pred_type: len(rank_list)
                                        for pred_type, rank_list in self.rank_list_per_pred_type.items()}
        return position_count_per_pred_type

    @staticmethod
    def calculate_mrr_hits(rank_tensor: torch.Tensor) -> dict:
        rank_float = rank_tensor.float()
        metric_dict = {"count": int(rank_tensor.numel()),
                       "mrr": float((1.0 / rank_float).mean()),
                       "hits@1": float((rank_tensor <= 1).float().mean()),
                       "hits@3": float((rank_tensor <= 3).float().mean()),
                       "hits@10": float((rank_tensor <= 10).float().mean())}
        return metric_dict
