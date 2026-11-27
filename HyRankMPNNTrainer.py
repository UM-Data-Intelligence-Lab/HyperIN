# ====================================================================
# Wikidata + HyRankMPNN 训练器
# ====================================================================
import json
from pathlib import Path
import logging

import torch

from debug_utils import IS_DEBUG
from HyRankMPNN import HyRankMPNN
from HyRankMPNNWikidata import Wikidata
from SendEmail import send_email


class HyRankMPNNTrainer:
    def __init__(self, config: dict, experiment_directory: Path, logger: logging.Logger):
        self.config = config
        self.experiment_directory = experiment_directory
        self.logger = logger

    def run(self) -> None:
        stage_name = "HyRankMPNNTrainer"
        stage_config = self.config[stage_name]
        stage_directory = self.experiment_directory / stage_name
        stage_directory.mkdir(parents=True, exist_ok=True)
        output_filepath_by_name = {output_filename: stage_directory / output_filename
                                   for output_filename in stage_config["output_file_list"]}
        if all(output_filepath.exists() for output_filepath in output_filepath_by_name.values()):
            self.logger.info(f"跳过 {stage_name}：输出已存在")
            return

        data_directory = Path(__file__).resolve().parent / self.config["data_dir"]
        dataset = Wikidata(data_directory=data_directory,
                           sbert_name=self.config["embedding_name"],
                           seed=self.config["seed"])
        num_ent = dataset.num_ent
        num_rel = dataset.num_rel
        sbert_emb_dim = dataset.ent_rel_emb.shape[1]

        batch_size = min(stage_config["batch_size"], 64) if IS_DEBUG else stage_config["batch_size"]
        num_epoch = 1 if IS_DEBUG else stage_config["num_epoch"]
        num_train_step = 1 if IS_DEBUG else stage_config["num_train_step"]
        num_valid_step = 1 if IS_DEBUG else stage_config["num_valid_step"]
        patience = stage_config["early_stop_patience"]
        self.logger.info(f"开始 {stage_name}：batch_size={batch_size}，num_epoch={num_epoch}，"
                         f"num_train_step={num_train_step}，num_valid_step={num_valid_step}，"
                         f"patience={patience}，num_ent={num_ent}，num_rel={num_rel}，debug={IS_DEBUG}")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_config = self.config["HyRankMPNN"]  # dict, 模型超参数段
        model = HyRankMPNN(num_layer=model_config["num_layer"], sbert_emb_dim=sbert_emb_dim, use_struct_emb=model_config["use_struct_emb"])
        model = model.to(device=device)
        optimizer = torch.optim.AdamW(params=model.get_trainable_parameters(),
                                      lr=stage_config["learning_rate"],
                                      weight_decay=stage_config["weight_decay"])
        # 学习率日程：以 num_restart_step 为周期做余弦重启，eta_min 为最低学习率
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=optimizer,
                                                                        T_0=stage_config["num_restart_step"],
                                                                        T_mult=stage_config["num_restart_mult"],
                                                                        eta_min=stage_config["min_learning_rate"])

        min_valid_loss = float("inf")
        best_epoch = -1
        left_patience = patience
        epoch_count = 0

        for epoch in range(num_epoch):
            model.train()
            train_loss_sum = 0.0
            for train_step, train_batch in enumerate(dataset.sample_batch(split_name="train",
                                                                         batch_size=batch_size,
                                                                         num_step=num_train_step)):
                train_pred_sample_list = train_batch["pred_sample_list"]
                train_model_input_by_name = train_batch["model_input_by_name"]
                optimizer.zero_grad()
                train_loss_tensor, _, _, _ = model(**train_model_input_by_name)
                train_loss_tensor.backward()
                torch.nn.utils.clip_grad_norm_(parameters=model.get_trainable_parameters(),
                                               max_norm=stage_config["grad_clip_norm"])
                optimizer.step()
                scheduler.step()
                train_loss = float(train_loss_tensor.item())
                train_loss_sum = train_loss_sum + train_loss
                self.logger.info(f"{stage_name} epoch={epoch} train_step={train_step} "
                                 f"loss={train_loss:.6f} lr={scheduler.get_last_lr()[0]:.6f} "
                                 f"sample={len(train_pred_sample_list)}")
            train_loss = train_loss_sum / num_train_step

            model.eval()
            valid_loss_sum = 0.0
            with torch.no_grad():
                for valid_step, valid_batch in enumerate(dataset.sample_batch(split_name="valid",
                                                                             batch_size=batch_size,
                                                                             num_step=num_valid_step)):
                    valid_pred_sample_list = valid_batch["pred_sample_list"]
                    valid_model_input_by_name = valid_batch["model_input_by_name"]
                    valid_loss_tensor, _, _, _ = model(**valid_model_input_by_name)
                    valid_loss = float(valid_loss_tensor.item())
                    valid_loss_sum = valid_loss_sum + valid_loss
                    self.logger.info(f"{stage_name} epoch={epoch} valid_step={valid_step} "
                                     f"loss={valid_loss:.6f} sample={len(valid_pred_sample_list)}")
            valid_loss = valid_loss_sum / num_valid_step

            checkpoint = {"model_state_dict": model.state_dict(),
                          "optimizer_state_dict": optimizer.state_dict(),
                          "num_layer": model_config["num_layer"],
                          "use_struct_emb": model_config["use_struct_emb"]}
            torch.save(checkpoint, output_filepath_by_name["last.ckpt"])
            if valid_loss < min_valid_loss:
                min_valid_loss = valid_loss
                best_epoch = epoch
                left_patience = patience
                torch.save(checkpoint, output_filepath_by_name["best.ckpt"])
            else:
                left_patience = left_patience - 1

            epoch_count = epoch + 1
            self.logger.info(f"{stage_name} epoch={epoch} summary：train_loss={train_loss:.6f}，"
                             f"valid_loss={valid_loss:.6f}，min_valid_loss={min_valid_loss:.6f}，"
                             f"left_patience={left_patience}")
            if left_patience <= 0:
                self.logger.info(f"{stage_name} 早停：epoch={epoch}，best_epoch={best_epoch}，"
                                 f"best_valid_loss={min_valid_loss:.6f}")
                break

        train_metrics = {"debug": IS_DEBUG,
                         "batch_size": batch_size,
                         "num_epoch": num_epoch,
                         "num_train_step": num_train_step,
                         "num_valid_step": num_valid_step,
                         "early_stop_patience": patience,
                         "num_restart_step": stage_config["num_restart_step"],
                         "num_restart_mult": stage_config["num_restart_mult"],
                         "min_learning_rate": stage_config["min_learning_rate"],
                         "epoch_count": epoch_count,
                         "best_epoch": best_epoch,
                         "best_valid_loss": min_valid_loss,
                         "last_train_loss": train_loss,
                         "last_valid_loss": valid_loss,
                         "num_ent": num_ent,
                         "num_rel": num_rel}
        with open(file=output_filepath_by_name["train_metrics.json"], mode="w", encoding="utf-8") as file:
            json.dump(train_metrics, file, ensure_ascii=False, indent=2)
        self.logger.info(f"完成 {stage_name}：output={list(output_filepath_by_name.values())}")
        send_email(subject=f"{stage_name} 完成",
                   body=f"实验目录：{self.experiment_directory}\n"
                        f"epoch_count={epoch_count}，best_epoch={best_epoch}，"
                        f"best_valid_loss={min_valid_loss:.6f}\n"
                        f"last_train_loss={train_loss:.6f}，last_valid_loss={valid_loss:.6f}")
