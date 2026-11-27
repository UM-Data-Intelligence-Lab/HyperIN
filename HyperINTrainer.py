# ====================================================================
# HyperIN 训练器：冻结 Qwen3，只训练外部 token 的 K/V 投影
# ====================================================================
import json
from contextlib import nullcontext
from pathlib import Path
import logging

import torch

from debug_utils import IS_DEBUG
from HyperIN import HyperIN
from HyperINWikidata import HyperINWikidata
from SendEmail import send_email


class HyperINTrainer:
    def __init__(self, config: dict, experiment_directory: Path, logger: logging.Logger):
        self.config = config
        self.experiment_directory = experiment_directory
        self.logger = logger

    def run(self) -> None:
        stage_name = "HyperINTrainer"
        stage_config = self.config[stage_name]
        stage_directory = self.experiment_directory / stage_name
        stage_directory.mkdir(parents=True, exist_ok=True)
        last_checkpoint_path = stage_directory / "last.ckpt"
        best_checkpoint_path = stage_directory / "best.ckpt"
        metric_filepath = stage_directory / "train_metrics.json"
        if last_checkpoint_path.exists() and metric_filepath.exists():
            self.logger.info(f"跳过 {stage_name}：输出已存在")
            return

        data_directory = self.config["data_dir"]
        llm_name = stage_config["debug_llm_name"] if IS_DEBUG else stage_config["llm_name"]
        batch_size = min(stage_config["batch_size"], 8) if IS_DEBUG else stage_config["batch_size"]
        num_epoch = 1 if IS_DEBUG else stage_config["num_epoch"]
        num_train_step = 1 if IS_DEBUG else stage_config["num_train_step"]
        num_valid_step = 1 if IS_DEBUG else stage_config["num_valid_step"]
        patience = stage_config["early_stop_patience"]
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
        model = model.to(device=device)
        if stage_config["gradient_checkpointing"]:
            model.llm.gradient_checkpointing_enable()
        optimizer = torch.optim.AdamW(params=model.get_trainable_parameters(),
                                      lr=stage_config["learning_rate"],
                                      weight_decay=stage_config["weight_decay"])
        trainable_parameter_count = sum(parameter.numel() for parameter in model.get_trainable_parameters())
        self.logger.info(f"开始 {stage_name}：llm={llm_name}，batch_size={batch_size}，"
                         f"num_epoch={num_epoch}，num_train_step={num_train_step}，num_valid_step={num_valid_step}，"
                         f"patience={patience}，num_train_sample={dataset.num_train_sample}，"
                         f"num_valid_sample={dataset.num_valid_sample}，trainable_parameter_count={trainable_parameter_count}，"
                         f"device={device}，debug={IS_DEBUG}")

        min_valid_loss = float("inf")
        best_epoch = -1
        left_patience = patience
        epoch_count = 0
        last_train_loss = 0.0
        last_valid_loss = 0.0
        for epoch in range(num_epoch):
            model.train()
            train_loss_sum = 0.0
            for train_step, train_batch in enumerate(dataset.sample_batch(split_name="train",
                                                                         batch_size=batch_size,
                                                                         num_step=num_train_step)):
                model_input_by_name = train_batch["model_input_by_name"]
                optimizer.zero_grad(set_to_none=True)
                autocast_context = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
                with autocast_context:
                    output = model(**model_input_by_name)
                    loss = output.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters=model.get_trainable_parameters(),
                                               max_norm=stage_config["grad_clip_norm"])
                optimizer.step()
                last_train_loss = float(loss.item())
                train_loss_sum = train_loss_sum + last_train_loss
                self.logger.info(f"{stage_name} epoch={epoch} step={train_step} loss={last_train_loss:.6f} "
                                 f"sample={len(train_batch['pred_sample_list'])}")
                if stage_config["save_step_interval"] > 0 and (train_step + 1) % stage_config["save_step_interval"] == 0:
                    step_checkpoint_path = stage_directory / f"step_{train_step + 1:08d}.ckpt"
                    model.save_checkpoint(filepath=step_checkpoint_path)
            train_loss = train_loss_sum / num_train_step

            model.eval()
            valid_loss_sum = 0.0
            with torch.no_grad():
                for valid_step, valid_batch in enumerate(dataset.sample_batch(split_name="valid",
                                                                             batch_size=batch_size,
                                                                             num_step=num_valid_step)):
                    model_input_by_name = valid_batch["model_input_by_name"]
                    autocast_context = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
                    with autocast_context:
                        output = model(**model_input_by_name)
                    last_valid_loss = float(output.loss.item())
                    valid_loss_sum = valid_loss_sum + last_valid_loss
                    if valid_step % 10 == 0:
                        self.logger.info(f"{stage_name} epoch={epoch} valid_step={valid_step} loss={last_valid_loss:.6f}")
            valid_loss = valid_loss_sum / num_valid_step

            model.save_checkpoint(filepath=last_checkpoint_path)
            if valid_loss < min_valid_loss:
                min_valid_loss = valid_loss
                best_epoch = epoch
                left_patience = patience
                model.save_checkpoint(filepath=best_checkpoint_path)
            else:
                left_patience = left_patience - 1

            epoch_count = epoch + 1
            self.logger.info(f"{stage_name} epoch={epoch} summary：train_loss={train_loss:.6f}，"
                             f"valid_loss={valid_loss:.6f}，min_valid_loss={min_valid_loss:.6f}，left_patience={left_patience}")
            if left_patience <= 0:
                self.logger.info(f"{stage_name} 早停：epoch={epoch}，best_epoch={best_epoch}，"
                                 f"best_valid_loss={min_valid_loss:.6f}")
                break

        train_metric = {"debug": IS_DEBUG,
                        "llm_name": llm_name,
                        "device": str(device),
                        "batch_size": batch_size,
                        "num_epoch": num_epoch,
                        "num_train_step": num_train_step,
                        "num_valid_step": num_valid_step,
                        "early_stop_patience": patience,
                        "num_train_sample": dataset.num_train_sample,
                        "num_valid_sample": dataset.num_valid_sample,
                        "trainable_parameter_count": trainable_parameter_count,
                        "epoch_count": epoch_count,
                        "best_epoch": best_epoch,
                        "best_valid_loss": min_valid_loss,
                        "last_train_loss": last_train_loss,
                        "last_valid_loss": last_valid_loss}
        with open(file=metric_filepath, mode="w", encoding="utf-8") as file:
            json.dump(train_metric, file, ensure_ascii=False, indent=2)
        self.logger.info(f"完成 {stage_name}：best_valid_loss={min_valid_loss:.6f}，output={last_checkpoint_path}")
        send_email(subject=f"{stage_name} 完成",
                   body=f"实验目录：{self.experiment_directory}\n"
                        f"llm={llm_name}，epoch_count={epoch_count}，best_epoch={best_epoch}，"
                        f"best_valid_loss={min_valid_loss:.6f}")
