# ====================================================================
# Wikidata + HyRankMPNN 入口：配置、日志、训练器、评估器
# ====================================================================
import logging
import random
import traceback
from datetime import datetime
from pathlib import Path

import torch
import yaml

from debug_utils import IS_DEBUG
from HyRankMPNNEvaluator import HyRankMPNNEvaluator
from HyRankMPNNTrainer import HyRankMPNNTrainer
from SendEmail import send_email

ROOT = Path(__file__).resolve().parent
DATASET_NAME = "WD50K66"


# 配置阶段：读取 default_config，生成新的 config_<timestamp>.yaml 与运行目录
def select_config() -> tuple[dict, Path]:
    default_config_path = ROOT / "default_config.yaml"
    with open(file=default_config_path, mode="r", encoding="utf-8") as file:
        default_config = yaml.safe_load(file)
    config = default_config[DATASET_NAME]
    dataset_directory = ROOT / DATASET_NAME
    dataset_directory.mkdir(parents=True, exist_ok=True)
    config_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_filepath = dataset_directory / f"config_{config_timestamp}.yaml"
    experiment_directory = dataset_directory / f"config_{config_timestamp}"
    if config_filepath.exists() or experiment_directory.exists():
        raise RuntimeError(f"config 时间戳冲突：{config_filepath}")
    experiment_directory.mkdir(parents=True, exist_ok=True)
    config_text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    config_filepath.write_text(config_text, encoding="utf-8")
    return config, experiment_directory


# 运行阶段：日志同时写终端和 run.log，append-only
def set_logger(experiment_directory: Path) -> logging.Logger:
    logger = logging.getLogger("wikidata_hyrankmpnn")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(experiment_directory / "run.log", mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    config, experiment_directory = select_config()
    logger = set_logger(experiment_directory=experiment_directory)
    logger.info(f"实验目录：{experiment_directory}，IS_DEBUG={IS_DEBUG}")
    set_seed(seed=config["seed"])
    try:
        HyRankMPNNTrainer(config=config,
                          experiment_directory=experiment_directory,
                          logger=logger).run()
    except Exception:
        send_email(subject=f"{DATASET_NAME} HyRankMPNNTrainer 失败",
                   body=f"实验目录：{experiment_directory}\n{traceback.format_exc()}")
        raise

    try:
        HyRankMPNNEvaluator(config=config,
                            experiment_directory=experiment_directory,
                            logger=logger).run()
    except Exception:
        send_email(subject=f"{DATASET_NAME} HyRankMPNNEvaluator 失败",
                   body=f"实验目录：{experiment_directory}\n{traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main()
