# ====================================================================
# Wikidata + HyperIN 入口：候选构建、训练、测试
# ====================================================================
import traceback

from SendEmail import send_email
from HyperINCandidateBuilder import HyperINCandidateBuilder
from HyperINEvaluator import HyperINEvaluator
from HyperINTrainer import HyperINTrainer
from MainWikidataHyRankMPNN import DATASET_NAME, select_config, set_logger, set_seed


def main() -> None:
    config, experiment_directory = select_config()
    logger = set_logger(experiment_directory=experiment_directory)
    logger.info(f"实验目录：{experiment_directory}")
    set_seed(seed=config["seed"])

    try:
        HyperINCandidateBuilder(config=config,
                                experiment_directory=experiment_directory,
                                logger=logger).run()
    except Exception:
        send_email(subject=f"{DATASET_NAME} HyperINCandidateBuilder 失败",
                   body=f"实验目录：{experiment_directory}\n{traceback.format_exc()}")
        raise

    try:
        HyperINTrainer(config=config,
                       experiment_directory=experiment_directory,
                       logger=logger).run()
    except Exception:
        send_email(subject=f"{DATASET_NAME} HyperINTrainer 失败",
                   body=f"实验目录：{experiment_directory}\n{traceback.format_exc()}")
        raise

    try:
        HyperINEvaluator(config=config,
                         experiment_directory=experiment_directory,
                         logger=logger).run()
    except Exception:
        send_email(subject=f"{DATASET_NAME} HyperINEvaluator 失败",
                   body=f"实验目录：{experiment_directory}\n{traceback.format_exc()}")
        raise


if __name__ == "__main__":
    main()
