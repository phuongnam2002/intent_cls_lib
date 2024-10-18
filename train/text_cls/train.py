import os
import sys
import torch
import wandb

from transformers import (
    set_seed,
    HfArgumentParser,
    TrainingArguments
)

from components.arguments.text_cls import DataTrainingArguments, ModelArguments
from trainers.text_cls import TextCLSTrainer
from components.dataset.text_cls import TextCLSDataset
from utils.utils import MODEL_CLASSES, MODEL_PATH_MAP, LABEL_TO_IDS, load_tokenizer, logger


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))

    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    data_args.benchmark_file_paths = [
        "/data/text_cls/benchmark/bm.jsonl"
    ]

    set_seed(data_args.random_seed)

    # Pre Setup
    model_args.device_map = "cuda" if torch.cuda.is_available() else "cpu"
    data_args.use_vitokenizer = True if "vietnamese" in model_args.model_type else False

    # Load tokenizer and model
    model_args.model_name_or_path = MODEL_PATH_MAP[model_args.model_type]

    tokenizer = load_tokenizer(model_args)
    config_class, model_class, _ = MODEL_CLASSES[model_args.model_type]

    model_config = config_class.from_pretrained(
        model_args.model_name_or_path
    )

    model_args.hidden_size = model_config.hidden_size
    model_args.max_seq_length = 256 if model_config.max_position_embeddings >= 514 else 512
    model_args.num_labels = len(LABEL_TO_IDS)

    if model_args.pretrained:
        model = model_class.from_pretrained(
            model_args.pretrained_path,
            torch_dtype=model_args.compute_dtype,
            device_map=model_args.device_map,
            args=model_args,
        )
    else:
        model = model_class.from_pretrained(
            model_args.model_name_or_path,
            torch_dtype=model_args.compute_dtype,
            config=model_config,
            device_map=model_args.device_map,
            args=model_args,
        )

    if model_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    logger.info(model)
    logger.info(model.dtype)
    logger.info("Vocab size: {}".format(len(tokenizer)))

    # Load data
    train_dataset = TextCLSDataset(data_args, tokenizer)

    trainer = TextCLSTrainer(
        data_args=data_args,
        model_args=model_args,
        model=model,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )

    import statistics

    results = trainer.evaluate_on_benchmark()
    for k, v in results.items():
        results[k] = statistics.mean(v)

    print(results)

    if model_args.do_train:
        # Check if parameter passed or if set within environ
        model_args.use_wandb = len(model_args.wandb_project) > 0 or (
                "WANDB_PROJECT" in os.environ and len(os.environ["WANDB_PROJECT"]) > 0
        )
        # Only overwrite environ if wandb param passed
        if len(model_args.wandb_project) > 0:
            os.environ["WANDB_PROJECT"] = model_args.wandb_project
        if len(model_args.wandb_watch) > 0:
            os.environ["WANDB_WATCH"] = model_args.wandb_watch
        if len(model_args.wandb_log_model) > 0:
            os.environ["WANDB_LOG_MODEL"] = model_args.wandb_log_model

        wandb.init(
            project=model_args.wandb_project,
            name=model_args.wandb_run_name,
            config=vars(model_args)
        )

        trainer.train()


if __name__ == "__main__":
    main()
