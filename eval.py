import os
import sys
from tqdm import tqdm

import torch
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    HfArgumentParser,
)
from transformers.trainer import TrainingArguments

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from arguments import DataTrainingArguments, ModelArguments
from utils.io import load_json


def accuracy(predicts: list[str], ground_truths: list[str]):
    score = accuracy_score(predicts, ground_truths)

    return score


def precision_recall_f1(predicts: list[str], ground_truths: list[str]):
    precision, recall, f1, _ = precision_recall_fscore_support(predicts, ground_truths, average="macro")

    result = {
        "f1": f1,
        "precision": precision,
        "recall": recall
    }

    return result


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))

    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    config = AutoConfig.from_pretrained(
        model_args.config_name if model_args.config_name else model_args.model_name_or_path,
        num_labels=7,
        finetuning_task="text-classification",
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
        device_map=model_args.device_map
    )
    config.problem_type = "multi_label_classification"

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        use_fast=model_args.use_fast_tokenizer,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_args.model_name_or_path,
        from_tf=bool(".ckpt" in model_args.model_name_or_path),
        config=config,
        ignore_mismatched_sizes=model_args.ignore_mismatched_sizes,
    )

    benchmark = load_json('/home/namdp/intent_cls/data/benchmark/bm_m8.json')

    predicts, ground_truths = [], []

    for metadata in tqdm(benchmark):
        question = metadata['question']
        intent = metadata['intent']

        ground_truths.append(intent)

        with torch.no_grad():
            inputs = tokenizer(question, return_tensors="pt")

            logits = model(**inputs).logits

            predicted_class_id = logits.argmax().item()

            class_name = config.id2label[predicted_class_id]

            predicts.append(class_name)

    result = precision_recall_f1(predicts, ground_truths)
    result['accuracy'] = accuracy(predicts, ground_truths)

    print(result
          )


if __name__ == '__main__':
    main()
