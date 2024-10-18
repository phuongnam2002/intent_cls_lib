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

from sklearn.metrics import classification_report

from arguments import DataTrainingArguments, ModelArguments
from utils.io import load_json


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))

    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    config_binary = AutoConfig.from_pretrained(
        model_args.config_name if model_args.config_name else model_args.model_binary_name_or_path,
        num_labels=2,
        finetuning_task="text-classification",
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
        device_map=model_args.device_map
    )
    config_binary.problem_type = "multi_label_classification"

    tokenizer_binary = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_binary_name_or_path,
        cache_dir=model_args.cache_dir,
        use_fast=model_args.use_fast_tokenizer,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
    )
    model_binary = AutoModelForSequenceClassification.from_pretrained(
        model_args.model_binary_name_or_path,
        from_tf=bool(".ckpt" in model_args.model_binary_name_or_path),
        config=config_binary,
        ignore_mismatched_sizes=model_args.ignore_mismatched_sizes,
    ).to("cuda")

    config_six = AutoConfig.from_pretrained(
        model_args.config_name if model_args.config_name else model_args.model_six_name_or_path,
        num_labels=6,
        finetuning_task="text-classification",
        cache_dir=model_args.cache_dir,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
        device_map=model_args.device_map
    )
    config_six.problem_type = "multi_label_classification"

    tokenizer_six = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_six_name_or_path,
        cache_dir=model_args.cache_dir,
        use_fast=model_args.use_fast_tokenizer,
        revision=model_args.model_revision,
        token=model_args.token,
        trust_remote_code=model_args.trust_remote_code,
    )
    model_six = AutoModelForSequenceClassification.from_pretrained(
        model_args.model_six_name_or_path,
        from_tf=bool(".ckpt" in model_args.model_six_name_or_path),
        config=config_six,
        ignore_mismatched_sizes=model_args.ignore_mismatched_sizes,
    ).to("cuda")

    benchmark = load_json('data/benchmark/bm_m8.json')

    benchmark_binary = load_json(data_args.test_file)

    predicts_binary, ground_truths_binary, texts = [], [], []

    for i in tqdm(range(0, len(benchmark_binary), 128)):
        questions = []
        for metadata in benchmark_binary[i:i + 128]:
            question = metadata['question']
            intent = metadata['intent']

            ground_truths_binary.append(intent)
            texts.append(question)
            questions.append(question)

        with torch.no_grad():
            inputs = tokenizer_binary(
                questions,
                return_tensors="pt",
                max_length=128,
                padding=True,
                truncation=True).to("cuda")

            logits = model_binary(**inputs).logits

            predicted_class_ids = torch.argmax(logits, dim=1).tolist()

            class_names = [config_binary.id2label[predicted_class_id] for predicted_class_id in predicted_class_ids]

            predicts_binary.extend(class_names)

    predicts, ground_truths = [], []

    for id, metadata in tqdm(enumerate(benchmark)):
        ground_truths.append(metadata['intent'])
        if predicts_binary[id] == "OUT_DOMAIN":
            predicts.append("OTHER")
        else:
            question = metadata['question']

            with torch.no_grad():
                inputs = tokenizer_six(
                    question,
                    return_tensors="pt",
                    max_length=128,
                    padding=True,
                    truncation=True).to("cuda")

                logits = model_six(**inputs).logits

                predicted_class_ids = torch.argmax(logits, dim=1).tolist()

                class_names = [config_six.id2label[predicted_class_id] for predicted_class_id in predicted_class_ids]

                predicts.extend(class_names)

    print(classification_report(ground_truths, predicts, digits=4))


if __name__ == '__main__':
    main()
