import wandb
import torch
import statistics
import numpy as np
from tqdm import tqdm
from typing import Optional
from lion_pytorch import Lion
from tqdm.auto import tqdm, trange
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizer
from transformers.optimization import get_scheduler
from transformers.trainer_pt_utils import get_parameter_names

from components.arguments.text_cls import DataTrainingArguments, ModelArguments
from components.dataset.text_cls import TextCLSDataset
from components.dataset.text_cls.convert_text_to_features import convert_text_to_features
from utils.early_stopping import EarlyStopping
from utils.io import load_jsonl
from utils.metrics import accuracy, f1, precision, recall
from utils.utils import logger, IDS_TO_LABEL


class TextCLSTrainer:
    def __init__(
            self,
            data_args: DataTrainingArguments,
            model_args: ModelArguments,
            model: torch.nn.Module,
            train_dataset: Optional[TextCLSDataset] = None,
            tokenizer: Optional[PreTrainedTokenizer] = None
    ):
        self.data_args = data_args
        self.model_args = model_args

        self.model = model
        self.tokenizer = tokenizer

        self.train_dataset = train_dataset

    def train(self):
        train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.model_args.train_batch_size,
            drop_last=self.model_args.dataloader_drop_last,
            num_workers=self.model_args.dataloader_num_workers,
            pin_memory=self.model_args.dataloader_pin_memory,
        )

        if self.model_args.max_steps > 0:
            t_total = self.model_args.max_steps
            self.model_args.num_train_epochs = (
                    self.model_args.max_steps
                    // (len(train_dataloader) // self.model_args.gradient_accumulation_steps)
                    + 1
            )
        else:
            t_total = (
                    len(train_dataloader)
                    // self.model_args.gradient_accumulation_steps
                    * self.model_args.num_train_epochs
            )

        # Prepare optimizer and schedule (linear warmup and decay)
        optimizer = self.get_optimizer()

        scheduler = get_scheduler(
            self.model_args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=self.model_args.warmup_steps,
            num_training_steps=t_total,
        )

        # Train!
        logger.info("***** Running training *****")
        logger.info("  Num examples = %d", len(self.train_dataset))
        logger.info("  Num Epochs = %d", self.model_args.num_train_epochs)
        logger.info("  Total train batch size = %d", self.model_args.train_batch_size)
        logger.info(
            "  Gradient Accumulation steps = %d", self.model_args.gradient_accumulation_steps
        )
        logger.info("  Total optimization steps = %d", t_total)
        logger.info("  Logging steps = %d", self.model_args.logging_steps)
        logger.info("  Save steps = %d", self.model_args.save_steps)
        logger.info("  Learning Rate = %d", self.model_args.learning_rate)

        global_step = 0
        tr_loss = 0.0

        self.model.zero_grad()

        train_iterator = trange(int(self.model_args.num_train_epochs), desc="Epoch")
        early_stopping = EarlyStopping(patience=self.model_args.early_stopping_patience, verbose=True)

        # Automatic Mixed Precision
        scaler = torch.cuda.amp.GradScaler()

        for _ in train_iterator:
            epoch_iterator = tqdm(
                train_dataloader, desc="Iteration", position=0, leave=True
            )
            logger.info(f"Epoch {_}")

            for step, batch in enumerate(epoch_iterator):
                self.model.train()
                batch = tuple(t.to(self.model_args.device_map) for t in batch)  # GPU or CPU

                inputs = {
                    "input_ids": batch[0],
                    "attention_mask": batch[1],
                    "label_ids": batch[2],
                    "is_train": True
                }

                with torch.cuda.amp.autocast():
                    loss = self.model(**inputs)

                wandb.log({"Train Loss": loss.item()})

                if self.model_args.gradient_accumulation_steps > 1:
                    loss = loss / self.model_args.gradient_accumulation_steps

                scaler.scale(loss).backward()

                tr_loss += loss.item()
                if (step + 1) % self.model_args.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.model_args.max_grad_norm
                    )

                    scaler.step(optimizer)
                    scheduler.step()
                    scaler.update()

                    self.model.zero_grad()
                    global_step += 1

                lr = scheduler.get_lr()
                wandb.log({"lr": lr})

                if self.model_args.logging_steps > 0 and global_step % self.model_args.logging_steps == 0:
                    logger.info(f"Tuning metrics: {self.model_args.save_metric}")
                    results = self.evaluate_on_benchmark()
                    for k, v in results.items():
                        results[k] = statistics.mean(v)

                    wandb.log({"Eval": results})
                    early_stopping(results[self.model_args.save_metric], self.model, self.model_args)
                    if early_stopping.early_stop:
                        logger.info('Early stopping')
                        break

                if 0 < self.model_args.max_steps < global_step:
                    epoch_iterator.close()
                    break

            if 0 < self.model_args.max_steps < global_step or early_stopping.early_stop:
                train_iterator.close()
                break
        return

    def evaluate_on_benchmark(self):
        results = {}

        self.model.eval()

        for path in self.data_args.benchmark_file_paths:
            benchmark_path = path
            name_benchmark = benchmark_path.split("/")[-1].split(".")[0]
            benchmark = load_jsonl(benchmark_path)

            predicts = []
            ground_truths = []

            for i in range(0, len(benchmark), self.model_args.benchmark_batch_size):
                batch_input_ids = []
                batch_attention_mask = []

                for metadata in benchmark[i: i + self.model_args.benchmark_batch_size]:
                    ground_truths.append(metadata['label'])

                    text = metadata['text']

                    input_ids, attention_mask = convert_text_to_features(
                        text,
                        tokenizer=self.tokenizer,
                        max_seq_len=self.data_args.max_seq_length
                    )

                    batch_input_ids.append(input_ids)
                    batch_attention_mask.append(attention_mask)

                batch_input_ids = torch.tensor(batch_input_ids, dtype=torch.long).to(
                    self.model_args.device_map
                )
                batch_attention_mask = torch.tensor(batch_attention_mask, dtype=torch.long).to(
                    self.model_args.device_map
                )

                with torch.no_grad():
                    inputs = {
                        "input_ids": batch_input_ids,
                        "attention_mask": batch_attention_mask,
                    }

                    logits = self.model(**inputs)

                    logits = logits.detach().cpu().numpy()

                    logits = np.argmax(logits, axis=1)

                    predicts.extend([IDS_TO_LABEL[predict] for predict in logits])

            if f"accuracy_{name_benchmark}" not in results:
                results[f"accuracy_{name_benchmark}"] = []
            if f"f1_{name_benchmark}" not in results:
                results[f"f1_{name_benchmark}"] = []
            if f"precision_{name_benchmark}" not in results:
                results[f"precision_{name_benchmark}"] = []
            if f"recall_{name_benchmark}" not in results:
                results[f"recall_{name_benchmark}"] = []

            results[f"accuracy_{name_benchmark}"].append(accuracy(predicts, ground_truths))
            results[f"f1_{name_benchmark}"].append(f1(predicts, ground_truths))
            results[f"precision_{name_benchmark}"].append(precision(predicts, ground_truths))
            results[f"recall_{name_benchmark}"].append(recall(predicts, ground_truths))

        return results

    def get_optimizer(self):
        decay_parameters = get_parameter_names(self.model, [torch.nn.LayerNorm])
        decay_parameters = [name for name in decay_parameters if "bias" not in name]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in self.model.named_parameters() if n in decay_parameters
                ],
                "weight_decay": self.model_args.weight_decay,
            },
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if n not in decay_parameters
                ],
                "weight_decay": 0.0,
            },
        ]
        optimizer = Lion(
            optimizer_grouped_parameters,
            lr=self.model_args.learning_rate
        )
        return optimizer
