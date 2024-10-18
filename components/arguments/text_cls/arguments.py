import torch
from dataclasses import dataclass, field

from utils.utils import MODEL_CLASSES


@dataclass
class DataTrainingArguments:
    use_vitokenizer: bool = field(
        default=False,
        metadata={
            "help": "If we use Vietnamese pretrained model, you should use Vitokenizer of pyvi"
        }
    )
    max_seq_length: int = field(
        default=128,
        metadata={
            "help": (
                "The maximum total input sequence length after tokenization. Sequences longer "
                "than this will be truncated, sequences shorter will be padded."
            )
        },
    )
    shuffle_train_dataset: bool = field(
        default=False, metadata={
            "help": "Whether to shuffle the train dataset or not."
        }
    )
    random_seed: int = field(
        default=25062312, metadata={
            "help": "Random seed that will be used to shuffle the train dataset."
        }
    )
    train_file_path: str | None = field(
        default=None, metadata={
            "help": "A csv or a json or a jsonl file containing the training data."
        }
    )
    benchmark_file_paths: list[str] | None = field(
        default=None,
        metadata={
            "help": "A csv or a json file containing the test data."
        }
    )


@dataclass
class ModelArguments:
    model_type: str = field(
        metadata={"help": "Model type selected in the list: " + ", ".join(MODEL_CLASSES.keys())}
    )
    use_fast_tokenizer: bool = field(
        default=False,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
    )
    device_map: str | None = field(
        default="cpu",
        metadata={"help": "Device to map model to."},
    )
    early_stopping_patience: int = field(
        default=23,
        metadata={"help": "Number of eval times with no improvement after which training will be stopped."}
    )
    checkpoint_path: str = field(
        default=None,
        metadata={"help": "Path to save best checkpoint"}
    )

    logging_steps: int = field(
        default=23,
        metadata={"help": "Number of steps between each logging update."}
    )
    benchmark_steps: int = field(
        default=23,
        metadata={"help": "Number of steps between each model evaluation."}
    )
    save_steps: int = field(
        default=23,
        metadata={"help": "Number of steps between each checkpoint saving."}
    )

    wandb_project: str = field(
        default="hugginface",
        metadata={"help": "Name of the Weight and Bias project."}
    )
    wandb_run_name: str = field(
        default="namdp_text_cls",
        metadata={"help": "Name of the run for Weight and Bias."}

    )
    wandb_watch: str = field(
        default="true",
        metadata={"help": "Whether to enable tracking of gradients and model topology in Weight and Bias."}
    )
    wandb_log_model: str = field(
        default="false",
        metadata={"help": "Whether to enable model versioning in Weight and Bias."}
    )

    do_train: bool = field(
        default=False,
        metadata={"help": "Flag indicating whether to run the training process."}
    )
    pretrained: bool = field(
        default=False,
        metadata={"help": "Whether to initialize the model from a pretrained base model."}
    )
    pretrained_path: str = field(
        default=None,
        metadata={"help": "Path to the pretrained model."}
    )

    num_train_epochs: int = field(
        default=12,
        metadata={"help": "Total number of training epochs to perform."}
    )
    train_batch_size: int = field(
        default=512,
        metadata={"help": "Batch size used for training."}
    )
    benchmark_batch_size: int = field(
        default=32,
        metadata={"help": "Batch size used for evaluation."}
    )

    dataloader_drop_last: bool = field(
        default=True,
        metadata={"help": "Toggle whether to drop the last incomplete batch in the dataloader."}
    )
    dataloader_num_workers: int = field(
        default=0,
        metadata={"help": "Number of workers for the dataloader."}
    )
    dataloader_pin_memory: bool = field(
        default=True,
        metadata={"help": "Toggle whether to use pinned memory in the dataloader."}
    )

    gradient_checkpointing: bool = field(
        default=True,
        metadata={
            "help": "Enable gradient checkpointing to reduce memory usage during training. "
                    "When this flag is set, intermediate activations are recomputed during "
                    "backward pass, which can be memory-efficient but might increase "
                    "training time."
        }
    )
    learning_rate: float = field(
        default=1e-5,
        metadata={"help": "The initial learning rate for training."}
    )
    lr_scheduler_type: str = field(
        default="cosine",
        metadata={
            "help": "Type of learning rate scheduler to use. Available options are: 'cosine', 'step', 'plateau'. "
                    "The default is 'cosine', which uses a cosine annealing schedule. "
        }
    )
    weight_decay: float = field(
        default=0.0,
        metadata={"help": "Weight decay if we apply some."}
    )
    gradient_accumulation_steps: int = field(
        default=1,
        metadata={"help": "Number of updates steps to accumulate before performing a backward/update pass."}
    )
    max_grad_norm: float = field(
        default=1.0,
        metadata={"help": "Max gradient norm."}
    )
    warmup_steps: int = field(
        default=100,
        metadata={"help": "Linear warmup over warmup_steps."}
    )
    max_steps: int = field(
        default=-1,
        metadata={"help": "If > 0: set total number of training steps to perform. Override num_train_epochs."}
    )
    save_metric: str = field(
        default="f1_score_bm_text_cls",
        metadata={"help": "Metrics to tune when training"}
    )
    compute_dtype: torch.dtype = field(
        default=torch.float,
        metadata={"help": "Used in quantization configs. Do not specify this argument manually."}
    )
    pooling_type: str = field(
        default="avg",
        metadata={"help": "What kind of pooler to use (cls, avg)."}
    )
    label_smoothing: float = field(
        default=0.00,
        metadata={"help": "Amount of label smoothing to apply."}
    )

    hidden_size: int = field(
        default=768,
        metadata={
            "help": "Hidden size of pretrained model"
        }
    )
    dropout_rate: float = field(
        default=0.01,
        metadata={
            "help": "Dropout Rate make model avoid to overfitting"
        }
    )
    num_labels: int = field(
        default=2,
        metadata={
            "help": "How many unique class in training dataset"
        }
    )
