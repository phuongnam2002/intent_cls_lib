import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from components.arguments.text_cls import DataTrainingArguments
from components.dataset.text_cls.convert_text_to_features import convert_text_to_features
from utils.io import load_jsonl
from utils.utils import logger, LABEL_TO_IDS


class TextCLSDataset(Dataset):
    def __init__(
            self,
            args: DataTrainingArguments,
            tokenizer: PreTrainedTokenizer,
    ) -> None:
        super().__init__()

        self.args = args

        logger.info(f"LOADING TRAINING DATASET FROM {args.train_file_path}")
        self.data = load_jsonl(args.train_file_path)
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        # preprocessing data
        data_point = self.data[index]

        # 1. text
        text = data_point["text"]

        # 2. label
        label = data_point["label"]
        label_ids = int(LABEL_TO_IDS[label])

        input_ids_query, attention_mask_query = convert_text_to_features(
            text=text,
            tokenizer=self.tokenizer,
            max_seq_len=self.args.max_seq_length,
            use_vitokenizer=self.args.use_vitokenizer
        )

        return (
            torch.tensor(input_ids_query, dtype=torch.long),
            torch.tensor(attention_mask_query, dtype=torch.long),
            torch.tensor(label_ids, dtype=torch.long)
        )
