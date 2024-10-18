import os
import torch
import numpy as np

from components.arguments.text_cls import ModelArguments
from utils.utils import logger


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""

    def __init__(self, patience=12, verbose=False):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            verbose (bool): If True, prints a message for each validation loss improvement.
                            Default: False
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf

    def __call__(self, val_loss, model, args: ModelArguments):
        if args.save_metric == "loss":
            score = -val_loss
        else:
            score = val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, args)
        elif score < self.best_score:
            self.counter += 1
            logger.info(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
            self.save_checkpoint(val_loss, model, args)

    def save_checkpoint(self, val_loss, model, args: ModelArguments):
        """Saves model when validation loss decreases or accuracy/f1 increases."""
        if self.verbose:
            if args.save_metric == "loss":
                logger.info(
                    f"Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ..."
                )
            else:
                logger.info(
                    f"{args.save_metric} increased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ..."
                )
        model.save_pretrained(args.checkpoint_path)
        torch.save(args, os.path.join(args.checkpoint_path, "training_args.bin"))
        self.val_loss_min = val_loss
