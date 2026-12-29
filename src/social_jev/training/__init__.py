"""Configure post-training and choose the per-query training loss."""

from .loss import BrierCrossEntropy, BrierLoss, CrossEntropy, FocalLoss, Loss
from .trainer import Trainer

TrainConfig = Trainer.Config

__all__ = [
    "BrierCrossEntropy",
    "BrierLoss",
    "CrossEntropy",
    "FocalLoss",
    "Loss",
    "TrainConfig",
]
