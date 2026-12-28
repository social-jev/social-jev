"""Configure post-training and choose the per-query training loss."""

from ..data import Sample
from .loss import BrierCrossEntropy, BrierLoss, CrossEntropy, FocalLoss, Loss
from .trainer import Trainer

TrainConfig = Trainer.Config

__all__ = [
    "BrierCrossEntropy",
    "BrierLoss",
    "CrossEntropy",
    "FocalLoss",
    "Loss",
    "Sample",
    "TrainConfig",
]
