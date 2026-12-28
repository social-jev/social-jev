"""Metrics for batch evaluation."""

from statistics import fmean

from .data import has_single_correct_option, index_of_correct_option
from .types import QueryLabel


def accuracy(predictions: list[list[float]], labels: list[QueryLabel]) -> float:
    """Fraction of predictions whose top choice matches the reference option."""
    correct = 0
    for probabilities, label in zip(predictions, labels, strict=True):
        predicted_option_index = max(range(len(probabilities)), key=probabilities.__getitem__)
        correct += predicted_option_index == index_of_correct_option(label)
    return correct / len(labels)


def brier_loss(predictions: list[list[float]], labels: list[QueryLabel]) -> float:
    """Mean squared distance between predicted and reference distributions."""
    losses = []
    for probabilities, label in zip(predictions, labels, strict=True):
        targets = (
            [float(index == label) for index in range(len(probabilities))]
            if isinstance(label, int)
            else label
        )
        loss = sum(
            (predicted - target) ** 2
            for predicted, target in zip(probabilities, targets, strict=True)
        )
        losses.append(loss)
    return fmean(losses)


def default_metric(label: QueryLabel):
    """Score a single correct option by accuracy and a distribution by Brier loss."""
    return accuracy if has_single_correct_option(label) else brier_loss
