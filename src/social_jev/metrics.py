"""Metrics for batch evaluation."""

from statistics import fmean

from .exceptions import ConfigurationError
from .types import QueryLabel


def has_single_correct_option(label: QueryLabel) -> bool:
    """Does the validated label assign all probability to one option?"""
    return isinstance(label, int) or all(probability in (0, 1) for probability in label)


def index_of_correct_option(label: QueryLabel) -> int:
    """Identify the reference option for an integer or one-hot label."""
    if isinstance(label, int):
        return label
    if not has_single_correct_option(label):
        message = "Accuracy requires integer or one-hot labels. Use brier_loss for distributions."
        raise ConfigurationError(message)
    return next(index for index, probability in enumerate(label) if probability == 1)


def accuracy(predictions: list[list[float]], labels: list[QueryLabel]) -> float:
    """Fraction of predictions whose top choice matches the reference option."""
    correct = 0
    for probabilities, label in zip(predictions, labels, strict=True):
        choice = max(range(len(probabilities)), key=probabilities.__getitem__)
        correct += choice == index_of_correct_option(label)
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
