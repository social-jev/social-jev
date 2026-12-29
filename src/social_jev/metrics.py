"""Metrics for batch evaluation."""

from statistics import fmean

from .data import has_single_correct_option, index_of_correct_option
from .types import QueryLabel


def accuracy(predictions: list[list[float]], labels: list[QueryLabel]) -> float:
    """Return the fraction of questions for which the top prediction is correct.

    Args:
        predictions: One probability vector per question, in option order.
        labels: One zero-based option index or one-hot vector per question.

    Returns:
        A number from 0 to 1. Each question contributes equally.

    Raises:
        ConfigurationError: A label assigns probability to more than one
            option. Use brier_loss to compare probability distributions.

    Examples:
        The first prediction is correct and the second is incorrect.

        >>> from social_jev.metrics import accuracy
        >>> accuracy([[0.9, 0.1], [0.6, 0.4]], [0, [0, 1]])
        0.5
    """
    correct = 0
    for probabilities, label in zip(predictions, labels, strict=True):
        predicted_option_index = max(range(len(probabilities)), key=probabilities.__getitem__)
        correct += predicted_option_index == index_of_correct_option(label)
    return correct / len(labels)


def brier_loss(predictions: list[list[float]], labels: list[QueryLabel]) -> float:
    """Measure how closely predicted probabilities match the reference answers.

    Args:
        predictions: One probability vector per question, in option order.
        labels: One zero-based option index or probability vector per question.
            An index gives all reference probability to that option.

    Returns:
        The mean across questions of the sum of squared differences across
        options. A perfect match scores 0 and the maximum loss is 2.

    Examples:
        >>> from social_jev.metrics import brier_loss
        >>> brier_loss([[0.75, 0.25]], [[0.5, 0.5]])
        0.125
    """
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
    """Choose accuracy for a single correct option and Brier loss for other labels."""
    return accuracy if has_single_correct_option(label) else brier_loss
