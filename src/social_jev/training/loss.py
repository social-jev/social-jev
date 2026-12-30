"""Per-query losses over the supplied answer options."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch

from ..types import OptionLabels, OptionLogits, OptionMask, QueryLosses


class Loss(ABC):
    """The interface for a training loss that scores each question separately.

    Implement __call__(logits, labels, option_mask) on tensors shaped
    (questions, options). The mask is True for real options. Return one
    differentiable value per question so the trainer can average across devices.

    Examples:
        >>> from social_jev.training import BrierLoss, TrainConfig
        >>> config = TrainConfig(steps=100, loss_fn=BrierLoss())
    """

    @abstractmethod
    def __call__(
        self, logits: OptionLogits, labels: OptionLabels, option_mask: OptionMask
    ) -> QueryLosses: ...


@dataclass
class FocalLoss(Loss):
    """A cross-entropy loss that gives more weight to hard predictions.

    Args:
        gamma: Exponent in the weight (1 - probability) ** gamma for each
            option. Zero gives ordinary cross-entropy.

    Examples:
        >>> from social_jev.training import FocalLoss, TrainConfig
        >>> config = TrainConfig(steps=100, loss_fn=FocalLoss(gamma=1.5))
    """

    gamma: float = 2.0

    def __call__(
        self, logits: OptionLogits, labels: OptionLabels, option_mask: OptionMask
    ) -> QueryLosses:
        """Weight the cross-entropy of each option by its prediction difficulty.

        Args:
            logits: Raw scores shaped (questions, options).
            labels: Reference probabilities in the same shape and option order.
            option_mask: Boolean tensor marking real options in each row.

        Returns:
            One differentiable loss per question.

        Examples:
            >>> import torch
            >>> from social_jev.training import FocalLoss
            >>> scores = torch.tensor([[1.0, 0.0]])
            >>> targets = torch.tensor([[1.0, 0.0]])
            >>> mask = torch.tensor([[True, True]])
            >>> FocalLoss()(scores, targets, mask).shape
            torch.Size([1])
        """
        log_probs = (
            logits.float()
            .masked_fill(~option_mask, -torch.inf)
            .log_softmax(dim=-1)
            .masked_fill(~option_mask, 0.0)
        )
        weights = (1.0 - log_probs.exp()).pow(self.gamma)
        return -(labels * weights * log_probs).sum(dim=-1)


class CrossEntropy(FocalLoss):
    """The cross-entropy between reference and predicted option distributions.

    Examples:
        >>> from social_jev.training import CrossEntropy, TrainConfig
        >>> config = TrainConfig(steps=100, loss_fn=CrossEntropy())
    """

    def __init__(self):
        super().__init__(gamma=0.0)


@dataclass
class BrierLoss(Loss):
    """The sum of squared probability errors across the options of each question.

    Examples:
        >>> from social_jev.training import BrierLoss, TrainConfig
        >>> config = TrainConfig(steps=100, loss_fn=BrierLoss())
    """

    def __call__(
        self, logits: OptionLogits, labels: OptionLabels, option_mask: OptionMask
    ) -> QueryLosses:
        """Sum squared probability errors over the real options in each question.

        Args:
            logits: Raw scores shaped (questions, options).
            labels: Reference probabilities in the same shape and option order.
            option_mask: Boolean tensor marking real options in each row.

        Returns:
            One differentiable loss per question.

        Examples:
            >>> import torch
            >>> from social_jev.training import BrierLoss
            >>> scores = torch.tensor([[1.0, 0.0]])
            >>> targets = torch.tensor([[1.0, 0.0]])
            >>> mask = torch.tensor([[True, True]])
            >>> BrierLoss()(scores, targets, mask).shape
            torch.Size([1])
        """
        probabilities = logits.float().masked_fill(~option_mask, -torch.inf).softmax(dim=-1)
        errors = (probabilities - labels).square()
        return errors.masked_fill(~option_mask, 0.0).sum(dim=-1)


@dataclass
class BrierCrossEntropy(Loss):
    """A weighted average of Brier loss and cross-entropy per question.

    Args:
        brier_weight: Fraction assigned to Brier loss. Cross-entropy receives
            the remaining weight.

    Raises:
        ValueError: The weight falls outside the range from 0 to 1.

    Examples:
        >>> from social_jev.training import BrierCrossEntropy, TrainConfig
        >>> loss = BrierCrossEntropy(brier_weight=0.25)
        >>> config = TrainConfig(steps=100, loss_fn=loss)
    """

    brier_weight: float = 0.5
    brier: BrierLoss = field(default_factory=BrierLoss, init=False)
    cross_entropy: CrossEntropy = field(default_factory=CrossEntropy, init=False)

    def __post_init__(self):
        """Check that both losses receive a nonnegative weight."""
        if not 0.0 <= self.brier_weight <= 1.0:
            message = "brier_weight must be between 0 and 1."
            raise ValueError(message)

    def __call__(
        self, logits: OptionLogits, labels: OptionLabels, option_mask: OptionMask
    ) -> QueryLosses:
        """Combine both losses using the configured Brier weight.

        Args:
            logits: Raw scores shaped (questions, options).
            labels: Reference probabilities in the same shape and option order.
            option_mask: Boolean tensor marking real options in each row.

        Returns:
            One differentiable loss per question.

        Examples:
            >>> import torch
            >>> from social_jev.training import BrierCrossEntropy
            >>> scores = torch.tensor([[1.0, 0.0]])
            >>> targets = torch.tensor([[1.0, 0.0]])
            >>> mask = torch.tensor([[True, True]])
            >>> BrierCrossEntropy()(scores, targets, mask).shape
            torch.Size([1])
        """
        brier = self.brier(logits, labels, option_mask)
        cross_entropy = self.cross_entropy(logits, labels, option_mask)
        return self.brier_weight * brier + (1.0 - self.brier_weight) * cross_entropy
