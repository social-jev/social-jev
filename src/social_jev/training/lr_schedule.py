"""Learning-rate multipliers for optimizer updates."""

from collections.abc import Callable
from dataclasses import dataclass

type LRSchedule = Callable[[int, int], float]
"""Return a multiplier from the zero-based current update and total updates."""


@dataclass(frozen=True)
class WarmupStableDecay:
    """A learning rate schedule with linear warmup, a plateau and optional decay.

    Args:
        warmup_steps: Updates to reach the base learning rate.
        cooldown_steps: Updates reserved for linear decay after the plateau.
            None disables decay.
        min_lr_factor: Target fraction of the base rate at the end of decay.

    Examples:
        >>> from social_jev.training.lr_schedule import WarmupStableDecay
        >>> schedule = WarmupStableDecay(warmup_steps=4)
        >>> schedule(current_step=0, total_steps=100)
        0.25
    """

    warmup_steps: int = 10
    cooldown_steps: int | None = None
    min_lr_factor: float = 0.1

    def __call__(self, current_step: int, total_steps: int) -> float:
        """Compute the multiplier for an optimizer update.

        Args:
            current_step: Zero-based index of the update.
            total_steps: Number of updates in the training run.

        Returns:
            The fraction of each parameter group's base learning rate to use.

        Examples:
            >>> from social_jev.training.lr_schedule import WarmupStableDecay
            >>> WarmupStableDecay(warmup_steps=4)(3, 100)
            1.0
        """
        warmup = min(self.warmup_steps, total_steps)
        if current_step < warmup:
            return (current_step + 1) / warmup

        cooldown = min(self.cooldown_steps or 0, total_steps - warmup)
        if cooldown == 0:
            return 1.0

        # match torchtitan's update indexing, including its final virtual step
        decay_start = total_steps + 1 - cooldown
        progress = min(1.0, max(0.0, (current_step + 1 - decay_start) / cooldown))
        return self.min_lr_factor + (1.0 - self.min_lr_factor) * (1.0 - progress)
