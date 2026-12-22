"""Typed document coding requests and results."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from pathlib import Path

    from async_gepa import GEPAResult


# --- Type aliases ------------------------------------------------------------


type QueryLabel = int | Sequence[float]
"""One query's label: an option index or probabilities over its options."""

type Metric = Callable[[list[list[float]], list[QueryLabel]], float | int]
"""Compute a score from option probabilities and their query labels."""

type Metrics = Metric | list[Metric] | dict[str, Metric]
"""One metric, a list of metrics, or metrics with explicit names."""


type OptionLogits = torch.Tensor
"""Model scores before softmax, shaped [queries, options]."""

type OptionLabels = torch.Tensor
"""Reference probabilities in option order, shaped [queries, options]."""

type OptionMask = torch.Tensor
"""Boolean mask marking supplied options rather than padded columns."""

type QueryLosses = torch.Tensor
"""One differentiable loss per query, shaped [queries]."""


# --- Model specification -----------------------------------------------------


class SocialJevSpec:
    """Choose a pretrained backbone and an optional replacement decision head.

    Args:
        backbone: Hugging Face model ID or local model directory.
        decision_head: Self-contained PyTorch module class accepting the backbone
            hidden size. Its forward method maps a floating tensor of shape
            (num_options, hidden_size) to one logit per option, shape (num_options,).
            The class can use torch, nn and F. Omit it to keep the saved head.

    Examples:
        >>> spec = SocialJevSpec(backbone="org/model", decision_head=MyHead)  # doctest: +SKIP
        >>> SocialJev.train(model=spec, config=config, trainset=data)  # doctest: +SKIP
    """

    def __init__(self, backbone: str | Path, decision_head: type[torch.nn.Module] | None = None):
        from .model import DecisionHead  # noqa: PLC0415 -- model imports the shared types.

        self.backbone = backbone
        # Capture source before dispatch to a worker without the caller's Python file.
        self.decision_head = (
            DecisionHead.Config.from_class(decision_head) if decision_head is not None else None
        )


# --- Queries and requests ----------------------------------------------------


class Query(BaseModel):
    """A classification question with candidate answers.

    Args:
        text: Question describing the classification task.
        options: Nonempty list of distinct candidate answers.

    Examples:
        >>> query = Query(text="Policy area?", options=["Transport", "Education"])
        >>> query.options[0]
        'Transport'
    """

    model_config = ConfigDict(extra="forbid")
    """Reject unsupported query fields instead of silently ignoring them."""

    text: str
    """Question defining the classification task."""
    options: list[str] = Field(min_length=1)
    """Distinct candidate answers in their supplied order."""

    @model_validator(mode="after")
    def validate_options(self):
        """Require distinct candidate options."""
        assert len(self.options) == len(set(self.options))
        return self


class Request(BaseModel):
    """A document and the classification questions to ask about it.

    Args:
        state: Document text to classify.
        queries: Nonempty list of questions about the document.

    Examples:
        >>> query = Query(text="Policy area?", options=["Transport", "Education"])
        >>> request = Request(state="The bus network expanded.", queries=[query])
        >>> len(request.queries)
        1
    """

    state: str
    """Document text to classify."""
    queries: list[Query] = Field(min_length=1)
    """Questions to answer about the document, in output order."""


class QueryResult(BaseModel):
    """The answer and option probabilities for one query.

    Args:
        choice: Candidate answer with the highest probability.
        probabilities: Candidate answers mapped to their normalized probabilities.

    Examples:
        >>> result = QueryResult(
        ...     choice="Transport", probabilities={"Transport": 0.9, "Education": 0.1}
        ... )
        >>> result.choice
        'Transport'
    """

    choice: str
    """Candidate answer with the highest probability."""
    probabilities: dict[str, float]
    """Probabilities normalized over the supplied candidate answers."""


# --- Evaluation results ------------------------------------------------------


class CalibrationBin(TypedDict):
    """Top-option confidence and correctness in a lower-inclusive bin.

    The last bin also includes its upper boundary. For probability-vector
    labels, accuracy is the mean target probability of the predicted option.
    """

    lower: float
    upper: float
    observations: int
    confidence: float | None
    accuracy: float | None


@dataclass
class CalibrationMetrics:
    """Binned top-option ECE and measurements; empty data has no ECE."""

    ece: float | None
    bins: list[CalibrationBin]


@dataclass
class EvaluationResult:
    """Scores and predictions from evaluating a labeled dataset.

    Attributes:
        scores: Results keyed by metric name.
        predictions: Results grouped by dataset row, then query within that row.
        labels: Reference labels grouped in the same way as predictions.
        calibration: Comparison of prediction confidence and correctness.
    """

    scores: dict[str, float | int]
    predictions: list[list[QueryResult]]
    labels: list[list[QueryLabel]]
    calibration: CalibrationMetrics


# --- Optimization results ----------------------------------------------------


@dataclass(frozen=True)
class OptimizationResult:
    """The selected query and the details of its optimization.

    Attributes:
        query: Best query and candidate answers found during optimization.
        result: Original AsyncGEPA result, including its optimization history.
    """

    query: Query
    result: GEPAResult
