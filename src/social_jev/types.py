"""Typed document coding requests and results."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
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
    options: list[str] = Field(min_length=2)
    """Distinct candidate answers in their supplied order."""

    def __init__(
        self, text: str | None = None, options: list[str] | None = None, **data: object
    ) -> None:
        super().__init__(text=text, options=options, **data)

    @field_validator("options")
    @classmethod
    def validate_options(cls, options: list[str]) -> list[str]:
        """Require distinct candidate options."""
        if len(options) != len(set(options)):
            message = "Query options must be distinct."
            raise ValueError(message)
        return options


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
