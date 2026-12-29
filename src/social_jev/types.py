"""Questions, document requests and results returned by SocialJev."""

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
    """A question the model answers by choosing one of the supplied options.

    Args:
        text: The question to ask about each document.
        options: At least two distinct answers. Their order determines how
            integer labels and probability distributions are interpreted.

    Raises:
        pydantic.ValidationError: An argument is missing, fewer than two
            options are supplied, or an option appears more than once.

    Examples:
        >>> from social_jev import Query
        >>> topic = Query("Which policy area?", ["Transport", "Education"])
        >>> topic.options[0]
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
    """A document and the questions the model should answer about it.

    Args:
        state: Text of the document.
        queries: One or more questions. Answers follow this order.

    Raises:
        pydantic.ValidationError: The request has no questions or a question is invalid.

    Examples:
        >>> from social_jev import Query, Request
        >>> topic = Query("Which policy area?", ["Transport", "Education"])
        >>> request = Request(state="The city added two bus routes.", queries=[topic])
        >>> request.queries[0].text
        'Which policy area?'
    """

    state: str
    """Document text to classify."""
    queries: list[Query] = Field(min_length=1)
    """Questions to answer about the document, in output order."""


class QueryResult(BaseModel):
    """The model's answer to one question about one document.

    Attributes:
        choice: The option with the highest predicted probability.
        probabilities: Each option's predicted probability, keyed by its text.
            The probabilities sum to one across the options for this question.

    Examples:
        With a loaded model, inspect the probability of a specific answer.

        >>> from social_jev import Query, Request
        >>> topic = Query("Which policy area?", ["Transport", "Education"])
        >>> request = Request(state="The city added two bus routes.", queries=[topic])
        >>> answer = model.query(request)[0][0]  # doctest: +SKIP
        >>> print(answer.probabilities["Education"])  # doctest: +SKIP
    """

    choice: str
    """Candidate answer with the highest probability."""
    probabilities: dict[str, float]
    """Probabilities normalized over the supplied candidate answers."""


# --- Evaluation results ------------------------------------------------------


class CalibrationBin(TypedDict):
    """A range of prediction confidences and the observed accuracy in that range.

    Attributes:
        lower: Inclusive lower bound.
        upper: Exclusive upper bound, except that the last bin includes 1.
        observations: Number of questions in the bin.
        confidence: Mean probability of the chosen answers, or None for an empty bin.
        accuracy: Mean reference probability of the chosen answers, or None
            for an empty bin. For integer labels this is the fraction correct.

    Examples:
        Count high-confidence answers in the last bin of an evaluation.

        >>> print(result.calibration.bins[-1]["observations"])  # doctest: +SKIP
    """

    lower: float
    upper: float
    observations: int
    confidence: float | None
    accuracy: float | None


@dataclass
class CalibrationMetrics:
    """A comparison of the model's confidence with how often its answers are correct.

    Attributes:
        ece: Expected calibration error, or None when there are no predictions.
            Each bin contributes its absolute confidence gap weighted by its
            share of the questions.
        bins: Confidence ranges in ascending order, including empty ranges.

    Examples:
        >>> print(result.calibration.ece)  # doctest: +SKIP
    """

    ece: float | None
    bins: list[CalibrationBin]


@dataclass
class EvaluationResult:
    """The scores and individual answers from a call to SocialJev.evaluate().

    Attributes:
        scores: Aggregate score for each metric, keyed by name.
        predictions: Model answers grouped by dataset row, then by question.
        labels: Reference answers in the same order as predictions.
        calibration: Confidence and accuracy by bin, and the overall calibration error.

    Examples:
        Compare the first prediction with its reference label.

        >>> result = model.evaluate(data=rows, queries=topic)  # doctest: +SKIP
        >>> print(result.predictions[0][0].choice, result.labels[0][0])  # doctest: +SKIP
    """

    scores: dict[str, float | int]
    predictions: list[list[QueryResult]]
    labels: list[list[QueryLabel]]
    calibration: CalibrationMetrics


# --- Optimization results ----------------------------------------------------


@dataclass(frozen=True)
class OptimizationResult:
    """The question and answer options selected by SocialJev.optimize().

    Attributes:
        query: The highest-scoring rewrite, ready to use in a request.
        result: The underlying AsyncGEPA result, including the candidate history.

    Examples:
        Use the selected wording to classify a new document.

        >>> from social_jev import Request
        >>> request = Request(state="New buses arrived.", queries=[best.query])  # doctest: +SKIP
        >>> print(model.query(request)[0][0].choice)  # doctest: +SKIP
    """

    query: Query
    result: GEPAResult
