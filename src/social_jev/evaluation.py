"""Dataset evaluation and benchmark configuration for training."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from statistics import fmean

from .metrics import accuracy
from .types import (
    CalibrationBin,
    CalibrationMetrics,
    EvaluationResult,
    Metric,
    Metrics,
    Query,
    QueryLabel,
    QueryResult,
    Request,
)

# --- Online evaluation configuration -----------------------------------------


@dataclass(kw_only=True)
class OnlineEval:
    """A benchmark evaluated periodically during training.

    Pass named instances through `SocialJev.train(evals=...)`. The trainer
    evaluates each benchmark with the current model weights before training,
    at `eval_steps` intervals, and at the end.

    The data and metrics follow the same conventions as
    `SocialJev.evaluate()`.

    Args:
        data: Reusable collection of labeled rows, or a callable returning a
            fresh collection for each evaluation. Each row contains `state`
            and `label`. If `queries` is omitted, rows also contain `query`
            and `options`.
        queries: Questions shared by all rows. Omit this when each row
            supplies its own question and options.
        metrics: A metric function, a list of functions, or a dictionary
            mapping metric names to functions. Defaults to accuracy.
        calibration_bins: Number of confidence ranges used to compare the
            model's confidence with its correctness. Defaults to 10.

    Examples:
        >>> benchmark = OnlineEval(  # doctest: +SKIP
        ...     data=examples,
        ...     metrics={"accuracy": accuracy},
        ... )
    """

    data: Iterable[dict] | Callable[[], Iterable[dict]]
    queries: Query | list[Query] | None = None
    metrics: Metrics = accuracy
    calibration_bins: int = 10

    def __post_init__(self):
        if type(self.calibration_bins) is not int or self.calibration_bins < 1:
            message = "calibration_bins must be a positive integer."
            raise ValueError(message)
        if isinstance(self.data, Iterator):
            message = (
                "Online evaluation needs a reusable dataset "
                "or a callable returning a fresh iterator."
            )
            raise TypeError(message)


# --- Dataset and metric preparation ------------------------------------------


def get_named_metrics(metrics: Metrics) -> dict[str, Metric]:
    """Use explicit metric keys or callable names."""
    if isinstance(metrics, dict):
        return metrics
    functions = metrics if isinstance(metrics, list) else [metrics]
    # Callable also covers objects without names; those require explicit dictionary keys.
    named_metrics = {getattr(metric, "__name__"): metric for metric in functions}  # noqa: B009
    if len(named_metrics) != len(functions):
        msg = "Metrics share a function name. Pass a dict with distinct names."
        raise ValueError(msg)
    return named_metrics


def validate_eval_setup(rows, queries, metric_names) -> None:  # noqa: C901
    """Reject ambiguous inputs, invalid labels, and unknown metric selections."""
    has_metrics = ["metrics" in row for row in rows]
    # metric names must appear in every row or no rows
    if any(has_metrics) and not all(has_metrics):
        msg = "Specify metrics in every row or omit them everywhere."
        raise ValueError(msg)

    for row in rows:
        if queries is None:
            options = [row["options"]]
        else:
            # queries must come from one place only
            if "query" in row or "options" in row:
                msg = "Supply queries either in data or through queries=, not both."
                raise ValueError(msg)
            options = [query.options for query in queries]

        labels = [row["label"]] if len(options) == 1 else row["label"]
        if len(labels) != len(options):
            msg = "Provide one label per query, in query order."
            raise ValueError(msg)
        for label, query_options in zip(labels, options, strict=True):
            if isinstance(label, int):
                if not 0 <= label < len(query_options):
                    msg = "Integer labels must be valid zero-based option indices."
                    raise ValueError(msg)
            elif len(label) != len(query_options):
                msg = "Vector labels need one value per option."
                raise ValueError(msg)

        unknown = set(row.get("metrics", metric_names)) - set(metric_names)
        if unknown:
            msg = f"Unknown metrics: {sorted(unknown)}"
            raise ValueError(msg)


def create_eval_requests(data, *, queries, metric_names):
    """Expand shared or per-row queries and align labels and metric selections."""
    rows = list(data)
    if isinstance(queries, Query):
        queries = [queries]
    elif queries is not None:
        queries = list(queries)

    validate_eval_setup(rows, queries, metric_names)
    requests = []
    labels = []
    selected_metrics = []
    for row in rows:
        row_queries = (
            queries if queries is not None else [Query(text=row["query"], options=row["options"])]
        )
        row_labels = [row["label"]] if len(row_queries) == 1 else row["label"]
        names = list(row.get("metrics", metric_names))
        requests.append(Request(state=row["state"], queries=row_queries))
        labels.extend(row_labels)
        selected_metrics.extend([names] * len(row_queries))
    return requests, labels, selected_metrics


# --- Scoring and calibration -------------------------------------------------


def compute_calibration(
    probabilities: Sequence[Sequence[float]], labels: Sequence[QueryLabel], *, bins: int
) -> CalibrationMetrics:
    """Compute top-option ECE with an already validated positive bin count.

    Vector labels are interpreted as target probabilities, not normalized here.
    Integer labels and their one-hot equivalents give identical measurements.
    No user-supplied metrics are needed for this calculation.
    """
    groups: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for prediction, label in zip(probabilities, labels, strict=True):
        choice = max(range(len(prediction)), key=prediction.__getitem__)
        confidence = prediction[choice]
        target = float(choice == label) if isinstance(label, int) else label[choice]
        bucket = min(int(confidence * bins), bins - 1)
        groups[bucket].append((confidence, target))

    bin_measurements: list[CalibrationBin] = []
    weighted_error = 0.0
    observations = 0
    for bucket, rows in enumerate(groups):
        confidence = accuracy = None
        if rows:
            confidences, correctness = zip(*rows, strict=True)
            confidence = fmean(confidences)
            accuracy = fmean(correctness)
            weighted_error += len(rows) * abs(confidence - accuracy)
            observations += len(rows)
        bin_measurements.append(
            {
                "lower": bucket / bins,
                "upper": (bucket + 1) / bins,
                "observations": len(rows),
                "confidence": confidence,
                "accuracy": accuracy,
            }
        )

    return CalibrationMetrics(
        ece=round(weighted_error / observations, 2) if observations else None,
        bins=bin_measurements,
    )


def score_evaluation(  # noqa: PLR0913 -- shared evaluation inputs.
    probabilities, *, requests, labels, selected_metrics, metrics, calibration_bins
):
    """Score ordered query probabilities identically online and offline."""
    queries = [query for request in requests for query in request.queries]
    predictions = [
        QueryResult(
            choice=query.options[max(range(len(values)), key=values.__getitem__)],
            probabilities=dict(zip(query.options, values, strict=True)),
        )
        for query, values in zip(queries, probabilities, strict=True)
    ]
    scores = {}
    for name, metric in get_named_metrics(metrics).items():
        indices = [index for index, names in enumerate(selected_metrics) if name in names]
        if indices:
            scores[name] = metric(
                [probabilities[index] for index in indices],
                [labels[index] for index in indices],
            )
    # metrics use flat query lists; public results preserve request grouping
    predictions_by_request = []
    labels_by_request = []
    offset = 0
    for request in requests:
        end = offset + len(request.queries)
        predictions_by_request.append(predictions[offset:end])
        labels_by_request.append(labels[offset:end])
        offset = end

    return EvaluationResult(
        scores=scores,
        predictions=predictions_by_request,
        labels=labels_by_request,
        calibration=compute_calibration(probabilities, labels, bins=calibration_bins),
    )


# --- Evaluation through the query API ----------------------------------------


def evaluate(model, *, data, queries=None, metrics=accuracy, calibration_bins=10):
    """Submit the dataset and score its ordered predictions."""
    if type(calibration_bins) is not int or calibration_bins < 1:
        message = "calibration_bins must be a positive integer."
        raise ValueError(message)

    requests, labels, selected_metrics = create_eval_requests(
        data, queries=queries, metric_names=get_named_metrics(metrics)
    )
    predictions = [prediction for results in model.query(requests) for prediction in results]
    submitted_queries = [query for request in requests for query in request.queries]
    probabilities = [
        [prediction.probabilities[option] for option in query.options]
        for prediction, query in zip(predictions, submitted_queries, strict=True)
    ]
    return score_evaluation(
        probabilities,
        requests=requests,
        labels=labels,
        selected_metrics=selected_metrics,
        metrics=metrics,
        calibration_bins=calibration_bins,
    )
