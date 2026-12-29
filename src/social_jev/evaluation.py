"""Dataset evaluation and benchmark configuration for training."""

from collections.abc import Callable, Iterable, Iterator, Sequence, Sized
from dataclasses import dataclass
from statistics import fmean

from .data import index_of_correct_option, validate_label
from .exceptions import InvalidRequestError
from .metrics import accuracy, brier_loss, default_metric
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
            mapping metric names to functions. Defaults to accuracy for integer
            and one-hot labels and Brier loss for other distributions.
        calibration_bins: Number of confidence ranges used to compare the
            model's confidence with its correctness. Defaults to 10.

    Raises:
        TypeError: Data is a one-use iterator. Pass a function that creates it.
        ValueError: The number of calibration bins is not a positive integer.

    Examples:
        Pass this benchmark to train() as evals={"policy": benchmark}.

        >>> from social_jev import Query
        >>> from social_jev.evaluation import OnlineEval
        >>> benchmark = OnlineEval(
        ...     data=[{"state": "Two bus routes opened.", "label": 0}],
        ...     queries=Query("Which policy area?", ["Transport", "Education"]),
        ... )
    """

    data: Iterable[dict] | Callable[[], Iterable[dict]]
    queries: Query | list[Query] | None = None
    metrics: Metrics | None = None
    calibration_bins: int = 10

    def __post_init__(self):
        """Check that the benchmark can be read again at the next evaluation."""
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


def get_metrics_by_name(metrics: Metrics | None) -> dict[str, Metric]:
    """Map each metric name to its function, using explicit names when supplied."""
    if metrics is None:
        return {"accuracy": accuracy, "brier_loss": brier_loss}
    if isinstance(metrics, dict):
        return metrics
    functions = metrics if isinstance(metrics, list) else [metrics]
    # Callable also covers objects without names; those require explicit dictionary keys.
    metrics_by_name = {getattr(metric, "__name__"): metric for metric in functions}  # noqa: B009
    if len(metrics_by_name) != len(functions):
        msg = "Metrics share a function name. Pass a dict with distinct names."
        raise ValueError(msg)
    return metrics_by_name


def validate_eval_setup(rows, queries, metrics_by_name) -> None:
    """Reject ambiguous query sources and unknown metric selections."""
    has_metrics = ["metrics" in row for row in rows]
    # metric names must appear in every row or no rows
    if any(has_metrics) and not all(has_metrics):
        msg = "Specify metrics in every row or omit them everywhere."
        raise ValueError(msg)

    for row in rows:
        if queries is not None and ("query" in row or "options" in row):
            msg = "Supply queries either in data or through queries=, not both."
            raise ValueError(msg)

        unknown = set(row.get("metrics", metrics_by_name)) - set(metrics_by_name)
        if unknown:
            msg = f"Unknown metrics: {sorted(unknown)}"
            raise ValueError(msg)


def select_metric_names(
    label: QueryLabel, names: list[str] | None, metrics_by_name: dict[str, Metric]
) -> list[str]:
    """Use the label's default metric only when no metric names were supplied.

    Reject incompatible requests for accuracy before running inference.
    """
    if names is None:
        return [default_metric(label).__name__]
    if any(metrics_by_name[name] is accuracy for name in names):
        index_of_correct_option(label)
    return names


def create_eval_requests(data, *, queries, metrics):
    """Expand shared or per-row queries and align labels and metric selections."""
    rows = list(data)
    if isinstance(queries, Query):
        queries = [queries]
    elif queries is not None:
        queries = list(queries)

    metrics_by_name = get_metrics_by_name(metrics)
    validate_eval_setup(rows, queries, metrics_by_name)
    names = None if metrics is None else list(metrics_by_name)
    requests = []
    labels = []
    metric_names_by_query = []
    for row in rows:
        row_queries = (
            queries if queries is not None else [Query(text=row["query"], options=row["options"])]
        )
        row_labels = [row["label"]] if len(row_queries) == 1 else row["label"]
        if not isinstance(row_labels, Sized) or len(row_labels) != len(row_queries):
            message = "Provide one label per query, in query order."
            raise InvalidRequestError(message)
        requests.append(Request(state=row["state"], queries=row_queries))
        for query, label in zip(row_queries, row_labels, strict=True):
            validate_label(label, num_options=len(query.options))
            labels.append(label)
            metric_names_by_query.append(
                select_metric_names(label, row.get("metrics", names), metrics_by_name)
            )
    return requests, labels, metric_names_by_query, metrics_by_name


# --- Scoring and calibration -------------------------------------------------


def compute_calibration(
    probabilities: Sequence[Sequence[float]], labels: Sequence[QueryLabel], *, bins: int
) -> CalibrationMetrics:
    """Compare confidence in the chosen option with its mean reference probability.

    Weight each bin by its question count and round the overall error to two
    decimal places. Empty bins have no confidence or accuracy.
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
    probabilities, *, requests, labels, metric_names_by_query, metrics_by_name, calibration_bins
):
    """Score each metric's selected questions and regroup the answers by request."""
    queries = [query for request in requests for query in request.queries]
    predictions = [
        QueryResult(
            choice=query.options[max(range(len(values)), key=values.__getitem__)],
            probabilities=dict(zip(query.options, values, strict=True)),
        )
        for query, values in zip(queries, probabilities, strict=True)
    ]
    scores = {}
    for name, metric in metrics_by_name.items():
        indices = [index for index, names in enumerate(metric_names_by_query) if name in names]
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


def evaluate(model, *, data, queries=None, metrics=None, calibration_bins=10):
    """Submit the dataset and score its ordered predictions."""
    if type(calibration_bins) is not int or calibration_bins < 1:
        message = "calibration_bins must be a positive integer."
        raise ValueError(message)

    requests, labels, metric_names_by_query, metrics_by_name = create_eval_requests(
        data, queries=queries, metrics=metrics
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
        metric_names_by_query=metric_names_by_query,
        metrics_by_name=metrics_by_name,
        calibration_bins=calibration_bins,
    )
