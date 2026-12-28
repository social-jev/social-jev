"""Exercise both optimizer paths with deterministic inference."""

import asyncio
import json
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from social_jev import OptimizationResult, Query, QueryResult, SocialJev
from social_jev.exceptions import InvalidRequestError


class ParityModel(SocialJev):
    """Score the test query without loading a checkpoint."""

    def __init__(self):
        super().__init__(None, SimpleNamespace(query=self.score, aquery=self.async_score))

    def score(self, requests):
        rows = []
        for request in requests if isinstance(requests, list) else [requests]:
            (query,) = request.queries
            label = int(request.state) % 2
            predicted = label if query.text == "improved" else 1 - label
            choice = query.options[predicted]
            probabilities = {option: float(option == choice) for option in reversed(query.options)}
            rows.append([QueryResult(choice=choice, probabilities=probabilities)])
        return rows

    async def async_score(self, requests):
        for result in self.score(requests):
            yield result


def test_custom_reflection_model_explains_missing_dependency(monkeypatch):
    """Reject an unavailable custom reflector before optimization starts."""
    async_gepa = pytest.importorskip("async_gepa")
    from social_jev import optim  # noqa: PLC0415 -- optional optimization dependency.

    monkeypatch.setattr(optim, "find_spec", lambda _name: None)
    monkeypatch.setattr(async_gepa, "optimize", lambda **_kwargs: pytest.fail("Started optimizer"))
    model = ParityModel()

    with pytest.raises(ImportError, match=r"custom reflection model.*uv pip install litellm"):
        model.optimize(
            query=Query(text="Relevant?", options=["Yes", "No"]),
            trainset=[{"state": "0", "label": 0}],
            reflection_lm="openai/example",
        )


def evaluate_candidate(model, batch, *, continuous, metric=None):
    pytest.importorskip("async_gepa")
    from social_jev.optim import AsyncGEPAAdapter, GEPAAdapter  # noqa: PLC0415

    query = Query(text="improved", options=["Even", "Odd"])
    candidate = {"query": query.model_dump_json()}
    if continuous:
        adapter = AsyncGEPAAdapter(model, query, metric)
        return asyncio.run(adapter.evaluate(batch, candidate, capture_traces=True))
    return GEPAAdapter(model, query, metric).evaluate(batch, candidate, capture_traces=True)


@pytest.mark.parametrize("continuous", [True, False])
def test_invalid_label_stops_optimization_before_inference(continuous):
    model = Mock()
    batch = [{"state": "2", "label": 0}, {"state": "3", "label": [0.1, 0.2]}]
    with pytest.raises(InvalidRequestError, match="sum to 1"):
        evaluate_candidate(model, batch, continuous=continuous)
    model.query.assert_not_called()
    model.aquery.assert_not_called()


def test_evaluation_accuracy_counts_exact_matches():
    """Average correct and incorrect predictions with the default metric."""
    model = ParityModel()
    query = Query(text="improved", options=["Even", "Odd"])
    data = [{"state": "2", "label": 0}, {"state": "4", "label": 1}]

    assert model.evaluate(queries=query, data=data).scores["accuracy"] == 0.5


@pytest.mark.parametrize("continuous", [True, False])
def test_default_optimization_scores_match_label_type(continuous):
    batch = [{"state": "2", "label": label} for label in (0, [1, 0], [0, 1], [0.8, 0.2])]
    result = evaluate_candidate(ParityModel(), batch, continuous=continuous)
    assert result.scores == pytest.approx([1.0, 1.0, 0.0, 0.96])


def test_custom_optimization_preserves_labels_scores_and_feedback():
    def custom_metric(predictions, labels):
        assert predictions == [[1.0, 0.0]]
        assert labels == [[0.8, 0.2]]
        return [0.25], "Prefer the second option"

    batch = [{"state": "2", "label": [0.8, 0.2]}]
    result = evaluate_candidate(ParityModel(), batch, continuous=False, metric=custom_metric)
    assert result.scores == [0.25]
    assert result.trajectories[0]["Feedback"]["metric_feedback"] == "Prefer the second option"


@pytest.mark.skipif(
    find_spec("async_gepa") is None,
    reason="Install the optim extra to exercise AsyncGEPA",
)
@pytest.mark.parametrize("continuous", [True, False])
def test_optimization_returns_the_winning_query_and_scores(monkeypatch, continuous):
    """Retry an invalid default rewrite and accept a valid rewrite through either loop."""
    httpx = pytest.importorskip("httpx2")
    original = Query(text="initial", options=["Even", "Odd"])
    improved = Query(text="improved", options=["Even", "Odd"])
    trainset = [{"state": "2", "label": 0}, {"state": "3", "label": 1}]
    valset = [{"state": "4", "label": 0}, {"state": "5", "label": 1}]
    option_counts = []

    def reflect(request):
        body = json.loads(request.content)
        assert request.url.host == "openrouter.ai"
        assert body["model"] == "z-ai/glm-5.3-flash"
        assert "A label of 1 means the second option." in body["messages"][0]["content"]
        options = [*improved.options, "Extra"] if not option_counts else improved.options
        option_counts.append(len(options))
        payload = json.dumps({"text": improved.text, "options": options})
        message = {"role": "assistant", "content": payload}
        if "tools" in body:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "test",
                        "type": "function",
                        "function": {
                            "name": body["tools"][0]["function"]["name"],
                            "arguments": payload,
                        },
                    }
                ],
            }
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )

    def propose(candidate, reflective_dataset, components_to_update):  # noqa: ARG001
        return {"query": improved.model_dump_json()}

    if continuous:
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        monkeypatch.setattr(
            httpx.HTTPTransport, "handle_request", lambda _, request: reflect(request)
        )
        kwargs = {"max_in_flight_proposals": 1}
    else:
        kwargs = {"scheduler": None, "custom_candidate_proposer": propose}

    model = ParityModel()
    optimization = model.optimize(
        query=original,
        trainset=trainset,
        valset=valset,
        reflection_minibatch_size=2,
        max_metric_calls=8,
        **kwargs,
    )

    assert isinstance(optimization, OptimizationResult)
    assert optimization.query == improved
    assert optimization.result.val_aggregate_scores == [0.0, 1.0]
    assert optimization.result.total_metric_calls == 8
    assert option_counts == ([3, 2] if continuous else [])
