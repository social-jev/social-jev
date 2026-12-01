"""The shared executor runs ordinary package workflows and returns their result."""

import os
from unittest.mock import Mock

import cloudpickle
import pytest

from social_jev import Query, Request, SocialJev
from social_jev.integrations.jobs import ComputeProvider, execute_decorated_user_function


class InProcessProvider(ComputeProvider):
    """Use the real serialization boundary without renting compute."""

    def submit_function(self, serialized_call):
        return Mock(result=lambda: execute_decorated_user_function(serialized_call))


def test_inference_and_evaluation_use_normal_package_paths(checkpoint):
    @InProcessProvider()
    def workflow(path):
        model = SocialJev.from_pretrained(path)
        query = Query(text="Q", options=["A", "B"])
        try:
            predictions = model.query(Request(state="S", queries=[query]))
            evaluation = model.evaluate(data=[{"state": "S", "label": 0}], queries=query)
            return predictions, evaluation
        finally:
            model.stop()

    predictions, evaluation = workflow(checkpoint)
    assert sum(predictions[0][0].probabilities.values()) == pytest.approx(1)
    assert evaluation.scores["accuracy"] == float(predictions[0][0].choice == "A")


@pytest.mark.parametrize("previous", [None, "existing"])
def test_executor_restores_process_marker_after_failure(monkeypatch, previous):
    if previous is None:
        monkeypatch.delenv("SOCIAL_JEV_REMOTE_JOB", raising=False)
    else:
        monkeypatch.setenv("SOCIAL_JEV_REMOTE_JOB", previous)

    def fail():
        assert os.environ["SOCIAL_JEV_REMOTE_JOB"] == "1"
        message = "failed remotely"
        raise ValueError(message)

    with pytest.raises(ValueError, match="failed remotely"):
        execute_decorated_user_function(cloudpickle.dumps((fail, (), {})))
    assert os.environ.get("SOCIAL_JEV_REMOTE_JOB") == previous


def test_file_executor_deletes_arguments_even_if_user_function_fails(tmp_path):
    from social_jev.integrations.jobs import execute_from_file  # noqa: PLC0415

    def fail():
        message = "user function failed"
        raise ValueError(message)

    arguments = tmp_path / "arguments.pkl"
    arguments.write_bytes(cloudpickle.dumps((fail, (), {})))
    with pytest.raises(ValueError, match="user function failed"):
        execute_from_file(str(tmp_path))
    assert not arguments.exists()
    assert not (tmp_path / "result.pkl").exists()
