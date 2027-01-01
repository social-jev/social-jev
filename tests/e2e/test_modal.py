"""Exercise Modal's decorator using its native call lifecycle without renting GPUs."""

import sys
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import cloudpickle
import pytest
from fastapi.testclient import TestClient

from social_jev import SocialJev
from social_jev.integrations import Modal


@pytest.fixture
def modal_sdk(monkeypatch):
    sdk = Mock()
    sdk.enable_output.return_value = nullcontext()
    sdk.App.return_value.run.return_value = nullcontext()
    sdk.App.return_value.function.side_effect = lambda **_kwargs: (
        lambda fn: SimpleNamespace(
            spawn=lambda arguments: SimpleNamespace(
                object_id="call",
                get=lambda: fn(arguments),
            )
        )
    )
    monkeypatch.setitem(sys.modules, "modal", sdk)
    return sdk


def test_modal_returns_function_result_and_commits_volumes(modal_sdk, capsys):
    volume = Mock()
    image = Mock()

    @Modal(image=image, volumes={"/runs": volume}, requirements=["datasets"])
    def calculate(number, *, increment):
        print("remote output")
        return {"answer": number + increment}

    assert calculate(3, increment=4) == {"answer": 7}
    volume.commit.assert_called_once()
    modal_sdk.App.return_value.run.assert_called_once_with(detach=True)
    assert image.uv_pip_install.call_args.args[-1] == "datasets"
    assert "remote output" in capsys.readouterr().out


def test_modal_commits_on_function_failure(modal_sdk):
    volume = Mock()

    @Modal(volumes={"/runs": volume})
    def fail():
        message = "function failed"
        raise ValueError(message)

    with pytest.raises(ValueError, match="function failed"):
        fail()
    volume.commit.assert_called_once()
    assert modal_sdk.App.return_value.function.call_args.kwargs["retries"] == 0


def test_modal_disconnect_closes_observation_without_cancelling(modal_sdk):
    call = Mock()
    call.get.side_effect = ConnectionError("connection lost")
    modal_sdk.App.return_value.function.side_effect = lambda **_kwargs: (
        lambda _fn: SimpleNamespace(spawn=lambda _arguments: call)
    )
    with pytest.raises(ConnectionError, match="connection lost"):
        Modal()(lambda: 1)()
    call.cancel.assert_not_called()
    modal_sdk.App.return_value.stop.assert_not_called()


def test_modal_endpoint_is_deployed_instead_of_spawned(modal_sdk, checkpoint):
    modal_sdk.concurrent.side_effect = lambda **_kwargs: lambda fn: fn
    modal_sdk.asgi_app.side_effect = lambda: lambda fn: fn
    factory = []
    function = Mock()
    function.get_web_url.return_value = "https://model.modal.run"

    def register(**_kwargs):
        def decorate(fn):
            factory.append(fn)
            return function

        return decorate

    modal_sdk.App.return_value.function.side_effect = register
    provider = Modal(gpu="L40S")
    serialized_call = cloudpickle.dumps((SocialJev.from_pretrained, (checkpoint,), {}))
    assert (
        provider.deploy_endpoint(serialized_call, "token", startup=ExitStack())
        == "https://model.modal.run"
    )
    with TestClient(factory[0]()) as client:
        response = client.post("/stop", headers={"X-Api-Key": "token"})
        assert response.status_code == 202

    name = modal_sdk.App.call_args.args[0]
    modal_sdk.App.lookup.assert_called_once_with(name)
    modal_sdk.App.lookup.return_value.stop.assert_called_once_with()
    modal_sdk.App.return_value.deploy.assert_called_once()
    options = modal_sdk.App.return_value.function.call_args.kwargs
    assert options["min_containers"] == options["max_containers"] == 1
    function.spawn.assert_not_called()


@pytest.mark.parametrize("stage", ["deploy", "url", "ready", "success"])
def test_endpoint_startup_stops_only_failed_deployments(modal_sdk, monkeypatch, tmp_path, stage):
    from pathlib import Path  # noqa: PLC0415

    from social_jev.integrations.core import RemoteInferenceClient  # noqa: PLC0415

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    function = Mock()
    function.get_web_url.return_value = "https://endpoint.modal.run"
    modal_sdk.App.return_value.function.side_effect = lambda **_kwargs: lambda _fn: function
    failure = RuntimeError("setup failed")
    if stage == "deploy":
        modal_sdk.App.return_value.deploy.side_effect = failure
    if stage == "url":
        function.get_web_url.side_effect = failure
    monkeypatch.setattr(
        RemoteInferenceClient,
        "wait_until_ready",
        Mock(side_effect=failure if stage == "ready" else None),
    )
    if stage == "success":
        model = Modal().endpoint()(lambda: None)()
        modal_sdk.App.return_value.stop.assert_not_called()
        model.engine.close()
    else:
        with pytest.raises(RuntimeError, match="setup failed"):
            Modal().endpoint()(lambda: None)()
        modal_sdk.App.return_value.stop.assert_called_once()
