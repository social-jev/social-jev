"""Exercise user-defined decision heads across model serialization boundaries."""

import json
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 -- exercise the alias in embedded heads.
from torch import nn

import social_jev
from social_jev.model import SocialJevConfig, SocialJevModel


class GatedHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.gate = nn.Linear(hidden_size, 8)
        self.out = nn.Linear(8, 1)
        self.register_buffer("scale", torch.tensor(1.25))

    def forward(self, x):
        return self.out(F.silu(self.gate(x))).squeeze(-1) * self.scale


def test_head_survives_export_in_clean_interpreter(checkpoint):
    spec = social_jev.SocialJevSpec(backbone=checkpoint, decision_head=GatedHead)
    config = SocialJevConfig.from_pretrained(checkpoint)
    assert spec.decision_head is not None
    config.replace_decision_head(spec.decision_head)
    model = SocialJevModel(config, decision_head=GatedHead)
    with torch.no_grad():
        model.decision_head.scale.fill_(3.25)
    model.save_pretrained(checkpoint)
    saved = json.loads((checkpoint / "config.json").read_text())
    assert saved["schema"] == 2
    assert saved["decision_head"]["type"] == "custom"
    assert saved["decision_head"]["class_name"] == "GatedHead"
    assert "test_head_survives" not in saved["decision_head"]["definition"]
    with pytest.raises(ValueError, match="trust_remote_code"):
        social_jev.SocialJev.from_pretrained(checkpoint)
    command = """
import json
import torch
from pathlib import Path
from social_jev import SocialJev
model = SocialJev.from_pretrained(Path.cwd(), trust_remote_code=True)
head = model.engine.model.decision_head
state = {key: tensor.tolist() for key, tensor in head.state_dict().items()}
print(json.dumps([state, head(torch.ones(1, 128)).item()]))
"""
    result = subprocess.run(
        [sys.executable, "-c", command], cwd=checkpoint, check=True, capture_output=True, text=True
    )
    state, score = json.loads(result.stdout)
    assert state == {key: value.tolist() for key, value in model.decision_head.state_dict().items()}
    # Float32 reductions can round differently across CPU processes.
    expected = model.decision_head(torch.ones(1, 128)).item()
    assert score == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("trust", [False, "false"])
def test_saved_settings_cannot_authorize_code_execution(checkpoint, trust):
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    config.update(
        trust_remote_code=True,
        decision_head={
            "type": "custom",
            "class_name": "Head",
            "definition": "raise AssertionError()",
        },
    )
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="trust_remote_code"):
        social_jev.SocialJev.from_pretrained(checkpoint, trust_remote_code=trust)


def test_dcp_restores_custom_head(checkpoint):
    import torch.distributed.checkpoint as dcp  # noqa: PLC0415 -- DCP only.

    spec = social_jev.SocialJevSpec(checkpoint, decision_head=GatedHead)
    config = SocialJevConfig.from_pretrained(checkpoint)
    assert spec.decision_head is not None
    config.replace_decision_head(spec.decision_head)
    model = SocialJevModel(config, decision_head=GatedHead)
    with pytest.warns(UserWarning, match="torch.distributed"):
        dcp.save(model.state_dict(), checkpoint_id=checkpoint, no_dist=True)
    config.save_pretrained(checkpoint)
    with pytest.raises(ValueError, match="trust_remote_code"):
        social_jev.SocialJev.from_pretrained(checkpoint)
    with pytest.warns(UserWarning, match="torch.distributed"):
        loaded = social_jev.SocialJev.from_pretrained(checkpoint, trust_remote_code=True)
    torch.testing.assert_close(loaded.engine.model.state_dict(), model.state_dict())


@pytest.mark.parametrize("squeeze", [False, True])
def test_invalid_head_output_is_rejected(checkpoint, squeeze):
    class ColumnHead(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.linear = nn.Linear(hidden_size, 1)

        def forward(self, x):
            return self.linear(x).squeeze() if squeeze else self.linear(x)

    with pytest.raises(ValueError, match="num_options"):
        SocialJevModel(SocialJevConfig.from_pretrained(checkpoint), decision_head=ColumnHead)


def test_rejects_nonpersistent_buffers_before_materialization(checkpoint):
    class TransientHead(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.register_buffer("factor", torch.ones(hidden_size), persistent=False)

    config = SocialJevConfig.from_pretrained(checkpoint)
    with torch.device("meta"), pytest.raises(ValueError, match="persistent"):
        SocialJevModel(config, decision_head=TransientHead)


def test_legacy_linear_head_preserves_predictions(checkpoint):
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    assert config["decision_head"] == {"type": "linear"}
    before = SocialJevModel.from_pretrained(checkpoint)
    del config["schema"]
    config["decision_head"] = {
        "type": "linear",
        "activation": "gelu",
        "dims": [1],
        "layernorm": False,
    }
    path.write_text(json.dumps(config))
    after = SocialJevModel.from_pretrained(checkpoint)
    hidden = torch.randn(4, 128)
    torch.testing.assert_close(before.decision_head(hidden), after.decision_head(hidden))
    after.save_pretrained(checkpoint)
    assert json.loads(path.read_text())["decision_head"] == {"type": "linear"}


def test_unknown_schema_fails_before_loading_weights(checkpoint):
    path = checkpoint / "config.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "schema": 999}))
    with pytest.raises(ValueError, match="schema"):
        SocialJevModel.from_pretrained(checkpoint)
