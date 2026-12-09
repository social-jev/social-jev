import json
from datetime import UTC, datetime
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest
from datasets import Dataset, IterableDataset
from pydantic import ValidationError

from social_jev.contribute import Metadata, contribution_name, donate


@pytest.fixture
def metadata():
    return Metadata(
        citation="Müller, Anna; Smith, John; Rossi, Maria 2025 Political Stance in Debates",
        description="Statements about public transport.",
        tasks=["stance-detection"],
        languages=["de"],
        source="https://example.org/debates",
        licenses=["cc-by-4.0"],
        metadata={"collection": "Transport", "year": 2025},
    )


@pytest.fixture
def example():
    return {
        "state": "  More buses, please.\n",
        "query": "Supports public transport?",
        "options": ["Supports", "Opposes"],
        "label": 0,
    }


@pytest.fixture
def upload(monkeypatch):
    captured = {}
    api = Mock()
    api.file_exists.return_value = False
    monkeypatch.setattr("social_jev.contribute.HfApi", lambda: api)

    def push(dataset, repo_id, **kwargs):
        captured.update(kwargs, repo_id=repo_id)
        # Exercise real Arrow/Parquet writing, replacing only the network upload.
        buffer = BytesIO()
        dataset.to_parquet(buffer)
        captured["rows"] = pq.read_table(buffer).to_pylist()
        return SimpleNamespace(pr_url="https://example.org/discussions/1", pr_revision="refs/pr/1")

    monkeypatch.setattr(IterableDataset, "push_to_hub", push)
    return api, captured


@pytest.mark.parametrize("shape", ["list", "dataset", "stream", "generator"])
@pytest.mark.parametrize("label", [0, [0.75, 0.25]])
def test_donate_preserves_rows_and_attaches_metadata_to_same_pr(
    metadata, example, upload, shape, label
):
    api, captured = upload
    rows = [example | {"label": label}, example | {"state": "Fewer buses.", "label": label}]
    data = rows
    if shape == "dataset":
        data = Dataset.from_list(rows)
    elif shape == "stream":
        data = Dataset.from_list(rows).to_iterable_dataset()
    elif shape == "generator":
        data = (row for row in rows)

    url = donate(data, metadata)

    assert url == "https://example.org/discussions/1"
    assert captured["rows"] == rows
    assert captured["repo_id"] == "social-jev/data-contributions"
    assert captured["create_pr"] is True
    assert captured["split"] == "train"
    assert captured["config_name"].startswith("muller-et-al-2025-political-stance-in-")
    api.upload_file.assert_called_once()
    arguments = api.upload_file.call_args.kwargs
    assert arguments["revision"] == "refs/pr/1"
    assert arguments["repo_id"] == "social-jev/data-contributions"
    assert arguments["path_in_repo"] == f"{captured['config_name']}/metadata.json"
    assert json.loads(arguments["path_or_fileobj"]) == metadata.model_dump()


@pytest.mark.parametrize(
    ("citation", "prefix"),
    [
        ("Müller 2025 Political Stance in Debates", "muller-2025-political-stance-in"),
        (
            "Müller, Anna; Smith, John 2025 Political Stance in Debates, Journal / DOI",
            "muller-smith-2025-political-stance-in",
        ),
        (
            "Müller; Smith; Rossi 2025 Political Stance in Debates",
            "muller-et-al-2025-political-stance-in",
        ),
        ("王, 明 2025 Political Stance in Debates", "王-2025-political-stance-in"),
        (
            "Smith 2025 Understanding Parliamentary Classification",
            "smith-2025-understanding-parliamentary",
        ),
    ],
)
def test_contribution_name_uses_citation_and_utc_minute(monkeypatch, metadata, citation, prefix):
    class Clock:
        @staticmethod
        def now(timezone):
            assert timezone == UTC
            return datetime(2026, 12, 10, 0, 15, 32, tzinfo=UTC)

    monkeypatch.setattr("social_jev.contribute.datetime", Clock)
    validated = Metadata.model_validate(metadata.model_dump() | {"citation": citation})
    assert contribution_name(validated.citation) == f"{prefix}-2026-12-10--00-15"


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"citation": "Smith No year or title"}, "citation"),
        ({"citation": "Smith 2025"}, "citation"),
        ({"description": "  "}, "description"),
        ({"tasks": ["unknown"]}, "tasks"),
        ({"tasks": []}, "tasks"),
        ({"languages": ["zz"]}, "languages"),
        ({"languages": ["CH"]}, "languages"),
        ({"languages": ["eng"]}, "languages"),
        ({"languages": []}, "languages"),
        ({"source": ""}, "source"),
        ({"licenses": []}, "licenses"),
        ({"licenses": [" "]}, "licenses"),
    ],
)
def test_metadata_reports_invalid_field(metadata, change, field):
    with pytest.raises(ValidationError) as error:
        Metadata.model_validate(metadata.model_dump() | change)
    assert error.value.errors()[0]["loc"][0] == field


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"state": ""}, "state"),
        ({"query": " "}, "query"),
        ({"options": []}, "options"),
        ({"options": ["A", "A"]}, "options"),
        ({"options": ["A", " "]}, "options"),
        ({"label": -1}, "label"),
        ({"label": 2}, "label"),
        ({"label": True}, "label"),
        ({"label": "0"}, "label"),
        ({"label": [1.0]}, "label"),
        ({"label": [0.2, 0.3]}, "label"),
        ({"label": [-0.2, 1.2]}, "label"),
        ({"label": [float("nan"), 0.0]}, "label"),
    ],
)
def test_invalid_later_row_does_not_report_success(metadata, example, upload, change, field):
    api, _ = upload
    with pytest.raises(ValidationError) as error:
        donate(iter([example, example | change]), metadata)
    assert error.value.errors()[0]["loc"][0] == field
    api.upload_file.assert_not_called()


def test_empty_dataset_is_rejected_before_contacting_hub(metadata, upload):
    api, captured = upload
    with pytest.raises(ValueError, match="empty dataset"):
        donate(iter([]), metadata)
    api.file_exists.assert_not_called()
    assert not captured


def test_existing_contribution_is_not_overwritten(metadata, example, upload):
    api, captured = upload
    api.file_exists.return_value = True
    with pytest.raises(ValueError, match="Contribution already exists"):
        donate([example], metadata)
    assert not captured
    api.upload_file.assert_not_called()


def test_metadata_upload_failure_is_propagated(metadata, example, upload):
    api, _ = upload
    api.upload_file.side_effect = RuntimeError("Upload rejected")
    with pytest.raises(RuntimeError, match="Upload rejected"):
        donate([example], metadata)
