import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest
from datasets import Dataset, IterableDataset
from pydantic import ValidationError

from social_jev.contribute import Donation, contribution_name
from social_jev.data import Sample

METADATA = Donation.Metadata(
    citation="Müller, Anna; Smith, John; Rossi, Maria 2025 Political Stance in Debates",
    dataset_description=(
        "English statements from public parliamentary debates about transport policy, "
        "covering bus services, railway funding, fares, and access to transport across "
        "urban and rural areas."
    ),
    tasks_description=(
        "Each query asks whether a statement supports expanding public transport. "
        "Labels identify the correct option in the supplied order, distinguishing "
        "support, opposition, and no expressed position."
    ),
    languages=["de"],
    licenses=["cc-by-4.0"],
)
ROW: dict = {
    "messages": [
        {"role": "state", "content": "  More buses, please.\n"},
        {"role": "query", "content": "Supports public transport?"},
        {"role": "option", "content": "Supports"},
        {"role": "option", "content": "Opposes"},
        {"role": "query", "content": "Policy area?"},
        {"role": "option", "content": "Transport"},
        {"role": "option", "content": "Education"},
    ],
    "labels": [0, 0],
}


@pytest.mark.parametrize("shape", ["list", "dataset", "stream", "generator", "samples"])
@pytest.mark.parametrize("labels", [[0, 0], [[0.75, 0.25], [1.0, 0.0]]])
def test_submit_uploads_training_rows_and_metadata(monkeypatch, capsys, shape, labels):
    row = ROW | {"labels": labels}
    rows = [row, row]
    dataset = Dataset.from_list(rows)
    data = {
        "list": rows,
        "dataset": dataset,
        "stream": dataset.to_iterable_dataset(),
        "generator": (item for item in rows),
        "samples": [Sample(**item) for item in rows],
    }[shape]
    api = Mock()
    api.file_exists.return_value = False
    monkeypatch.setattr("social_jev.contribute.HfApi", lambda: api)

    def push(dataset, repo_id, **kwargs):
        assert repo_id == "social-jev/data-contributions"
        assert kwargs["create_pr"] is True
        assert kwargs["split"] == "train"
        assert kwargs["config_name"].startswith("muller-et-al-2025-political-stance-in-")
        buffer = BytesIO()
        dataset.to_parquet(buffer)
        assert pq.read_table(buffer).to_pylist() == rows
        return SimpleNamespace(pr_url="https://example.org/pr/1", pr_revision="refs/pr/1")

    monkeypatch.setattr(IterableDataset, "push_to_hub", push)
    assert Donation(data, METADATA).submit() == "https://example.org/pr/1"
    assert "Thank you for contributing to SocialJev!" in capsys.readouterr().out
    api.upload_file.assert_called_once()
    arguments = api.upload_file.call_args.kwargs
    assert arguments["revision"] == "refs/pr/1"
    assert arguments["path_in_repo"].endswith("/metadata.json")
    assert json.loads(arguments["path_or_fileobj"]) == METADATA.model_dump(exclude_none=True)


@pytest.mark.parametrize(("field", "value"), [("citation", "No year"), ("languages", ["zz"])])
def test_metadata_rejects_invalid_citation_and_language(field, value):
    with pytest.raises(ValidationError):
        Donation.Metadata.model_validate(METADATA.model_dump() | {field: value})


def test_name_abbreviates_authors_and_title_with_minute_timestamp():
    name = contribution_name(METADATA.citation)
    prefix, timestamp = name.rsplit("-in-", maxsplit=1)
    assert prefix == "muller-et-al-2025-political-stance"
    assert len(timestamp) == len("2026-12-10--00-15")


def test_single_option_fails_before_upload(monkeypatch):
    api = Mock()
    monkeypatch.setattr("social_jev.contribute.HfApi", api)
    with pytest.raises(ValidationError, match="at least two options"):
        Donation([ROW | {"messages": ROW["messages"][:-1]}], METADATA).submit()
    api.assert_not_called()


def test_invalid_message_order_fails_before_upload(monkeypatch):
    api = Mock()
    monkeypatch.setattr("social_jev.contribute.HfApi", api)
    with pytest.raises(ValueError, match="Please start each sample"):
        Donation([ROW | {"messages": ROW["messages"][1:]}], METADATA).submit()
    api.assert_not_called()


@pytest.mark.parametrize("field", ["dataset_description", "tasks_description"])
@pytest.mark.parametrize("text", ["x" * 100, "a " * 20])
def test_descriptions_require_both_length_and_word_count(field, text):
    with pytest.raises(ValidationError, match=field) as error:
        Donation.Metadata.model_validate(METADATA.model_dump() | {field: text})
    assert "20 words and 100 characters" in str(error.value)


@pytest.mark.parametrize("field", ["dataset_description", "tasks_description"])
def test_description_accepts_minimum_length_paragraph(field):
    text = "word " * 19 + "words"
    metadata = Donation.Metadata.model_validate(METADATA.model_dump() | {field: f"  {text}  "})
    assert getattr(metadata, field) == text
