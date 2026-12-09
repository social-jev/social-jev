"""Validated dataset donations through Hugging Face pull requests."""

import re
import unicodedata
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from math import isclose
from typing import Annotated, Literal

from datasets import Dataset, DatasetInfo, IterableDataset
from datasets.iterable_dataset import ExamplesIterable
from huggingface_hub import HfApi
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictInt,
    StringConstraints,
    ValidationInfo,
    field_validator,
)

SUBMISSIONS_REPO = "social-jev/data-contributions"
MAX_NAMED_AUTHORS = 2
MAX_TITLE_LENGTH = 30
CITATION_PATTERN = (
    r"^(?P<authors>[^,;\n]+(?:,\s*[^,;\n]+)?"
    r"(?:;\s*[^,;\n]+(?:,\s*[^,;\n]+)?)*)"
    r"\s+(?P<year>[0-9]{4})"
    r"\s+(?P<title>[^,\s][^,\n]*)"
    r"(?:,\s*.+)?$"
)

# ISO 639-1 codes: https://www.loc.gov/standards/iso639-2/php/code_list.php
LANGUAGE_CODES = frozenset(
    "aa ab ae af ak am an ar as av ay az ba be bg bi bm bn bo br bs ca ce ch co "  # noqa: SIM905
    "cr cs cu cv cy da de dv dz ee el en eo es et eu fa ff fi fj fo fr fy ga gd "
    "gl gn gu gv ha he hi ho hr ht hu hy hz ia id ie ig ii ik io is it iu ja jv "
    "ka kg ki kj kk kl km kn ko kr ks ku kv kw ky la lb lg li ln lo lt lu lv mg "
    "mh mi mk ml mn mr ms mt my na nb nd ne ng nl nn no nr nv ny oc oj om or os "
    "pa pi pl ps pt qu rm rn ro ru rw sa sc sd se sg si sk sl sm sn so sq sr ss "
    "st su sv sw ta te tg th ti tk tl tn to tr ts tt tw ty ug uk ur uz ve vi vo "
    "wa wo xh yi yo za zh zu".split()
)


# --- Metadata and examples ---------------------------------------------------


type Task = Literal[
    "text-classification",
    "sentiment-analysis",
    "stance-detection",
    "topic-classification",
    "intent-classification",
    "natural-language-inference",
    "semantic-similarity",
    "question-answering",
    "named-entity-recognition",
    "relation-extraction",
]
"""NLP task categories describing the donated examples."""

type NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
"""Nonempty metadata text with surrounding whitespace removed."""


def validate_language(code: str) -> str:
    if code not in LANGUAGE_CODES:
        message = f"Unknown ISO 639-1 language code: {code!r}"
        raise ValueError(message)
    return code


class Metadata(BaseModel):
    """Description, provenance and task categories of a donated dataset.

    Args:
        citation: Authors, year and title. Separate authors with semicolons;
            use ``Surname, Given names`` or surnames alone. Details after the
            title are optional and start with a comma.
        description: What the dataset contains and what its labels mean.
        tasks: NLP task categories represented by the examples.
        languages: ISO 639-1 language codes, such as ``de`` or ``en``.
        source: Where the data originated, such as a URL or citation.
        licenses: License identifiers applying to the donated data.
        metadata: Additional JSON-compatible information about the dataset.
    """

    model_config = ConfigDict(extra="forbid")

    citation: Annotated[str, StringConstraints(pattern=CITATION_PATTERN)]
    description: NonEmptyString
    tasks: list[Task] = Field(min_length=1)
    languages: list[Annotated[str, AfterValidator(validate_language)]] = Field(min_length=1)
    source: NonEmptyString
    licenses: list[NonEmptyString] = Field(min_length=1)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)


class Example(BaseModel):
    """One labelled dataset row, including its own question and options.

    Args:
        state: Text being classified, preserved as supplied.
        query: Question to answer about the state.
        options: Distinct, nonempty answers in label order.
        label: Zero-based option index or a probability distribution over options.
    """

    model_config = ConfigDict(extra="forbid")

    state: str = Field(min_length=1)
    query: NonEmptyString
    options: list[NonEmptyString] = Field(min_length=1)
    label: StrictInt | list[Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]]

    @field_validator("options")
    @classmethod
    def validate_options(cls, options: list[str]) -> list[str]:
        if len(options) != len(set(options)):
            message = "Options must be distinct."
            raise ValueError(message)
        return options

    @field_validator("label")
    @classmethod
    def validate_label(cls, label: int | list[float], info: ValidationInfo) -> int | list[float]:
        # Invalid options already have their own field error.
        if "options" not in info.data:
            return label
        count = len(info.data["options"])
        if isinstance(label, int):
            if not 0 <= label < count:
                message = f"Label must be an option index between 0 and {count - 1}."
                raise ValueError(message)
        elif len(label) != count or not isclose(sum(label), 1.0, abs_tol=1e-6):
            message = "Label probabilities must have one value per option and sum to 1."
            raise ValueError(message)
        return label


# --- Donation ---------------------------------------------------------------


def contribution_name(citation: str) -> str:
    """Abbreviate a validated citation and append the UTC submission minute."""
    match = re.fullmatch(CITATION_PATTERN, citation)
    assert match is not None
    surnames = [author.split(",", maxsplit=1)[0].strip() for author in match["authors"].split(";")]
    authors = "-".join(surnames) if len(surnames) <= MAX_NAMED_AUTHORS else f"{surnames[0]}-et-al"
    words = match["title"].split()[:3]
    while len(" ".join(words)) > MAX_TITLE_LENGTH and len(words) > 1:
        words.pop()
    name = f"{authors}-{match['year']}-{' '.join(words)}"
    name = unicodedata.normalize("NFKD", name)
    name = "".join(character for character in name if not unicodedata.combining(character))
    name = re.sub(r"[^\w]+", "-", name.lower()).strip("-")
    return f"{name}-{datetime.now(UTC):%Y-%m-%d--%H-%M}"


def donate(data: Iterable[Mapping[str, object]], metadata: Metadata) -> str:
    """A dataset contribution submitted as a Hugging Face pull request.

    Validate rows as they are consumed and upload Parquet through Datasets.
    Uses the local Hugging Face login and the fixed submissions repository.
    Each contribution has a citation-based config with a train split. Public
    repository submissions are visible before merging. If a later row or
    upload fails, earlier uploads may remain; the call raises instead of
    returning a successful submission URL. Datasets controls upload buffering;
    version 4.1.1 buffers a whole Parquet shard in memory.

    Args:
        data: An iterable of dictionaries with state, query, options and label.
            A Dataset, streaming dataset, list or one-use iterator is accepted.
            Labels must consistently be option indices or probability lists.
        metadata: Validated dataset citation, description, tasks and provenance.

    Returns:
        URL of the PR containing Parquet data and contribution metadata.

    Raises:
        pydantic.ValidationError: A row has missing or invalid fields.
        ValueError: The input is empty or the contribution name already exists.
        huggingface_hub.errors.HfHubHTTPError: The Hub rejects an upload.
    """
    rows = iter(data)
    try:
        first = Example.model_validate(next(rows)).model_dump()
    except StopIteration:
        message = "Cannot donate an empty dataset."
        raise ValueError(message) from None

    def examples():
        yield 0, first
        for index, row in enumerate(rows, start=1):
            yield index, Example.model_validate(row).model_dump()

    # from_generator hashes its closure and cannot capture a one-use iterator.
    # Explicit features also prevent schema inference from consuming its first rows.
    dataset = IterableDataset(
        ExamplesIterable(examples, {}),
        info=DatasetInfo(features=Dataset.from_list([first]).features),
    )
    config_name = contribution_name(metadata.citation)
    api = HfApi()
    if api.file_exists(
        repo_id=SUBMISSIONS_REPO,
        repo_type="dataset",
        filename=f"{config_name}/metadata.json",
        revision="main",
    ):
        message = f"Contribution already exists: {config_name}"
        raise ValueError(message)

    submission = dataset.push_to_hub(
        SUBMISSIONS_REPO,
        config_name=config_name,
        split="train",
        create_pr=True,
        commit_message=f"Contribute {config_name}",
        commit_description=metadata.description,
    )
    api.upload_file(
        repo_id=SUBMISSIONS_REPO,
        repo_type="dataset",
        revision=submission.pr_revision,
        path_in_repo=f"{config_name}/metadata.json",
        path_or_fileobj=metadata.model_dump_json(indent=2).encode(),
        commit_message="Add contribution metadata",
    )
    assert submission.pr_url is not None
    return submission.pr_url
