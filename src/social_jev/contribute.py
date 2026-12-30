"""Validated dataset donations through Hugging Face pull requests."""

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, cast

from datasets import Dataset, DatasetInfo, IterableDataset
from datasets.iterable_dataset import ExamplesIterable
from huggingface_hub import HfApi
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    TypeAdapter,
    field_validator,
)

from .data import Sample
from .types import Query

SUBMISSIONS_REPO = "social-jev/data-contributions"
SAMPLE_VALIDATOR = TypeAdapter(Sample)
MAX_NAMED_AUTHORS = 2
MAX_TITLE_LENGTH = 30
MIN_DESCRIPTION_CHARACTERS = 100
MIN_DESCRIPTION_WORDS = 20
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


# --- Contribution metadata ---------------------------------------------------


type NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
"""Nonempty metadata text with surrounding whitespace removed."""


def validate_language(code: str) -> str:
    """Check that the dataset language has a two-letter ISO 639-1 code."""
    if code not in LANGUAGE_CODES:
        message = (
            f"We couldn't recognise the language code {code!r}. "
            "Please use a two-letter ISO 639-1 code, such as 'en' or 'de'."
        )
        raise ValueError(message)
    return code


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


def validate_sample(sample: Sample | Mapping[str, object]) -> dict:
    """Validate a labelled sample and return its messages and labels."""
    values = (
        {"messages": sample.messages, "labels": sample.labels}
        if isinstance(sample, Sample)
        else sample
    )
    messages = cast("list[dict[str, str]]", values["messages"])
    roles = " ".join(message["role"] for message in messages)
    if not re.fullmatch(r"state(?: query(?: option)+)+", roles):
        message = (
            "Please start each sample with a state, then add its queries "
            "with at least two distinct options per query."
        )
        raise ValueError(message)
    sample = SAMPLE_VALIDATOR.validate_python(values)
    if sample.labels is None:
        message = "Please include one label per query: an option index or a probability vector."
        raise ValueError(message)
    if any(not message["content"].strip() for message in sample.messages):
        message = "Please add text to each state, query and option; one of these is empty."
        raise ValueError(message)
    starts = [index for index, message in enumerate(sample.messages) if message["role"] == "query"]
    for start, end in zip(starts, [*starts[1:], len(sample.messages)], strict=True):
        Query(
            text=sample.messages[start]["content"],
            options=[message["content"] for message in sample.messages[start + 1 : end]],
        )
    return {"messages": sample.messages, "labels": sample.labels}


@dataclass
class Donation:
    """A labeled dataset and its provenance, ready for review by SocialJev.

    Constructing a donation keeps the data local. Calling submit() makes
    the data and metadata public on the Hugging Face Hub.

    Args:
        data: Iterable of samples or mappings with messages and labels.
            Use the same label representation throughout the dataset.
            Lists, generators and Hugging Face datasets are supported.
        metadata: Description, citation and licensing information.

    Examples:
        Describe a labeled dataset and prepare it locally for review.

        >>> from social_jev.contribute import Donation
        >>> from social_jev.data import Sample
        >>> sample = Sample(
        ...     messages=[
        ...         {"role": "state", "content": "Two bus routes opened."},
        ...         {"role": "query", "content": "Which policy area?"},
        ...         {"role": "option", "content": "Transport"},
        ...         {"role": "option", "content": "Education"},
        ...     ],
        ...     labels=[0],
        ... )
        >>> metadata = Donation.Metadata(
        ...     citation="Lee, Sam 2026 City services",
        ...     dataset_description=(
        ...         "The dataset contains short fictional council notices about changes "
        ...         "to public transport and education in three cities over one year."
        ...     ),
        ...     tasks_description=(
        ...         "Each question asks which policy area a notice covers. The label "
        ...         "is the index of the option selected by the annotator."
        ...     ),
        ...     languages=["en"],
        ...     licenses=["CC-BY-4.0"],
        ... )
        >>> donation = Donation(data=[sample], metadata=metadata)
    """

    class Metadata(BaseModel):
        """The public description, source and license of a donated dataset.

        Args:
            citation: Authors, year and title. Separate authors with semicolons.
                Use ``Surname, Given names`` or surnames alone. Details after the
                title are optional and start with a comma.
            dataset_description: What the data contains, its origin and scope.
                At least 100 characters and 20 words.
            tasks_description: What the queries ask and how to interpret the labels.
                At least 100 characters and 20 words.
            languages: ISO 639-1 language codes, such as ``de`` or ``en``.
            licenses: License identifiers applying to the donated data.
            email: Optional contact email, published with your submission.
            metadata: Additional JSON-compatible information about the dataset.

        Raises:
            pydantic.ValidationError: The citation, descriptions, languages or
                licenses do not meet the submission requirements.

        Examples:
            >>> from social_jev.contribute import Donation
            >>> metadata = Donation.Metadata(
            ...     citation="Lee, Sam 2026 City services",
            ...     dataset_description=(
            ...         "The dataset contains short fictional council notices about changes "
            ...         "to public transport and education in three cities over one year."
            ...     ),
            ...     tasks_description=(
            ...         "Each question asks which policy area a notice covers. The label "
            ...         "is the index of the option selected by the annotator."
            ...     ),
            ...     languages=["en"],
            ...     licenses=["CC-BY-4.0"],
            ... )
        """

        model_config = ConfigDict(extra="forbid")

        citation: Annotated[str, StringConstraints(pattern=CITATION_PATTERN)]
        dataset_description: str
        tasks_description: str
        languages: list[Annotated[str, AfterValidator(validate_language)]] = Field(min_length=1)
        licenses: list[NonEmptyString] = Field(min_length=1)
        email: NonEmptyString | None = None
        metadata: dict[str, JsonValue] = Field(default_factory=dict)

        @field_validator("dataset_description", "tasks_description")
        @classmethod
        def validate_description(cls, value: str) -> str:
            """Trim the description and enforce both the word and character minimums."""
            value = value.strip()
            if (
                len(value) < MIN_DESCRIPTION_CHARACTERS
                or len(value.split()) < MIN_DESCRIPTION_WORDS
            ):
                message = (
                    "Please tell us a little more so we can understand "
                    "and review your contribution. "
                    f"Use at least {MIN_DESCRIPTION_WORDS} words "
                    f"and {MIN_DESCRIPTION_CHARACTERS} characters."
                )
                raise ValueError(message)
            return value

    data: Iterable[Sample | Mapping[str, object]]
    metadata: Metadata

    def submit(self) -> str:
        """Submit your data as a public pull request for review.

        Sign in with `hf auth login` before submitting. Your data and metadata,
        including any contact email, will be publicly visible.

        Returns:
            The submission's pull request URL.

        Raises:
            ValueError: A sample is invalid, the dataset is empty, or a contribution
                with the same citation-based name already exists.
            huggingface_hub.errors.HfHubHTTPError: Authentication or upload fails.

        Examples:
            Publish a prepared donation and print the review link.

            >>> print(donation.submit())  # doctest: +SKIP
        """
        rows = iter(self.data)
        try:
            first = validate_sample(next(rows))
        except StopIteration:
            message = (
                "There are no samples to submit yet. Please include at least one labelled sample."
            )
            raise ValueError(message) from None

        def examples():
            yield 0, first
            for index, row in enumerate(rows, start=1):
                yield index, validate_sample(row)

        # from_generator hashes its closure and cannot capture a one-use iterator.
        # Explicit features also prevent schema inference from consuming its first rows.
        dataset = IterableDataset(
            ExamplesIterable(examples, {}),
            info=DatasetInfo(features=Dataset.from_list([first]).features),
        )
        config_name = contribution_name(self.metadata.citation)
        api = HfApi()
        if api.file_exists(
            repo_id=SUBMISSIONS_REPO,
            repo_type="dataset",
            filename=f"{config_name}/metadata.json",
            revision="main",
        ):
            message = (
                f"A contribution named {config_name!r} already exists. "
                "Please check the existing submission before submitting this data again."
            )
            raise ValueError(message)

        submission = dataset.push_to_hub(
            SUBMISSIONS_REPO,
            config_name=config_name,
            split="train",
            create_pr=True,
            commit_message=f"Contribute {config_name}",
            commit_description=f"{self.metadata.dataset_description}\n\n{self.metadata.tasks_description}",
        )
        api.upload_file(
            repo_id=SUBMISSIONS_REPO,
            repo_type="dataset",
            revision=submission.pr_revision,
            path_in_repo=f"{config_name}/metadata.json",
            path_or_fileobj=self.metadata.model_dump_json(indent=2, exclude_none=True).encode(),
            commit_message="Add contribution metadata",
        )
        assert submission.pr_url is not None
        print(
            "Thank you for contributing to SocialJev!\n"
            f"Your submission is ready for review: {submission.pr_url}"
        )
        return submission.pr_url
