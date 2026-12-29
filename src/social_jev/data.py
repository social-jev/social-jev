"""Data preparation for inference, training and evaluation."""

from __future__ import annotations

import asyncio
import warnings
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from collections.abc import Generator, Sized
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from importlib.resources import files
from itertools import chain, islice
from math import isclose
from numbers import Real
from random import Random
from typing import TYPE_CHECKING, Literal, Protocol, Self

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .attention import message_spans
from .engine import InferenceEngine
from .exceptions import ConfigurationError, InferenceError, InvalidRequestError
from .types import OptionLabels, QueryLabel, QueryResult, Request

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Iterable, Iterator

    from transformers import PreTrainedTokenizerBase


# --- Label validation and interpretation -------------------------------------


def validate_label(label: QueryLabel, *, num_options: int) -> None:
    """Validate an option index or a probability distribution in option order."""
    if isinstance(label, int):
        if not 0 <= label < num_options:
            message = f"Expected option indices from 0 to {num_options - 1}, got {label}."
            raise InvalidRequestError(message)
        return

    if not isinstance(label, Sized) or len(label) != num_options:
        message = f"Supply one value per option ({num_options} values)."
        raise InvalidRequestError(message)
    if not all(isinstance(value, Real) and 0 <= value <= 1 for value in label):
        message = "Each label probability must be between 0 and 1."
        raise InvalidRequestError(message)

    # probabilities stored as float32 can sum to slightly more or less than one
    total = sum(label)
    if not isclose(total, 1.0, abs_tol=1e-6, rel_tol=0):
        message = f"Label probabilities must sum to 1, got {total:g}."
        raise InvalidRequestError(message)


def has_single_correct_option(label: QueryLabel) -> bool:
    """Return whether a validated label assigns all probability to one option."""
    return isinstance(label, int) or all(probability in (0, 1) for probability in label)


def index_of_correct_option(label: QueryLabel) -> int:
    """Return the zero-based index identified by an integer or one-hot label."""
    if isinstance(label, int):
        return label
    if not has_single_correct_option(label):
        message = "Accuracy requires integer or one-hot labels. Use brier_loss for distributions."
        raise ConfigurationError(message)
    return next(index for index, probability in enumerate(label) if probability == 1)


# --- Raw and tokenized samples -----------------------------------------------


@dataclass
class Sample:
    """A document with its questions, answer options and optional labels.

    Args:
        messages: A state message followed by one or more query messages,
            each followed by its options. Each message has role and content.
        labels: One zero-based index or probability vector per question.
            Supply a list even for a single question.
        metadata: Categories used to break down reported losses.
        query_ids: Original question positions for restoring order after packing.

    Raises:
        InvalidRequestError: The labels do not match the questions or options.

    Examples:
        >>> from social_jev.training import Sample
        >>> sample = Sample(
        ...     messages=[
        ...         {"role": "state", "content": "Two bus routes opened."},
        ...         {"role": "query", "content": "Which policy area?"},
        ...         {"role": "option", "content": "Transport"},
        ...         {"role": "option", "content": "Education"},
        ...     ],
        ...     labels=[0],
        ... )
    """

    messages: list[dict[str, str]]
    """Document, questions, and options in their original order."""

    labels: list[QueryLabel] | None = None
    """One reference label per query."""
    metadata: dict[str, str] = field(default_factory=dict)
    """Caller-supplied categories for reporting."""

    query_ids: list[int] = field(default_factory=list)
    """Original query positions used to restore evaluation order after packing."""

    def __post_init__(self):  # noqa: C901 -- keep the label contract together.
        """Check that supplied labels match the query options."""
        if self.labels is None:
            return
        counts = []
        for entry in self.messages:
            if entry["role"] == "query":
                counts.append(0)
            elif entry["role"] == "option":
                counts[-1] += 1
        if len(self.labels) != len(counts):
            message = "Supply one label per query."
            raise InvalidRequestError(message)
        for label, count in zip(self.labels, counts, strict=True):
            if count < 2:  # noqa: PLR2004 -- same minimum as Query.options
                message = "Supply at least two options per query."
                raise InvalidRequestError(message)
            validate_label(label, num_options=count)

    @classmethod
    def from_request(cls, request: Request) -> Sample:
        """Format a request as a sequence of messages.

        Args:
            request: A document and its questions.

        Returns:
            An unlabeled sample with options in the original order.

        Examples:
            >>> from social_jev import Query, Request
            >>> from social_jev.training import Sample
            >>> topic = Query("Which policy area?", ["Transport", "Education"])
            >>> sample = Sample.from_request(Request(state="More buses.", queries=[topic]))
            >>> sample.messages[-1]
            {'role': 'option', 'content': 'Education'}
        """
        messages = [{"role": "state", "content": request.state}]
        for query in request.queries:
            messages.append({"role": "query", "content": query.text})
            messages.extend({"role": "option", "content": option} for option in query.options)
        return cls(messages)


@dataclass
class TokenizedSample:
    """A sequence of tokens with the role and final token position of each message."""

    ids: list[int]
    """Token IDs for the complete request."""
    message_boundaries: list[int]
    """Index of the last token in each message."""
    roles: list[str]
    """Message roles aligned with their token boundaries."""

    labels: list[QueryLabel] | None = None
    """Labels aligned with the query messages."""
    metadata: list[dict[str, str]] = field(default_factory=list)
    """Reporting categories for each query."""

    query_ids: list[int] = field(default_factory=list)
    """Original query positions aligned with query messages."""

    @classmethod
    def from_sample(
        cls, sample: Sample, tokenizer: PreTrainedTokenizerBase, *, ids: list[int] | None = None
    ) -> TokenizedSample:
        """Locate message boundaries in supplied token IDs or tokenize the sample first."""
        if ids is None:
            token_ids: list[int] = tokenizer.apply_chat_template(  # ty: ignore[invalid-assignment]
                sample.messages, tokenize=True, return_dict=False
            )
            ids = token_ids
        end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        boundaries = [index for index, token in enumerate(ids) if token == end_id]
        roles = [message["role"] for message in sample.messages]
        if len(boundaries) != len(roles) or not boundaries or boundaries[-1] != len(ids) - 1:
            message = "Checkpoint template must terminate each message with <|im_end|>"
            raise ConfigurationError(message)
        return cls(
            ids,
            boundaries,
            roles,
            sample.labels,
            [sample.metadata] * roles.count("query"),
            sample.query_ids,
        )

    @property
    def position_ids(self) -> np.ndarray:
        """Logical positions of the real tokens in this sample."""
        sequence = np.empty(self.message_boundaries[-1] + 1, dtype=np.int32)
        state_length = query_length = longest_example = 0
        for start, end, role in message_spans(self.message_boundaries, self.roles):
            length = end - start
            if role == "state":
                state_length = length
                query_length = longest_example = 0
                offset = 0
            elif role == "query":
                query_length = length
                longest_example = 0
                offset = state_length
            elif role == "example":
                offset = state_length + query_length
                longest_example = max(longest_example, length)
            else:  # option
                offset = state_length + query_length + longest_example
            sequence[start:end] = np.arange(offset, offset + length, dtype=np.int32)
        return sequence

    @property
    def option_positions(self) -> list[list[int]]:
        """Final token index of each option, grouped by query."""
        by_query = []
        for role, end in zip(self.roles, self.message_boundaries, strict=True):
            if role == "query":
                by_query.append([])
            elif role == "option":
                by_query[-1].append(end)
        return by_query

    def __len__(self) -> int:
        """Return the number of tokens."""
        return len(self.ids)

    def __getitem__(self, selection: slice) -> TokenizedSample:
        """Slice by message and shift token boundaries to start the new sequence at zero."""
        start, stop, _ = selection.indices(len(self.roles))
        stop = max(start, stop)
        offsets = [0, *(end + 1 for end in self.message_boundaries)]
        token_start, token_stop = offsets[start], offsets[stop]
        queries = slice(self.roles[:start].count("query"), self.roles[:stop].count("query"))
        return TokenizedSample(
            ids=self.ids[token_start:token_stop],
            message_boundaries=[end - token_start for end in self.message_boundaries[start:stop]],
            roles=self.roles[start:stop],
            labels=None if self.labels is None else self.labels[queries],
            metadata=self.metadata[queries],
            query_ids=self.query_ids[queries],
        )

    def __add__(self, other: TokenizedSample) -> TokenizedSample:
        """Concatenate messages and adjust boundaries by the existing token length."""
        labels = None
        if self.labels is not None:
            assert other.labels is not None
            labels = self.labels + other.labels
        return TokenizedSample(
            ids=self.ids + other.ids,
            message_boundaries=self.message_boundaries
            + [end + len(self) for end in other.message_boundaries],
            roles=self.roles + other.roles,
            labels=labels,
            metadata=self.metadata + other.metadata,
            query_ids=self.query_ids + other.query_ids,
        )

    def validate_length(self, max_model_len: int | None) -> None:
        """Reject an inference prompt that exceeds the loaded model's token limit."""
        if max_model_len is not None and len(self) > max_model_len:
            message = f"Prompt has {len(self)} tokens, exceeding model capacity of {max_model_len}."
            raise InvalidRequestError(message)

    def to_dict(self) -> dict:
        """Return the fields needed to reconstruct an inference prompt."""
        return {
            "ids": self.ids,
            "message_boundaries": self.message_boundaries,
            "roles": self.roles,
        }

    @classmethod
    def from_dict(cls, data: dict, *, max_model_len: int) -> TokenizedSample:
        """Reconstruct an inference prompt within the model's context limit."""
        sample = cls(
            ids=data["ids"],
            message_boundaries=data["message_boundaries"],
            roles=data["roles"],
        )
        sample.validate_length(max_model_len)
        return sample

    def split(  # noqa: C901 -- keep the split modes together.
        self,
        *,
        on: Literal["option", "query", "state"] = "option",
        maximum: int | None = None,
        max_model_len: int | None = None,
    ) -> Iterator[TokenizedSample]:
        """Yield a whole passage, individual options, or length-limited query groups."""
        if on == "state":
            self.validate_length(max_model_len)
            yield self
            return

        state = self[:1]
        if on == "option":
            query = None
            for index, role in enumerate(self.roles):
                if role == "query":
                    query = self[index : index + 1]
                elif role == "option":
                    assert query is not None
                    candidate = state + query + self[index : index + 1]
                    candidate.validate_length(max_model_len)
                    yield candidate
            return

        assert maximum is not None
        if len(self) <= maximum:
            yield self
            return

        starts = [index for index, role in enumerate(self.roles) if role == "query"]
        state = self[: starts[0]]
        chunk = state
        for start, end in zip(starts, [*starts[1:], len(self.roles)], strict=True):
            query = self[start:end]
            if len(chunk) > len(state) and len(chunk) + len(query) > maximum:
                yield chunk
                chunk = state
            chunk = chunk + query
        yield chunk


# --- Training and inference batches ------------------------------------------


@dataclass
class InferenceBatch:
    """Padded option sequences for ordinary Transformers inference."""

    input_ids: torch.Tensor
    """Option sequence token IDs with right padding."""
    attention_mask: torch.Tensor
    """One for real tokens and zero for padding."""

    @classmethod
    def from_inputs(cls, inputs: list[list[int]], pad_id: int) -> InferenceBatch:
        """Pad option sequences to the longest input in this submission."""
        length = max(map(len, inputs))
        return cls(
            torch.tensor([ids + [pad_id] * (length - len(ids)) for ids in inputs]),
            torch.tensor([[1] * len(ids) + [0] * (length - len(ids)) for ids in inputs]),
        )

    def to(self, device) -> InferenceBatch:
        """Transfer padded option tensors to the backbone input device."""
        return replace(
            self, input_ids=self.input_ids.to(device), attention_mask=self.attention_mask.to(device)
        )


@dataclass
class TrainingBatch:
    """Packed sequences for training, validation and online evaluation, with optional labels."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    message_boundaries: list[list[int]]
    roles: list[list[str]]
    metadata: list[dict[str, str]]
    option_indices: torch.Tensor
    option_positions: torch.Tensor
    labels: OptionLabels | None
    query_ids: list[int] = field(default_factory=list)
    """Original query positions aligned with the option rows."""

    @classmethod
    def from_samples(cls, samples: list[TokenizedSample]) -> TrainingBatch:  # noqa: C901 -- collate aligned options and labels together.
        """Stack packed rows and align option coordinates, labels, and metadata."""
        groups: list[list[int]] = []
        positions = []
        position_rows = np.zeros((len(samples), len(samples[0])), dtype=np.int64)
        for row, sample in enumerate(samples):
            ids = sample.position_ids
            position_rows[row, : len(ids)] = ids
            for ends in sample.option_positions:
                first = len(positions)
                positions.extend((row, end) for end in ends)
                groups.append(list(range(first, len(positions))))

        labels = None
        if samples[0].labels is not None:
            query_labels = []
            for sample in samples:
                assert sample.labels is not None
                query_labels.extend(sample.labels)
            distributions = []
            for label, options in zip(query_labels, groups, strict=True):
                if isinstance(label, int):
                    distribution = torch.zeros(len(options))
                    distribution[label] = 1.0
                else:
                    distribution = torch.tensor(label, dtype=torch.float32)
                distributions.append(distribution)
            labels = pad_sequence(distributions, batch_first=True)

        return cls(
            input_ids=torch.tensor([sample.ids for sample in samples]),
            position_ids=torch.from_numpy(position_rows),
            message_boundaries=[sample.message_boundaries for sample in samples],
            roles=[sample.roles for sample in samples],
            metadata=[values for sample in samples for values in sample.metadata],
            query_ids=[index for sample in samples for index in sample.query_ids],
            option_indices=pad_sequence(
                [torch.tensor(group) for group in groups],
                batch_first=True,
                padding_value=-1,
            ),
            option_positions=torch.tensor(positions),
            labels=labels,
        )

    @property
    def option_mask(self):
        """A mask with True at each real option and False in padding columns."""
        return self.option_indices >= 0

    def to(self, device) -> TrainingBatch:
        """Move the tensors used by the model to its device."""
        return replace(
            self,
            input_ids=self.input_ids.to(device),
            position_ids=self.position_ids.to(device),
            option_indices=self.option_indices.to(device),
            option_positions=self.option_positions.to(device),
            labels=None if self.labels is None else self.labels.to(device),
        )


class Batch(Protocol):
    """The interface for building a batch from consecutive tokenized samples."""

    @classmethod
    def from_samples(cls, samples: list[TokenizedSample]) -> Self: ...


@dataclass
class PromptBatch:
    """A collection of unpadded prompts with a shared token count for queue admission."""

    prompts: list[TokenizedSample]
    num_tokens: int

    @classmethod
    def from_samples(cls, samples: list[TokenizedSample]) -> PromptBatch:
        """Count tokens across all prompts before submitting the batch."""
        return cls(samples, sum(map(len, samples)))


# --- Prediction reconstruction -----------------------------------------------


@dataclass
class EncodedRequests:
    """A stream of prompt batches paired with the requests needed to decode their scores.

    For a lazy source, the processor records requests as it reads them. The
    decoder removes each request once it has received all its option scores.
    """

    inputs: CollateStep[PromptBatch]
    requests: list[Request] | deque[Request]
    """Original requests used to reconstruct nested results."""

    def results(self, scores: Iterable[float]) -> Iterator[list[QueryResult]]:
        """Normalize option scores and yield answers in request order."""
        remaining_scores = iter(scores)
        message = "Engine returned a different number of candidate scores"
        pending = self.requests if isinstance(self.requests, deque) else deque(self.requests)
        # The first score lets lazy encoding record the corresponding request.
        for first_score in remaining_scores:
            if not pending:
                raise InferenceError(message)
            request = pending.popleft()
            request_scores = chain((first_score,), remaining_scores)
            answers = []
            for query in request.queries:
                option_scores = list(islice(request_scores, len(query.options)))
                if len(option_scores) != len(query.options):
                    raise InferenceError(message)
                logits = torch.tensor(option_scores, dtype=torch.float32)
                probabilities = logits.softmax(0)
                answers.append(
                    QueryResult(
                        choice=query.options[int(probabilities.argmax())],
                        probabilities=dict(zip(query.options, probabilities.tolist(), strict=True)),
                    )
                )
            yield answers
        if pending:
            raise InferenceError(message)


# --- Data pipeline steps -----------------------------------------------------


class Step[T](ABC):
    """A stage in a data pipeline that produces one item at a time.

    Implement next() to read from a source or transform the output of
    another step. Returning None signals the end of the stream.

    Examples:
        >>> from social_jev.data import Step
        >>> class Documents(Step[str]):
        ...     def __init__(self, texts):
        ...         self.texts = iter(texts)
        ...     def next(self):
        ...         return next(self.texts, None)
        >>> list(iter(Documents(["First", "Second"]).next, None))
        ['First', 'Second']
    """

    @abstractmethod
    def next(self) -> T | None:
        """Read one item from this stage.

        Returns:
            The next item, or None when the source is exhausted.

        Examples:
            >>> from social_jev.data import FormatStep
            >>> FormatStep([]).next() is None
            True
        """
        ...


class SampleStep(Step[Sample]):
    """A shuffled sample stream partitioned among data-parallel processes."""

    def __init__(
        self,
        source: Callable[[], Iterable[Sample]],
        rank: int,
        world_size: int,
        *,
        infinite: bool = True,
        shuffle_buffer_size: int = 256,
    ):
        self.source = source
        self.rank = rank
        self.world_size = world_size
        self.infinite = infinite
        self.shuffle_buffer_size = shuffle_buffer_size
        self.epoch = 0
        self.index = 0
        self.reset()

    def reset(self):
        """Reopen the source and fill the shuffle buffer for this epoch."""
        self.samples = iter(self.source())
        self.random = Random(self.epoch)
        self.buffer = list(islice(self.samples, self.shuffle_buffer_size))

    def next(self) -> Sample | None:  # noqa: C901 -- bounded shuffle, restart, and rank selection.
        """Draw samples in the same order on every rank and return only this rank's share."""
        while True:
            if not self.buffer:
                if not self.infinite:
                    return None
                self.epoch += 1
                self.reset()
                if not self.buffer:
                    return None
            position = self.random.randrange(len(self.buffer))
            sample = self.buffer[position]
            replacement = next(self.samples, None)
            if replacement is None:
                self.buffer.pop(position)
            else:
                self.buffer[position] = replacement
            selected = self.index % self.world_size == self.rank
            self.index += 1
            if selected:
                return sample


class FormatStep(Step[Sample]):
    """A stream of requests formatted as state, query and option messages."""

    def __init__(self, requests: Iterable[Request]):
        """Initialize this call's request cursor."""
        self.requests = iter(requests)

    def next(self) -> Sample | None:
        """Format the next complete request."""
        request = next(self.requests, None)
        return None if request is None else Sample.from_request(request)


class TokenizeStep(Step[TokenizedSample]):
    """A tokenizer that reads several samples at once and emits them in input order.

    During inference, repeated questions and options can reuse their token IDs
    across documents in the same stream.
    """

    def __init__(
        self,
        parent: Step[Sample],
        tokenizer: PreTrainedTokenizerBase,
        *,
        batch_size: int = 1,
        cache_messages: bool = False,
    ):
        """Attach the source and keep buffered sequences local to this pipeline."""
        self.parent = parent
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.cache_depth = 64
        self.message_caches: dict[str, OrderedDict[str, list[int]]] = (
            {"query": OrderedDict(), "option": OrderedDict()} if cache_messages else {}
        )
        self.tokenized_sequences_buffer: deque[TokenizedSample] = deque()

    def next(self) -> TokenizedSample | None:
        """Refill from complete conversations and emit one sample in input order."""
        if not self.tokenized_sequences_buffer:
            samples = list(islice(iter(self.parent.next, None), self.batch_size))
            if not samples:
                return None
            sequences = self.tokenize(samples)
            self.tokenized_sequences_buffer.extend(
                TokenizedSample.from_sample(sample, self.tokenizer, ids=ids)
                for sample, ids in zip(samples, sequences, strict=True)
            )
        return self.tokenized_sequences_buffer.popleft()

    def tokenize(self, samples: list[Sample]) -> list[list[int]]:
        """Tokenize uncached messages together and restore each sample's message order."""
        if not self.message_caches:
            return self.tokenizer.apply_chat_template(  # ty: ignore[invalid-return-type]
                [sample.messages for sample in samples], tokenize=True, return_dict=False
            )

        conversations = [[sample.messages[0]] for sample in samples]
        # Reverse traversal orders distinct keys by their most recent use.
        distinct_messages = {
            (message["role"], message["content"]): message
            for sample in reversed(samples)
            for message in reversed(sample.messages[1:])
        }
        missing = [
            (role, text)
            for role, text in distinct_messages
            if text not in self.message_caches[role]
        ]
        conversations.extend([distinct_messages[key]] for key in missing)
        sequences: list[list[int]] = self.tokenizer.apply_chat_template(  # ty: ignore[invalid-assignment]
            conversations, tokenize=True, return_dict=False
        )
        batch_tokens = dict(zip(missing, sequences[len(samples) :], strict=True))
        batch_tokens.update(
            ((role, text), self.message_caches[role][text])
            for role, text in distinct_messages
            if (role, text) not in batch_tokens
        )
        for role, text in reversed(distinct_messages):
            cache = self.message_caches[role]
            cache[text] = batch_tokens[role, text]
            cache.move_to_end(text)
            if len(cache) > self.cache_depth:
                cache.popitem(last=False)

        state_sequences = sequences[: len(samples)]
        for sample, ids in zip(samples, state_sequences, strict=True):
            for message in sample.messages[1:]:
                ids.extend(batch_tokens[message["role"], message["content"]])
        return state_sequences


class SplitStep(Step[TokenizedSample]):
    """A stream of complete inference prompts or groups of questions for training."""

    def __init__(
        self,
        parent: Step[TokenizedSample],
        *,
        split_on: Literal["option", "query", "state"] = "option",
        seq_len: int | None = None,
        max_model_len: int | None = None,
    ):
        self.parent = parent
        self.split_on = split_on
        self.max_model_len = max_model_len
        self.seq_len = seq_len
        self.pending: Iterator[TokenizedSample] = iter(())
        self.warned = False

    def next(self) -> TokenizedSample | None:
        """Return the next split, skipping training samples that cannot fit in a row."""
        while True:
            sample = next(self.pending, None)
            if sample is None:
                source = self.parent.next()
                if source is None:
                    return None
                self.pending = source.split(
                    on=self.split_on, maximum=self.seq_len, max_model_len=self.max_model_len
                )
                continue
            if self.seq_len is None or len(sample) <= self.seq_len:
                return sample
            if not self.warned:
                reason = (
                    "Skipped a passage because it exceeds seq_len."
                    if self.split_on == "state"
                    else "Skipped a query because its state, query, and options exceed seq_len."
                )
                warnings.warn(
                    f"{reason} Increase seq_len to include longer examples.",
                    stacklevel=2,
                )
                self.warned = True


class PackAndPadStep(Step[TokenizedSample]):
    """A packer that fits multiple samples into each training row."""

    def __init__(self, parent: Step[TokenizedSample], seq_len: int, pad_id: int, *, pad=True):
        self.parent = parent
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.pad = pad
        self.buckets: list[TokenizedSample] = []
        self.exhausted = False

    @property
    def fullest_bucket_index(self) -> int:
        """The index of the pending row with the most tokens."""
        return max(range(len(self.buckets)), key=lambda index: len(self.buckets[index]))

    def next(self) -> TokenizedSample | None:  # noqa: C901 -- first-fit buckets and finite draining.
        """Pack each sample into the first row with room and emit the fullest row."""
        while not self.exhausted and len(self.buckets) <= 32:  # noqa: PLR2004 -- reference bucket limit.
            sample = self.parent.next()
            if sample is None:
                self.exhausted = True
                break
            for index, bucket in enumerate(self.buckets):
                if len(bucket) + len(sample) <= self.seq_len:
                    self.buckets[index] = bucket + sample
                    break
            else:
                self.buckets.append(sample)
        if not self.buckets:
            return None
        packed = self.buckets.pop(self.fullest_bucket_index)
        if self.pad:
            packed = replace(packed, ids=packed.ids + [self.pad_id] * (self.seq_len - len(packed)))
        return packed


class CollateStep[T: Batch](Step[T]):
    """A batch builder that groups consecutive samples by count and token budget."""

    def __init__(
        self,
        parent: Step[TokenizedSample],
        batch_size: int,
        batch_type: type[T],
        max_tokens: int | None = None,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.batch_type = batch_type
        self.max_tokens = max_tokens
        self.pending_sample: TokenizedSample | None = None

    def next(self) -> T | None:
        """Build the next batch, including a partial batch at the end of the stream.

        Keep the first sample that would exceed the token budget for the next
        batch. A sample larger than the budget gets a batch of its own.
        """
        samples = []
        num_tokens = 0
        for _ in range(self.batch_size):
            sample = self.pending_sample
            self.pending_sample = None
            if sample is None:
                sample = self.parent.next()
            if sample is None:
                break
            if self.max_tokens is not None:
                num_tokens += len(sample)
                # A single oversized prompt runs alone. Never split a prompt.
                if samples and num_tokens > self.max_tokens:
                    self.pending_sample = sample
                    break
            samples.append(sample)
        return self.batch_type.from_samples(samples) if samples else None


# --- Training data pipeline --------------------------------------------------


def packed_batches(
    parent: Step[Sample],
    tokenizer: PreTrainedTokenizerBase,
    *,
    seq_len: int,
    local_batch_size: int,
    pad: bool = True,
) -> CollateStep[TrainingBatch]:
    """Build packed batches for training and validation."""
    tokens = TokenizeStep(parent, tokenizer, batch_size=1, cache_messages=False)
    split = SplitStep(tokens, split_on="query", seq_len=seq_len)
    packed = PackAndPadStep(split, seq_len, tokenizer.pad_token_id, pad=pad)
    return CollateStep(packed, batch_size=local_batch_size, batch_type=TrainingBatch)


# --- Inference data pipeline -------------------------------------------------


class Processor:
    """A request processor that converts documents to prompts and scores to answers.

    Use model.processor to reuse the settings of a locally loaded model.
    Each call to encode() creates an independent stream of prompt batches.

    Args:
        tokenizer: Checkpoint tokenizer with the SocialJev chat template.
        splitting_strategy: Use "option" for one prompt per answer option or
            "state" for one prompt per document.
        max_model_len: Maximum tokens per prompt after splitting. If omitted,
            the processor does not enforce a length limit.
        inference_config: Batch sizes and token limits for preparing prompts.

    Examples:
        Inspect the first batch for a request without running the model.

        >>> encoded = model.processor.encode(request)  # doctest: +SKIP
        >>> batch = encoded.inputs.next()  # doctest: +SKIP
        >>> print(batch.num_tokens)  # doctest: +SKIP
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        *,
        splitting_strategy: Literal["option", "state"] = "option",
        max_model_len: int | None = None,
        inference_config: InferenceEngine.Config | None = None,
    ):
        """Store the tokenizer and batching settings shared by calls to encode()."""
        self.tokenizer = tokenizer
        self.splitting_strategy = splitting_strategy
        self.max_model_len = max_model_len
        self.inference_config = inference_config or InferenceEngine.Config(
            submission_batch_size=1, max_concurrent_submissions=1
        )

    @staticmethod
    def template() -> str:
        """Read the chat template bundled with SocialJev.

        Returns:
            The Jinja template used to format documents, questions and options.

        Examples:
            >>> from social_jev import Processor
            >>> print("messages" in Processor.template())
            True
        """
        return files("social_jev").joinpath("templates/messages.jinja").read_text()

    def encode(self, requests: Request | Iterable[Request]) -> EncodedRequests:
        """Prepare a stream of tokenized prompts for the inference engine.

        Args:
            requests: One request or an iterable in the order to be scored.

        Returns:
            EncodedRequests with a single-use inputs stream. Call inputs.next()
            to read a batch or receive None at the end. Pass the same object
            to decode() or adecode() to recover the question order.

        Raises:
            InvalidRequestError: A prompt exceeds max_model_len when the stream
                is consumed.

        Examples:
            >>> from social_jev import Query, Request
            >>> topic = Query("Which policy area?", ["Transport", "Education"])
            >>> request = Request(state="The bus network expanded.", queries=[topic])
            >>> encoded = model.processor.encode(request)  # doctest: +SKIP
            >>> batch = encoded.inputs.next()  # doctest: +SKIP
        """
        if isinstance(requests, Request):
            requests = [requests]
        pending_requests: deque[Request] = deque()

        def record_requests():
            for request in requests:
                pending_requests.append(request)
                yield request

        formatted = FormatStep(requests if isinstance(requests, list) else record_requests())
        tokenized = TokenizeStep(
            formatted,
            self.tokenizer,
            batch_size=self.inference_config.tokenization_batch_size,
            cache_messages=True,
        )
        split = SplitStep(
            tokenized, split_on=self.splitting_strategy, max_model_len=self.max_model_len
        )
        batches = CollateStep(
            split,
            batch_size=self.inference_config.submission_batch_size,
            batch_type=PromptBatch,
            max_tokens=self.inference_config.max_outstanding_tokens,
        )
        return EncodedRequests(
            batches, requests if isinstance(requests, list) else pending_requests
        )

    @staticmethod
    def decode(scores: Iterable[float], encoded: EncodedRequests) -> Iterator[list[QueryResult]]:
        """Convert option scores into answers in request order.

        Args:
            scores: Raw scores in document, question and option order.
            encoded: The object returned by encode() for these scores.

        Yields:
            One list of answers per document. Probabilities are normalized
            separately for each question.

        Raises:
            InferenceError: The number of scores differs from the number of options.

        Examples:
            Decode two scores for a single question with two options.

            >>> from social_jev import Query, Request
            >>> topic = Query("Which policy area?", ["Transport", "Education"])
            >>> request = Request(state="The bus network expanded.", queries=[topic])
            >>> encoded = model.processor.encode(request)  # doctest: +SKIP
            >>> answers = next(model.processor.decode([2.0, 0.0], encoded))  # doctest: +SKIP
            >>> print(answers[0].choice)  # doctest: +SKIP
        """
        try:
            yield from encoded.results(scores)
        finally:
            if isinstance(scores, Generator):
                scores.close()

    async def adecode(
        self, score_batches: AsyncGenerator[list[float]], encoded: EncodedRequests
    ) -> AsyncGenerator[list[QueryResult]]:
        """Collect asynchronous score batches until each document has all its answers.

        Args:
            score_batches: Async generator of raw scores in request order. A
                question's scores can span several batches.
            encoded: The object returned by encode() for these scores.

        Yields:
            One list of answers per document, in request order.

        Raises:
            InferenceError: The stream ends with missing or extra scores.

        Examples:
            Read the first answer for each document from an async score stream.

            >>> processor = model.processor  # doctest: +SKIP
            >>> async for answers in processor.adecode(score_batches, encoded):  # doctest: +SKIP
            ...     print(answers[0].choice)
        """
        remaining_scores: deque[float] = deque()
        requests = (
            deque(encoded.requests) if isinstance(encoded.requests, list) else encoded.requests
        )

        def decode_completed_requests(scores):
            remaining_scores.extend(scores)
            completed_requests = []
            completed_scores = []
            while requests and len(remaining_scores) >= (
                required_scores := sum(len(query.options) for query in requests[0].queries)
            ):
                completed_requests.append(requests.popleft())
                completed_scores.extend(remaining_scores.popleft() for _ in range(required_scores))
            return list(
                self.decode(completed_scores, replace(encoded, requests=completed_requests))
            )

        async with aclosing(score_batches) as batches:
            async for scores in batches:
                for result in await asyncio.to_thread(decode_completed_requests, scores):
                    yield result
        if requests or remaining_scores:
            message = "Engine returned a different number of candidate scores"
            raise InferenceError(message)
