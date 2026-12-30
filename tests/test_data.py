from collections import Counter
from itertools import islice

import pytest
import torch
from torch.nn.attention.flex_attention import create_mask

from social_jev import SocialJev
from social_jev.attention import AttentionMask
from social_jev.data import (
    CollateStep,
    PackAndPadStep,
    PromptBatch,
    Sample,
    SampleStep,
    SplitStep,
    Step,
    TokenizedSample,
    TrainingBatch,
)
from social_jev.exceptions import ConfigurationError, InvalidRequestError
from social_jev.training import TrainConfig


class Source(Step):
    def __init__(self, samples):
        self.samples = iter(samples)
        self.reads = 0

    def next(self):
        sample = next(self.samples, None)
        if sample is not None:
            self.reads += 1
        return sample


def sample(index):
    return Sample(
        [
            {"role": "state", "content": str(index)},
            {"role": "query", "content": "Q"},
            {"role": "option", "content": "A"},
            {"role": "option", "content": "B"},
        ],
        labels=[index % 2],
    )


@pytest.mark.parametrize("label", [-1, 2, [1], [-0.1, 1.1], [float("nan"), 1], [0.1, 0.2]])
def test_sample_rejects_invalid_labels(label):
    with pytest.raises(InvalidRequestError):
        Sample(sample(0).messages, labels=[label])


def test_labeled_sample_rejects_a_single_option():
    with pytest.raises(InvalidRequestError, match="at least two options"):
        Sample(sample(0).messages[:-1], labels=[0])


def test_sample_accepts_float32_rounding_without_normalizing():
    label = torch.tensor([0.8, 0.2], dtype=torch.float32).tolist()
    assert Sample(sample(0).messages, labels=[label]).labels == [label]


def tokenized(lengths, roles, labels=None):
    boundaries = []
    for length in lengths:
        boundaries.append((boundaries[-1] + 1 if boundaries else 0) + length - 1)
    count = roles.count("query")
    return TokenizedSample(
        ids=list(range(sum(lengths))),
        message_boundaries=boundaries,
        roles=roles,
        labels=labels,
        metadata=[{"task": str(index)} for index in range(count)],
        query_ids=list(range(count)),
    )


def test_shuffle_is_lazy_disjoint_and_restarts():
    reads = []

    def source():
        for index in range(20):
            reads.append(index)
            yield sample(index)

    first = SampleStep(source, 0, 1, shuffle_buffer_size=4)
    assert reads == [0, 1, 2, 3]
    first.next()
    assert len(reads) == 5

    common = SampleStep(source, 0, 1, shuffle_buffer_size=4)
    ordered = [item.messages[0]["content"] for item in islice(iter(common.next, None), 40)]
    ranks = [SampleStep(source, rank, 2, shuffle_buffer_size=4) for rank in range(2)]
    for rank, step in enumerate(ranks):
        selected = [item.messages[0]["content"] for item in islice(iter(step.next, None), 20)]
        assert selected == ordered[rank::2]
    assert Counter(ordered[:20]) == Counter(map(str, range(20)))
    assert Counter(ordered[20:]) == Counter(ordered[:20])
    assert ordered[:20] != ordered[20:]


def test_sample_list_matches_factory_across_epochs_and_ranks():
    samples = [sample(i) for i in range(20)]
    for rank in range(2):
        direct = SampleStep(samples, rank, 2, shuffle_buffer_size=4)
        factory = SampleStep(lambda: iter(samples), rank, 2, shuffle_buffer_size=4)
        assert [direct.next() for _ in range(20)] == [factory.next() for _ in range(20)]


@pytest.mark.parametrize("name", ["trainset", "valset"])
def test_train_rejects_single_use_iterators(name):
    samples = [sample(0)]
    trainset = iter(samples) if name == "trainset" else samples
    valset = iter(samples) if name == "valset" else None
    with pytest.raises(ConfigurationError, match=rf"{name} .*list_iterator"):
        SocialJev.train(
            model="unused", config=TrainConfig(steps=1), trainset=trainset, valset=valset
        )


def test_finite_source_yields_each_sample_once():
    step = SampleStep(lambda: (sample(i) for i in range(7)), 0, 1, infinite=False)
    output = list(iter(step.next, None))
    assert Counter(item.messages[0]["content"] for item in output) == Counter(map(str, range(7)))
    assert step.next() is None


def test_query_split_preserves_tokens_labels_and_metadata():
    original = tokenized(
        [2, 1, 1, 1, 1, 1, 1],
        ["state", "query", "option", "option", "query", "option", "option"],
        [0, [0.25, 0.75]],
    )
    assert list(original.split(on="query", maximum=8)) == [original]
    split = SplitStep(Source([original]), split_on="query", seq_len=5)
    rows = list(iter(split.next, None))
    assert [row.ids for row in rows] == [[0, 1, 2, 3, 4], [0, 1, 5, 6, 7]]
    assert [row.labels for row in rows] == [[0], [[0.25, 0.75]]]
    assert [row.query_ids for row in rows] == [[0], [1]]
    assert [row.metadata for row in rows] == [[{"task": "0"}], [{"task": "1"}]]
    assert all(row.message_boundaries == [1, 2, 3, 4] for row in rows)


def test_option_split_keeps_query_and_option_order():
    original = tokenized(
        [2, 1, 1, 1, 1, 1],
        ["state", "query", "option", "option", "query", "option"],
    )
    split = SplitStep(Source([original]))
    rows = list(iter(split.next, None))
    assert [row.ids for row in rows] == [[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 5, 6]]
    assert all(row.roles == ["state", "query", "option"] for row in rows)


def test_four_options_restart_positions_and_have_distinct_endpoints():
    # A, B, C, and D contain one, two, three, and four tokens respectively.
    passage = tokenized([2, 1, 1, 2, 3, 4], ["state", "query", *(["option"] * 4)])
    assert passage.position_ids.dtype.name == "int32"
    assert passage.position_ids.tolist() == [0, 1, 2, 3, 3, 4, 3, 4, 5, 3, 4, 5, 6]
    assert passage.option_positions == [[3, 5, 8, 12]]


def test_state_split_yields_the_whole_passage_once():
    passage = tokenized(
        [2, 1, 1, 1, 1, 1, 1],
        ["state", "query", "option", "option", "query", "option", "option"],
    )
    split = SplitStep(Source([passage]), split_on="state")
    assert split.next() is passage
    assert split.next() is None


def test_overlength_state_split_warns_once_and_continues():
    roles = ["state", "query", "option", "option"]
    long = tokenized([2, 1, 1, 1], roles)
    fitting = tokenized([1, 1, 1, 1], roles)
    split = SplitStep(Source([long, long, fitting]), split_on="state", seq_len=4)
    with pytest.warns(UserWarning, match="Skipped a passage") as warnings:
        assert split.next() is fitting
    assert len(warnings) == 1
    assert split.next() is None


def test_overlength_queries_warn_once_and_preserve_following_queries():
    original = tokenized(
        [2, 4, 1, 4, 1, 1, 1],
        ["state", "query", "option", "query", "option", "query", "option"],
        [0, 0, 0],
    )
    split = SplitStep(Source([original]), split_on="query", seq_len=4)
    with pytest.warns(UserWarning, match="Increase seq_len") as warnings:
        output = list(iter(split.next, None))
    assert len(warnings) == 1
    assert len(output) == 1
    assert output[0].ids == [0, 1, 12, 13]


def test_bucket_packing_is_first_fit_and_pads_only_when_requested():
    samples = [tokenized([length], ["state"]) for length in (6, 3, 4, 7)]
    padded = list(iter(PackAndPadStep(Source(samples), 10, 99).next, None))
    unpadded = list(iter(PackAndPadStep(Source(samples), 10, 99, pad=False).next, None))
    assert [len(row) for row in unpadded] == [9, 7, 4]
    assert [len(row) for row in padded] == [10, 10, 10]
    assert unpadded[0].message_boundaries == [5, 8]
    for row, reference in zip(padded, unpadded, strict=True):
        assert row.ids == reference.ids + [99] * (10 - len(reference))
        assert row.message_boundaries == reference.message_boundaries
    assert sorted(value for row in unpadded for value in row.ids) == sorted(
        value for row in samples for value in row.ids
    )


def test_bucket_limit_emits_before_source_exhaustion():
    source = Source(tokenized([6], ["state"]) for _ in range(40))
    packed = PackAndPadStep(source, 10, 99)
    first = packed.next()
    assert first is not None
    assert len(first) == 10
    assert source.reads == 33
    assert len(list(iter(packed.next, None))) == 39


def test_collation_aligns_labels_and_positions_including_partial_batch():
    samples = [
        tokenized([2, 1, 1, 1], ["state", "query", "option", "option"], [1]),
        tokenized(
            [2, 1, 1, 1, 1], ["state", "query", "option", "option", "option"], [[0.2, 0.3, 0.5]]
        ),
    ]
    packed = PackAndPadStep(Source(samples), 6, 99)
    batches = CollateStep(packed, batch_size=3, batch_type=TrainingBatch)
    batch = batches.next()
    assert batch is not None
    assert batch.input_ids.shape == (2, 6)
    assert batch.query_ids == [0, 0]
    torch.testing.assert_close(batch.labels, torch.tensor([[0.2, 0.3, 0.5], [0, 1, 0]]))
    assert batch.option_indices.tolist() == [[0, 1, 2], [3, 4, -1]]
    assert batch.position_ids.dtype == torch.long
    assert batch.position_ids.tolist() == [[0, 1, 2, 3, 3, 3], [0, 1, 2, 3, 3, 0]]
    assert torch.equal(batch.input_ids[1, -1], torch.tensor(99))
    assert batches.next() is None


def test_packed_attention_preserves_examples_and_isolates_options_and_samples():
    roles = ["state", "query", "example", "example", "option", "option", "state", "query", "option"]
    source = Source([tokenized([1] * len(roles), roles)])
    batch = CollateStep(
        PackAndPadStep(source, 10, 99), batch_size=1, batch_type=TrainingBatch
    ).next()
    assert batch is not None
    mask = create_mask(AttentionMask(batch).value.mask_mod, 1, 1, 10, 10, device="cpu")
    visible = [
        [0],
        [0, 1],
        [0, 1, 2],
        [0, 1, 3],
        [0, 1, 2, 3, 4],
        [0, 1, 2, 3, 5],
        [6],
        [6, 7],
        [6, 7, 8],
        [9],
    ]
    expected = torch.zeros((10, 10), dtype=torch.bool)
    for row, columns in enumerate(visible):
        expected[row, columns] = True
    torch.testing.assert_close(mask[0, 0], expected)
    assert batch.position_ids.dtype == torch.long
    assert batch.position_ids.tolist() == [[0, 1, 2, 2, 3, 3, 0, 1, 2, 0]]


def test_prompt_collation_keeps_the_first_prompt_that_does_not_fit():
    prompts = [tokenized([n], ["state"]) for n in (4, 4, 6, 3, 2, 14, 1)]
    source = Source(prompts)
    batches = CollateStep(source, batch_size=3, batch_type=PromptBatch, max_tokens=12)
    first = batches.next()
    assert first is not None
    assert first.prompts == prompts[:2]
    assert source.reads == 3
    remaining = list(iter(batches.next, None))
    assert [batch.num_tokens for batch in remaining] == [11, 14, 1]
    assert [prompt for batch in remaining for prompt in batch.prompts] == prompts[2:]


def test_context_capacity_applies_to_each_prompt_after_splitting():
    sample = tokenized([180, 20, 50, 50], ["state", "query", "option", "option"])
    assert [len(prompt) for prompt in sample.split(on="option", max_model_len=250)] == [250, 250]
    with pytest.raises(ValueError, match=r"250 tokens.*249"):
        list(sample.split(on="option", max_model_len=249))
    with pytest.raises(ValueError, match=r"300 tokens.*256"):
        list(sample.split(on="state", max_model_len=256))


def test_tokenized_sample_round_trip_only_preserves_inference_fields():
    sample = tokenized([2, 1, 1, 1], ["state", "query", "option", "option"], [1])
    data = sample.to_dict()
    assert data == {
        "ids": sample.ids,
        "message_boundaries": sample.message_boundaries,
        "roles": sample.roles,
    }
    assert TokenizedSample.from_dict(data, max_model_len=5) == TokenizedSample(
        sample.ids, sample.message_boundaries, sample.roles
    )
