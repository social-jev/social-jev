import json
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Event

import pytest
import torch
from pydantic import ValidationError
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast

from social_jev import Query, Request, Sample, SocialJev
from social_jev.data import FormatStep, Processor, SampleStep, TokenizedSample, packed_batches
from social_jev.exceptions import ConfigurationError, InferenceError


def requests():
    return [
        Request(
            state="S",
            queries=[Query("Q", ["A", "B"]), Query(text="R", options=["C", "A", "B"])],
        ),
        Request(state="S S", queries=[Query(text="R", options=["B", "C"])]),
    ]


def test_query_arguments_round_trip_through_request_json():
    options = ["Transport", "Education", "Health"]
    query = Query("Topic?", options)
    assert query == Query("Topic?", options=options) == Query(text="Topic?", options=options)
    request = Request("S", [query])
    assert request == Request("S", queries=[query]) == Request(state="S", queries=[query])
    assert Request.model_validate_json(request.model_dump_json()) == request


@pytest.mark.parametrize("options", [None, [], ["A"], ["A", "A"]])
def test_queries_require_at_least_two_distinct_options(options):
    with pytest.raises(ValidationError):
        Query("Q", options)
    with pytest.raises(ValidationError) as error:
        Request.model_validate({"state": "S", "queries": [{"text": "Q", "options": options}]})
    assert error.value.errors()[0]["loc"] == ("queries", 0, "options")


@pytest.mark.parametrize("missing", ["text", "options"])
def test_missing_query_fields_identify_the_invalid_query(missing):
    query = {"text": "Q", "options": ["A", "B"]}
    incomplete = {key: value for key, value in query.items() if key != missing}
    with pytest.raises(ValidationError) as error:
        Request.model_validate({"state": "S", "queries": [query, incomplete]})
    assert error.value.errors()[0]["loc"] == ("queries", 1, missing)


def test_checkpoint_classifies_and_preserves_nested_order(checkpoint):
    model = SocialJev.from_pretrained(checkpoint)
    items = requests()
    actual = model.query(items)
    saved_config = json.loads((checkpoint / "config.json").read_text())
    assert saved_config["model_type"] == "social_jev"
    assert saved_config["backbone_config"]["model_type"] == "qwen3"
    assert saved_config["backbone_config"]["hidden_size"] == 128
    assert "hidden_size" not in saved_config
    assert "decision_head_config" not in saved_config
    config = AutoConfig.from_pretrained(checkpoint)
    assert config.decision_head_config.input_dim == saved_config["backbone_config"]["hidden_size"]
    assert [len(group) for group in actual] == [2, 1]
    for item, group in zip(items, actual, strict=True):
        single = model.query(item)
        assert len(single) == 1
        for query, result, one in zip(item.queries, group, single[0], strict=True):
            assert list(result.probabilities) == query.options
            assert result.probabilities == pytest.approx(one.probabilities, abs=1e-6)
            assert sum(result.probabilities.values()) == pytest.approx(1)
            assert result.choice == max(result.probabilities, key=result.probabilities.get)
    assert model.query([]) == []
    assert list(model.query(iter(items), streaming=True)) == actual
    assert model.query(iter(items)) == actual
    reloaded = SocialJev.from_pretrained(checkpoint)
    assert reloaded.query(items) == actual
    model.stop()
    model.stop()
    reloaded.stop()


def test_candidates_are_isolated_and_processor_is_reentrant(checkpoint):
    model = SocialJev.from_pretrained(checkpoint)
    item = requests()[0]
    combined = model.query(item)[0]
    for query, expected in zip(item.queries, combined, strict=True):
        actual = model.query(Request(state=item.state, queries=[query]))[0][0]
        assert actual.probabilities == pytest.approx(expected.probabilities, abs=1e-6)
    processor = model.processor

    def encode_request(request):
        return [
            prompt
            for batch in iter(processor.encode(request).inputs.next, None)
            for prompt in batch.prompts
        ]

    with ThreadPoolExecutor(max_workers=2) as executor:
        submissions = list(executor.map(encode_request, requests()))
    assert [len(samples) for samples in submissions] == [5, 2]
    for samples in submissions:
        for sample in samples:
            assert isinstance(sample, TokenizedSample)
            ids = sample.ids
            text = processor.tokenizer.decode(ids, skip_special_tokens=False)
            assert text.count("state") == 1
            assert text.count("query") == 1
            assert text.count("option") == 1
            assert ids[-1] == processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert list(processor.decode([], processor.encode([]))) == []
    model.stop()


def test_tokenization_refill_reads_only_the_configured_requests(checkpoint, monkeypatch):
    monkeypatch.setenv("SOCIAL_JEV_TOKENIZATION_BATCH_SIZE", "1")
    model = SocialJev.from_pretrained(checkpoint)
    source = iter(requests())
    first, second = requests()
    encoded = model.processor.encode(source)
    assert encoded.inputs.next() == model.processor.encode(first).inputs.next()
    assert next(source) == second
    model.stop()


def test_decode_consumes_only_the_current_requests_scores(checkpoint):
    processor = Processor(PreTrainedTokenizerFast.from_pretrained(checkpoint))
    encoded = processor.encode(requests())
    scores = iter([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    results = processor.decode(scores, encoded)

    assert [answer.choice for answer in next(results)] == ["B", "B"]
    assert list(scores) == [6.0, 7.0]


@pytest.mark.parametrize("num_scores", [6, 8], ids=["missing", "extra"])
def test_decode_rejects_incorrect_number_of_scores(checkpoint, num_scores):
    processor = Processor(PreTrainedTokenizerFast.from_pretrained(checkpoint))
    encoded = processor.encode(requests())
    with pytest.raises(InferenceError, match="different number of candidate scores"):
        list(processor.decode([0.0] * num_scores, encoded))


def test_context_limit_and_execution_modes_fail_clearly(checkpoint):
    model = SocialJev.from_pretrained(checkpoint)
    with pytest.raises(ValueError, match="capacity"):
        model.query(Request(state="S " * 300, queries=requests()[0].queries))
    with pytest.raises(ValueError, match="Choose"):
        SocialJev.from_pretrained(checkpoint, serve=True)
    model.stop()


@pytest.mark.parametrize("overflow", [False, True], ids=["repeated-messages", "cache-eviction"])
def test_processor_batches_tokenization_and_preserves_candidate_ids(
    checkpoint, monkeypatch, overflow
):
    processor = Processor(PreTrainedTokenizerFast.from_pretrained(checkpoint))
    if overflow:
        # Both roles exceed their 64-entry capacity within the first refill.
        queries = [Query(text=f"Q {i}", options=[f"Q {i}", "A"]) for i in range(65)]
        items = (
            [Request(state="S", queries=queries)]
            + [Request(state="S", queries=[queries[-1]])] * 63
            + [Request(state="S", queries=[queries[0], queries[-1]])]
        )
    else:
        items = requests() * 32 + requests()[:1]
    expected = [
        candidate.ids
        for request in items
        for candidate in TokenizedSample.from_sample(
            Sample.from_request(request), processor.tokenizer
        ).split()
    ]

    tokenizer_calls = []
    apply_template = processor.tokenizer.apply_chat_template

    def tokenize(conversations, **kwargs):
        tokenizer_calls.append([messages[0] for messages in conversations])
        return apply_template(conversations, **kwargs)

    monkeypatch.setattr(processor.tokenizer, "apply_chat_template", tokenize)
    inputs = processor.encode(items).inputs
    assert not tokenizer_calls
    prompts = (prompt for batch in iter(inputs.next, None) for prompt in batch.prompts)
    assert next(prompts).ids == expected[0]
    assert len(tokenizer_calls) == 1
    assert [sample.ids for sample in prompts] == expected[1:]
    first_call, second_call = tokenizer_calls
    assert [message["role"] for message in first_call[:64]] == ["state"] * 64
    assert len(first_call) == 64 + (65 + 66 if overflow else 2 + 3)
    assert second_call[0] == {"role": "state", "content": "S"}
    assert {(m["role"], m["content"]) for m in second_call[1:]} == (
        {("query", "Q 0"), ("option", "Q 0")} if overflow else set()
    )


def test_transformers_loading_kwargs_reach_model(checkpoint, monkeypatch):
    tokenizer_loads = []
    load_tokenizer = AutoTokenizer.from_pretrained

    def load(model, **kwargs):
        tokenizer_loads.append(model)
        return load_tokenizer(model, **kwargs)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
    model = SocialJev.from_pretrained(model=checkpoint, dtype=torch.float64, local_files_only=True)
    try:
        assert model.engine.model.dtype == torch.float64
        assert len(tokenizer_loads) == 1
        assert model.processor.tokenizer is model.engine.tokenizer
        assert model.engine.model.config.backbone_config.pad_token_id is None
        assert model.engine.pad_id == model.engine.tokenizer.pad_token_id == 0
        assert len(model.query(requests())) == 2
    finally:
        model.stop()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for FlexAttention")
def test_packed_transformers_matches_independent_candidates(checkpoint):
    model = SocialJev.from_pretrained(checkpoint)
    items = requests()
    encoded = model.processor.encode(items)
    expected = list(model.processor.decode(model.engine.process(encoded.inputs), encoded))

    batch = packed_batches(
        FormatStep(items), model.processor.tokenizer, seq_len=256, local_batch_size=1
    ).next()
    assert batch is not None
    model.engine.model.backbone.set_attn_implementation("flex_attention")
    model.engine.model.to("cuda")
    batch = batch.to("cuda")
    with torch.no_grad():
        logits = model.engine.model(batch)
    actual = model.processor.decode(logits[batch.option_mask].tolist(), encoded)
    for packed, split in zip(actual, expected, strict=True):
        for result, reference in zip(packed, split, strict=True):
            assert result.probabilities == pytest.approx(reference.probabilities, abs=1e-6)
    model.stop()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for FlexAttention")
def test_packed_training_targets_follow_queries(checkpoint):
    model = SocialJev.from_pretrained(checkpoint)
    first, second = requests()

    def source():
        yield Sample(Sample.from_request(first).messages, [0, [0.1, 0.2, 0.7]])
        yield Sample(Sample.from_request(second).messages, [1])

    batches = packed_batches(
        SampleStep(source, 0, 1, infinite=False, shuffle_buffer_size=1),
        model.processor.tokenizer,
        seq_len=128,
        local_batch_size=2,
    )
    batch = batches.next()
    assert batch is not None
    assert batch.input_ids.shape[1] == 128
    for row, boundaries in zip(batch.input_ids, batch.message_boundaries, strict=True):
        assert (row[boundaries[-1] + 1 :] == model.processor.tokenizer.pad_token_id).all()
    assert batch.labels is not None
    assert batch.labels.flatten().tolist() == pytest.approx([1, 0, 0, 0.1, 0.2, 0.7, 0, 1, 0])
    model.engine.model.backbone.set_attn_implementation("flex_attention")
    model.engine.model.to("cuda")
    batch = batch.to("cuda")
    logits = model.engine.model(batch)
    assert batch.labels is not None
    assert logits.shape == batch.labels.shape
    assert torch.equal(logits.isneginf(), batch.option_indices < 0)
    log_probs = logits.float().log_softmax(-1).masked_fill(batch.option_indices < 0, 0)
    loss = -(batch.labels * log_probs).sum() / len(batch.labels)
    loss.backward()
    assert model.engine.model.decision_head.network[-1].weight.grad.isfinite().all()
    model.stop()


def test_dcp_loading_and_hf_export_preserve_predictions(checkpoint, tmp_path):
    import torch.distributed.checkpoint as dcp  # noqa: PLC0415 -- checkpoint exercise.

    from social_jev.model import SocialJevModel  # noqa: PLC0415 -- model export.

    original = SocialJev.from_pretrained(checkpoint, dtype=torch.bfloat16)
    expected = original.query(requests())
    saved = tmp_path / "step-10"
    state = dict(original.engine.model.state_dict())
    state["optimizer"] = {"exp_avg": torch.ones(4)}
    with pytest.warns(UserWarning, match="torch.distributed"):
        dcp.save(state, checkpoint_id=saved, no_dist=True)
    original.engine.model.config.save_pretrained(saved)
    original.processor.tokenizer.save_pretrained(saved)
    with pytest.warns(UserWarning, match="torch.distributed"):
        loaded = SocialJev.from_pretrained(saved)
    assert loaded.engine.model.dtype == torch.bfloat16
    assert loaded.query(requests()) == expected
    assert loaded.processor.tokenizer.chat_template == original.processor.tokenizer.chat_template

    destination = tmp_path / "hf-export"
    loaded.engine.model.save_pretrained(destination, max_shard_size="5GB")
    restored = SocialJevModel.from_pretrained(destination, dtype="auto")
    for name, value in original.engine.model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)
    assert restored.tokenizer.get_vocab() == original.processor.tokenizer.get_vocab()
    original.stop()
    loaded.stop()


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5, "auto", None])
def test_invalid_transformers_batch_size_fails_before_loading(monkeypatch, batch_size):
    def unexpected_load(*_args, **_kwargs):
        pytest.fail("Invalid settings should fail before checkpoint loading")

    monkeypatch.setattr("social_jev.model.SocialJevModel.Config.from_pretrained", unexpected_load)
    with pytest.raises(ConfigurationError, match="batch_size"):
        SocialJev.from_pretrained("checkpoint", batch_size=batch_size)


@pytest.mark.parametrize(
    ("settings", "expected_batches", "first_result_batches"),
    [({}, [1] * 18, [1, 1]), ({"batch_size": 16}, [16, 2], [16])],
)
def test_transformers_consumes_bounded_batches_for_every_input(
    checkpoint, monkeypatch, settings, expected_batches, first_result_batches
):
    model = SocialJev.from_pretrained(checkpoint, **settings)
    batch_sizes = []

    def score(batch):
        batch_sizes.append(len(batch))
        return [0.0] * len(batch)

    monkeypatch.setattr(model.engine, "process_batch", score)
    inputs = [requests()[1]] * 9
    try:
        expected = model.query(inputs)
        assert batch_sizes == expected_batches
        batch_sizes.clear()
        predictions = model.query(iter(inputs), streaming=True)
        assert not batch_sizes
        assert next(predictions) == expected[0]
        required = len(first_result_batches)
        assert batch_sizes[:required] == first_result_batches
        # The handoff containing the last required score can drain a full buffer.
        # The queue can refill it while the decoder yields the first prediction.
        capacity = model.engine.queue.max_undelivered_submissions
        assert len(batch_sizes) <= (required - 1) + capacity + capacity
        assert list(predictions) == expected[1:]
        assert batch_sizes == expected_batches
    finally:
        model.stop()


def test_transformers_prepares_the_next_batch_during_inference(checkpoint, monkeypatch):
    monkeypatch.setenv("SOCIAL_JEV_TOKENIZATION_BATCH_SIZE", "1")
    monkeypatch.setenv("SOCIAL_JEV_MAX_CONCURRENT_SUBMISSIONS", "8")
    monkeypatch.setenv("SOCIAL_JEV_SUBMISSION_BATCH_SIZE", "unused")
    model = SocialJev.from_pretrained(checkpoint, batch_size=2)
    first_forward = Event()
    second_prepared = Event()
    prepare_submissions = model.engine.prepare_submissions

    def observe_preparation(batches):
        submission_batches = prepare_submissions(batches)
        yield next(submission_batches)
        assert first_forward.wait(5)
        second_batch = next(submission_batches)
        second_prepared.set()
        yield second_batch
        yield from submission_batches

    def wait_for_preparation(_model, _inputs):
        first_forward.set()
        assert second_prepared.wait(5)

    monkeypatch.setattr(model.engine, "prepare_submissions", observe_preparation)
    model.engine.model.register_forward_pre_hook(wait_for_preparation)
    try:
        assert model.processor.inference_config is model.engine.queue.inference_config
        assert model.processor.inference_config.submission_batch_size == 2
        assert model.engine.queue.max_concurrent_submissions == 1
        assert len(model.query([requests()[1]] * 2)) == 2
    finally:
        model.stop()


def test_transformers_shutdown_waits_for_active_forward(checkpoint, monkeypatch):
    model = SocialJev.from_pretrained(checkpoint)
    forward_started = Event()
    release_started = Event()
    finish_forward = Event()
    release_model = model.engine.release_model

    def pause_forward(_model, _inputs):
        forward_started.set()
        assert finish_forward.wait(5)

    async def observe_release():
        release_started.set()
        await release_model()

    model.engine.model.register_forward_pre_hook(pause_forward)
    monkeypatch.setattr(model.engine, "release_model", observe_release)
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = executor.submit(model.query, requests())
        try:
            assert forward_started.wait(5)
            shutdown = executor.submit(model.stop)
            assert release_started.wait(5)
            assert model.engine.model is not None
        finally:
            finish_forward.set()
        shutdown.result(timeout=5)
        assert model.engine.model is None
        assert not model.engine.queue.thread.is_alive()
        with pytest.raises(CancelledError):
            pending.result(timeout=5)
