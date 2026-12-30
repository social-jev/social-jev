"""Run the state layout and scalar scoring code on CPU at the optional vLLM boundary."""

import asyncio
import importlib
import json
import sys
from dataclasses import dataclass
from enum import Enum
from itertools import count, pairwise
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.nn.attention.flex_attention import create_mask

from social_jev import Query, Request, SocialJev
from social_jev.attention import (
    ATTENTION_LAYOUTS,
    AttentionLayout,
    AttentionMask,
    flex_attention_layout,
)
from social_jev.data import (
    CollateStep,
    Processor,
    PromptBatch,
    TokenizedSample,
    TrainingBatch,
)
from social_jev.exceptions import ConfigurationError, InferenceError
from social_jev.model import SocialJevModel
from social_jev.vllm import engine_settings, resolve_attention_backend, state_pooling_params
from social_jev.vllm.server import cli_arguments


class Backbone(torch.nn.Module):
    def __init__(self, **_kwargs):
        super().__init__()

    def load_weights(self, weights):
        return {name for name, _ in weights}


@pytest.fixture
def state_worker(monkeypatch):
    # Substitute only vLLM base classes, which are unavailable on CPU CI.
    class DefaultState:
        def __init__(self, config, model, _cache, device):
            self.model_config = config.model_config
            self.model = model
            self.device = device

        def add_request(self, *_args):
            pass

        def remove_request(self, *_args):
            pass

        def preprocess_state(self, *_args):
            pass

    modules = {
        "vllm.v1.attention.backend": {"AttentionCGSupport": SimpleNamespace(NEVER=0)},
        "vllm.v1.attention.backends.flex_attention": {
            "FlexAttentionBackend": object,
            "FlexAttentionImpl": object,
            "FlexAttentionMetadataBuilder": object,
        },
        "vllm.v1.worker.gpu.model_states.default": {"DefaultModelState": DefaultState},
        "vllm.model_executor.layers.pooler": {"Pooler": torch.nn.Module},
        "vllm.model_executor.model_loader.weight_utils": {
            "default_weight_loader": torch.Tensor.copy_
        },
        "vllm.model_executor.models.adapters": {"as_embedding_model": lambda cls: cls},
        "vllm.model_executor.models.qwen3": {"Qwen3ForCausalLM": Backbone},
    }
    for name, symbols in modules.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**symbols))
    worker = importlib.import_module("social_jev.vllm.pooling")
    yield SimpleNamespace(
        pooling=worker,
        batching=importlib.import_module("social_jev.vllm.batching"),
        attention=importlib.import_module("social_jev.vllm.attention"),
    )
    sys.modules.pop("social_jev.vllm.pooling", None)
    sys.modules.pop("social_jev.vllm.batching", None)
    sys.modules.pop("social_jev.vllm.attention", None)


@pytest.mark.usefixtures("state_worker")
@pytest.mark.parametrize("length", [127, 128, 129, 255, 256, 257])
def test_flex_option_isolation_at_block_boundaries(length):
    attention = importlib.import_module("social_jev.vllm.attention")
    layout = flex_attention_layout(
        [length - 22, length - 11, length - 6, length - 1],
        ["state", "query", "option", "option"],
    )
    mask, _ = attention.build_flex_batch_attention_layout([layout], [length], "cpu")
    tokens = torch.arange(length)
    actual = mask.mask_mod(0, 0, tokens[:, None], tokens[None, :])

    # The second option sees the shared prefix and its own tokens so far.
    expected = torch.ones(length, length, dtype=torch.bool).tril()
    expected[-5:, -10:-5] = False
    assert torch.equal(actual, expected)


@pytest.mark.usefixtures("state_worker")
@pytest.mark.parametrize("shape", [(64, 64), (128, 64), (128, 128)])
def test_flex_block_tables_preserve_visibility_across_prompts(shape):
    attention = importlib.import_module("social_jev.vllm.attention")
    # One block crosses a query boundary and another crosses the prompt boundary.
    layouts = [
        flex_attention_layout(
            [149, 158, 316, 339, 348, 370, 404],
            ["state", "query", "option", "option", "query", "option", "option"],
        ),
        flex_attention_layout([199, 208, 213, 218], ["state", "query", "option", "option"]),
    ]
    lengths = [405, 219]
    mask = attention.flex_mask(attention.batch_bounds(layouts, lengths), "cpu", shape)
    tokens = torch.arange(sum(lengths))
    expected = mask.mask_mod(0, 0, tokens[:, None], tokens[None, :])

    # Flex skips absent blocks and bypasses the token check for full blocks.
    actual = torch.zeros_like(expected)
    size, key_size = mask.BLOCK_SIZE
    for row, start in enumerate(range(0, sum(lengths), size)):
        rows = slice(start, start + size)
        for col in mask.kv_indices[0, 0, row, : mask.kv_num_blocks[0, 0, row]]:
            keys = slice(col * key_size, (col + 1) * key_size)
            actual[rows, keys] = expected[rows, keys]
        for col in mask.full_kv_indices[0, 0, row, : mask.full_kv_num_blocks[0, 0, row]]:
            actual[rows, col * key_size : (col + 1) * key_size] = True
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("state_split", [False, True])
def test_model_selects_batch_preparation(state_worker, state_split):
    config = SocialJevModel.Config(backbone_config={"hidden_size": 1})
    if state_split:
        config.state_split_attention_backend = "flex"
    settings = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=config, trust_remote_code=False),
        use_v2_model_runner=state_split,
        with_hf_config=lambda *_args, **_kwargs: config,
    )
    model = state_worker.pooling.PoolingModel(vllm_config=settings)
    expected = (
        state_worker.batching.StateSplitModelState
        if state_split
        else state_worker.pooling.DefaultModelState
    )
    assert model.get_model_state_cls() is expected
    if state_split:
        settings.use_v2_model_runner = False
        with pytest.raises(ConfigurationError, match="V2 model runner"):
            state_worker.pooling.PoolingModel(vllm_config=settings)


@pytest.mark.parametrize("backend", ATTENTION_LAYOUTS)
def test_state_warmup(state_worker, backend, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    if backend != "flex":
        monkeypatch.setitem(
            sys.modules,
            f"social_jev.vllm.kernels.flash_attention_{backend[-1]}",
            SimpleNamespace(attend=None),
        )
    config = SimpleNamespace(hf_config=SimpleNamespace(state_split_attention_backend=backend))
    state = state_worker.batching.StateSplitModelState(
        SimpleNamespace(model_config=config), SimpleNamespace(pooler=SimpleNamespace()), None, "cpu"
    )
    assert state_worker.attention.StateSplitBackend.get_name() == "CUSTOM"
    request = SimpleNamespace(
        req_id="_warmup_0_", prompt_len=2, pooling_params=SimpleNamespace(extra_kwargs=None)
    )
    state.add_request(0, request)
    batch = SimpleNamespace(
        req_ids=[request.req_id],
        query_start_loc_np=[0, 2],
        num_computed_tokens_np=[0],
        positions=torch.full((4,), -1, dtype=torch.long),
    )
    state.preprocess_state(batch)
    assert batch.positions.tolist() == [0, 1, 0, 0]
    assert state.model.pooler.state_split_metadata.option_positions.tolist() == [1]

    request.req_id = "real-passage"
    with pytest.raises(InferenceError, match="requires an attention layout"):
        state.add_request(1, request)


@torch.no_grad()
def test_custom_head_scores_the_same_options_in_both_layouts(state_worker, custom_model):
    config = custom_model.config
    settings = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=config, trust_remote_code=True),
        with_hf_config=lambda *_args, **_kwargs: config,
    )
    model = state_worker.pooling.PoolingModel(vllm_config=settings)
    custom_model.decision_head.scale.fill_(3.0)
    weights = custom_model.state_dict()
    model.load_weights(weights.items())
    pooler = model.pooler
    torch.testing.assert_close(
        pooler.decision_head.state_dict(), custom_model.decision_head.state_dict()
    )
    hidden = torch.randn(10, custom_model.config.backbone_config.hidden_size)
    positions = torch.tensor([1, 3, 4, 7, 9])
    expected = torch.cat([custom_model.decision_head(hidden[i : i + 1]) for i in positions])

    cursor = SimpleNamespace(last_token_indices_gpu=positions)
    option_scores = pooler(hidden, SimpleNamespace(get_pooling_cursor=lambda: cursor))
    pooler.state_split_metadata = SimpleNamespace(option_positions=positions, option_counts=[2, 3])
    state_scores = pooler(hidden, None)

    assert [len(row) for row in option_scores] == [1] * 5
    assert [len(row) for row in state_scores] == [2, 3]
    torch.testing.assert_close(torch.cat(option_scores), expected)
    torch.testing.assert_close(torch.cat(state_scores), expected)

    del weights["decision_head.scale"]
    with pytest.raises(ConfigurationError, match="scale"):
        model.load_weights(weights.items())


def test_score_reordered_states(state_worker):
    pooler = state_worker.pooling.DecisionHeadPooler(
        SocialJevModel.Config(backbone_config={"hidden_size": 1})
    )
    with torch.no_grad():
        pooler.decision_head.network[0].weight.fill_(1)
        pooler.decision_head.network[0].bias.zero_()
    state = state_worker.batching.StateSplitModelState(
        SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(state_split_attention_backend="flex")
            )
        ),
        SimpleNamespace(pooler=pooler),
        None,
        "cpu",
    )
    for index, ends in enumerate(([2, 3, 4], [2, 3])):
        sample = TokenizedSample(
            [1] * (2 + len(ends)), [0, 1, *ends], ["state", "query"] + ["option"] * len(ends)
        )
        fields = {
            "attention_layout": AttentionLayout(sample, "flex").visibility,
            "position_ids": np.asarray([0, 1] + [2] * len(ends), np.int32).tobytes(),
            "option_positions": ends,
        }
        state.add_request(
            index,
            SimpleNamespace(req_id=index, pooling_params=SimpleNamespace(extra_kwargs=fields)),
        )
    batch = SimpleNamespace(
        req_ids=[1, 0],
        query_start_loc_np=[0, 4, 9],
        num_computed_tokens_np=[0, 0],
        positions=torch.zeros(9, dtype=torch.long),
    )
    state.preprocess_state(batch)
    assert batch.positions.tolist() == [0, 1, 2, 2, 0, 1, 2, 2, 2]
    scores = pooler(torch.arange(9).float()[:, None], None)
    assert [x.tolist() for x in scores] == [[2, 3], [6, 7, 8]]
    batch.num_computed_tokens_np[0] = 1
    with pytest.raises(InferenceError, match="uncached"):
        state.preprocess_state(batch)
    state.remove_request(1)
    assert list(state.request_layouts) == [0]


def test_local_state_pooling_transport(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(AsyncEngineArgs=object, PoolingParams=SimpleNamespace)
    )
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(PoolerConfig=object))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(AsyncLLM=object))
    monkeypatch.delitem(sys.modules, "social_jev.vllm.offline", raising=False)
    offline = importlib.import_module("social_jev.vllm.offline")

    submitted_params = []

    class Engine:
        async def encode(self, prompt, params, request_id):
            submitted_params.append(params)
            assert request_id
            assert (
                params.extra_kwargs["position_ids"] == np.asarray([0, 1, 2, 2], np.int32).tobytes()
            )
            scores = [
                prompt["prompt_token_ids"][end] for end in params.extra_kwargs["option_positions"]
            ]
            yield SimpleNamespace(finished=True, outputs=SimpleNamespace(data=torch.tensor(scores)))

    engine = offline.OfflineVLLM.__new__(offline.OfflineVLLM)
    monkeypatch.setenv("SOCIAL_JEV_MAX_OUTSTANDING_PROMPTS", "2")
    config = engine.Config.from_environment(engine.submission_settings)
    engine.request_ids = count()
    monkeypatch.setattr(engine, "llm", Engine(), raising=False)
    engine.splitting_strategy = "state"
    monkeypatch.setattr(engine, "pooling_params", SimpleNamespace(task="embed"), raising=False)
    prompts = [
        TokenizedSample([1, 2, 3, 4], [0, 1, 2, 3], ["state", "query", "option", "option"])
    ] * 2
    engine.attention_backend = "flex"
    source = iter(prompts * 2)
    parent = Mock()
    parent.next.side_effect = lambda: next(source, None)
    submission_batches = engine.prepare_submissions(
        CollateStep(parent, config.submission_batch_size, PromptBatch)
    )
    submissions = next(submission_batches)
    assert len(submissions) == 2
    assert len(next(submission_batches)) == 2
    assert [asyncio.run(engine.submit_prompts(payload)) for payload, _, _ in submissions] == [
        [3, 4],
        [3, 4],
    ]
    assert submitted_params[0] is not submitted_params[1]
    assert not hasattr(engine.pooling_params, "extra_kwargs")


def test_state_layout_is_built_at_submission(checkpoint, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(PoolingParams=SimpleNamespace))
    model = SocialJev.from_pretrained(checkpoint)
    request = Request(state="S", queries=[Query(text=q, options=["A", "B"]) for q in ("Q", "R")])
    processor = Processor(model.processor.tokenizer, splitting_strategy="state")
    [batch] = iter(processor.encode(request).inputs.next, None)
    [sample] = batch.prompts
    assert isinstance(sample, TokenizedSample)
    params = state_pooling_params(sample, "flex")
    assert params.extra_kwargs["attention_layout"] == flex_attention_layout(
        sample.message_boundaries, sample.roles
    )
    assert list(map(len, sample.option_positions)) == [2, 2]
    model.stop()


def request_fields(sample, backend="flex"):
    return {
        "attention_layout": AttentionLayout(sample, backend).visibility,
        "position_ids": sample.position_ids.tobytes(),
        "option_positions": [end for query in sample.option_positions for end in query],
    }


@torch.inference_mode()
def test_scheduled_states_preserve_masks_positions_and_raw_scores(checkpoint, state_worker):  # noqa: C901 -- exercise the complete scheduled forward.
    baseline = SocialJev.from_pretrained(checkpoint)
    processor = Processor(baseline.processor.tokenizer, splitting_strategy="state")
    passages = [
        Request(
            state="S " * 145,
            queries=[
                Query(text="Q", options=["A", "B", "C"]),
                Query(text="R", options=["C", "A"]),
            ],
        ),
        Request(state="S", queries=[Query(text="R", options=["A", "C"])]),
        Request(
            state="T",
            queries=[Query(text=f"Q {i}", options=list("ABCDEFGH")) for i in range(8)],
        ),
    ]
    for replacement in ["A", "B B B"]:
        passages[0].queries[0].options[0] = replacement
        encoded = processor.encode(passages)
        # Request slots can be non-contiguous and differ from incoming request order.
        schedule = [1, 0, 2]
        samples = [prompt for batch in iter(encoded.inputs.next, None) for prompt in batch.prompts]
        ids = [samples[i].ids for i in schedule]
        lengths = list(map(len, ids))
        n = sum(lengths)
        positions = torch.zeros(n, dtype=torch.long)
        config = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(state_split_attention_backend="flex")
            )
        )
        pooler = state_worker.pooling.DecisionHeadPooler(baseline.engine.model.config)
        state = state_worker.batching.StateSplitModelState(
            config, SimpleNamespace(pooler=pooler), None, "cpu"
        )
        slots = [2, 7, 9]
        for i, sample in enumerate(samples):
            state.add_request(
                i,
                SimpleNamespace(
                    req_id=slots[i],
                    pooling_params=SimpleNamespace(extra_kwargs=request_fields(sample)),
                ),
            )
        batch = SimpleNamespace(
            num_tokens=n,
            req_ids=[7, 2, 9],
            query_start_loc_np=np.cumsum([0, *lengths]),
            positions=positions,
            num_computed_tokens_np=[0, 0, 0],
        )
        state.preprocess_state(batch)
        layers = [[SimpleNamespace(layer_names=["layer0", "layer1"])]]
        metadata = state.prepare_attn(batch, None, (), None, layers, None, False, 0, None)
        layout = metadata["layer0"]
        assert layout is metadata["layer1"] is pooler.state_split_metadata
        for slot in slots:
            state.remove_request(slot)
        assert not state.request_layouts
        visible = create_mask(layout.attention_layout.mask_mod, 1, 1, n, n, device="cpu")
        # Include the full/partial/absent tile decisions in the reference comparison.
        tile = torch.arange(n) // layout.attention_layout.BLOCK_SIZE[0]
        present = layout.attention_layout.to_dense()[0, 0][tile[:, None], tile[None, :]].bool()
        full_table = torch.zeros_like(layout.attention_layout.to_dense()[0, 0], dtype=torch.bool)
        for row, full_count in enumerate(layout.attention_layout.full_kv_num_blocks[0, 0]):
            full_table[
                row, layout.attention_layout.full_kv_indices[0, 0, row, :full_count].long()
            ] = True
        mask = (visible & present) | full_table[tile[:, None], tile[None, :]]
        ordered = [passages[i] for i in schedule]
        candidates = [
            prompt
            for batch in iter(baseline.processor.encode(ordered).inputs.next, None)
            for prompt in batch.prompts
        ]
        packed_ids = torch.tensor([token for sequence in ids for token in sequence])
        for end, expected in zip(layout.option_positions, candidates, strict=True):
            allowed = mask[0, 0, end]
            assert packed_ids[allowed].tolist() == expected.ids
            assert positions[allowed].tolist() == list(range(len(expected)))
        model = baseline.engine.model
        hidden = model.backbone(
            input_ids=packed_ids[None],
            attention_mask=mask,
            position_ids=positions[None],
            use_cache=False,
        ).last_hidden_state[0]
        pooler.decision_head = model.decision_head
        pooler.state_split_metadata = layout
        scores = pooler(hidden, None)

        assert [len(row) for row in scores] == [2, 5, 64]
        flat = torch.cat(scores).tolist()
        assert flat == pytest.approx(
            list(baseline.engine.process(baseline.processor.encode(ordered).inputs)), abs=1e-5
        )
        if replacement == "A":
            original = flat
        else:
            assert flat[:2] + flat[3:] == pytest.approx(original[:2] + original[3:], abs=1e-5)
    baseline.stop()


@torch.inference_mode()
@pytest.mark.filterwarnings("ignore:flex_attention called without torch.compile:UserWarning")
def test_state_flex_kernel_uses_grouped_mask_on_cpu(state_worker):
    n = 142
    batch = SimpleNamespace(
        num_tokens=n,
        req_ids=[0],
        query_start_loc_np=[0, n],
        positions=torch.zeros(n, dtype=torch.long),
        num_computed_tokens_np=[0],
    )
    sample = TokenizedSample([1] * n, [128, 131, 135, 141], ["state", "query", "option", "option"])
    layout = state_worker.batching.StateSplitMetadata.from_requests(
        {0: request_fields(sample)},
        batch,
        "cpu",
        state_worker.attention.build_flex_batch_attention_layout,
    )
    attention = state_worker.attention.StateSplitAttention()
    attention.num_heads, attention.num_kv_heads, attention.head_size, attention.scale = (
        2,
        1,
        16,
        0.25,
    )
    query = torch.arange(n * 32).reshape(n, 2, 16).float().sin()
    key = query[:, :1].contiguous()
    value = key.cos()
    output = torch.empty_like(query)
    with torch.compiler.set_stance("force_eager"):
        attention.forward(None, query, key, value, None, layout, output)

    for end in [135, 141]:
        allowed = list(range(132)) + (
            list(range(132, 136)) if end == 135 else list(range(136, 142))
        )
        scores = (query[end] @ key[allowed, 0].T * attention.scale).softmax(-1)
        torch.testing.assert_close(output[end], scores @ value[allowed, 0])


@pytest.mark.parametrize(
    ("backend", "architecture", "height"),
    [("flex", 9, None), ("fa3", 9, None), ("fa4", 9, 128), ("fa4", 10, 256), ("fa4", 11, 256)],
)
def test_scheduled_visibility_matches_existing_attention_mask(  # noqa: C901 -- reconstruct visible pairs for each kernel.
    backend, architecture, height, state_worker, monkeypatch
):

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (architecture, 0))
    # The second state starts in the middle of a block.
    for name in ("fa3", "fa4"):
        monkeypatch.setitem(
            sys.modules,
            f"social_jev.vllm.kernels.flash_attention_{name[-1]}",
            SimpleNamespace(attend=None),
        )
    roles = ["state", "query", "option", "option", "query", "option", "option"]
    samples = []
    for lengths in ([138, 7, 4, 17, 133, 4, 22], [2, 4, 3, 2, 5, 6, 1]):
        sample = TokenizedSample([42] * sum(lengths), (np.cumsum(lengths) - 1).tolist(), roles)
        samples.append(sample)
    samples.reverse()
    offsets = np.cumsum([0, *map(len, samples)])
    n = int(offsets[-1])
    batch = SimpleNamespace(
        positions=torch.zeros(n, dtype=torch.long),
        req_ids=["second", "first"],
        query_start_loc_np=offsets,
        num_computed_tokens_np=[0, 0],
    )
    scheduled = state_worker.batching.StateSplitMetadata.from_requests(
        dict(zip(batch.req_ids, [request_fields(s, backend) for s in samples], strict=True)),
        batch,
        "cpu",
        state_worker.attention.BATCH_ATTENTION_LAYOUTS[backend],
    )
    combined = TrainingBatch.from_samples([samples[0] + samples[1]])
    expected = create_mask(AttentionMask(combined).value.mask_mod, 1, 1, n, n, device="cpu")[0, 0]
    assert batch.positions.tolist() == combined.position_ids[0].tolist()
    assert scheduled.option_positions.tolist() == combined.option_positions[:, 1].tolist()
    meta = scheduled.attention_layout
    if backend == "flex":
        actual = create_mask(meta.mask_mod, 1, 1, n, n, device="cpu")[0, 0]
    elif backend == "fa3":
        actual = torch.zeros_like(expected)
        for start, end in pairwise(meta["message_cu_seqlens"]):
            actual[start:end, start:end] = torch.ones(
                end - start, end - start, dtype=torch.bool
            ).tril()
        assert meta["state"]["key_indices"] is None
        for name in ("state", "query"):
            group = meta[name]
            keys = torch.arange(n) if name == "state" else group["key_indices"]
            for i in range(len(group["cu_seqlens_q"]) - 1):
                rows = group["query_indices"][
                    group["cu_seqlens_q"][i] : group["cu_seqlens_q"][i + 1]
                ]
                columns = keys[group["cu_seqlens_k"][i] : group["cu_seqlens_k"][i + 1]]
                actual[rows[:, None], columns] = True
    else:
        actual = torch.zeros_like(expected)
        partial_counts, partial, full_counts, full, row_offsets, tile_offsets = meta["block_tables"]
        assert meta["block_shape"] == (height, 128)
        state = torch.repeat_interleave(torch.tensor(offsets[:-1]), torch.tensor(np.diff(offsets)))
        state_end, question, question_end, own = (x + state for x in meta["boundaries"])
        keys = torch.arange(n)[None]
        visible = (keys <= torch.arange(n)[:, None]) & (
            ((keys >= state[:, None]) & (keys < state_end[:, None]))
            | ((keys >= question[:, None]) & (keys < question_end[:, None]))
            | (keys >= own[:, None])
        )
        for i, (start, end) in enumerate(pairwise(offsets)):
            blocks = int(row_offsets[i + 1] - row_offsets[i])
            for row in range(blocks):
                rows = slice(start + height * row, min(start + height * (row + 1), end))
                for counts, table, complete in (
                    (partial_counts, partial, False),
                    (full_counts, full, True),
                ):
                    position = int(tile_offsets[i]) + row * ((end - start + 127) // 128)
                    for col in table[0, position : position + counts[0, row_offsets[i] + row]]:
                        cols = slice(start + 128 * int(col), min(start + 128 * (int(col) + 1), end))
                        actual[rows, cols] = True if complete else visible[rows, cols]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("available", "expected"), [({3, 4}, "fa4"), ({3}, "fa3"), (set(), "flex")]
)
@pytest.mark.filterwarnings("error")
def test_auto_attention_selection(monkeypatch, available, expected):
    monkeypatch.setitem(
        sys.modules,
        "vllm.vllm_flash_attn.flash_attn_interface",
        SimpleNamespace(is_fa_version_supported=available.__contains__),
    )
    assert resolve_attention_backend("auto") == expected
    assert resolve_attention_backend("flex") == "flex"
    if 4 not in available:
        with pytest.raises(ValueError, match="fa4"):
            resolve_attention_backend("fa4")


@pytest.mark.filterwarnings("error")
def test_missing_flash_attention(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn.flash_attn_interface", None)
    assert resolve_attention_backend("flex") == "flex"
    assert resolve_attention_backend("auto") == "flex"
    for backend in ("fa3", "fa4"):
        with pytest.raises(ImportError):
            resolve_attention_backend(backend)


@pytest.mark.parametrize("backend", ["fa3", "fa4"])
def test_unavailable_attention_fails_before_loading(monkeypatch, backend):
    monkeypatch.setitem(
        sys.modules,
        "vllm.vllm_flash_attn.flash_attn_interface",
        SimpleNamespace(is_fa_version_supported=lambda _version: False),
    )
    config = Mock()
    tokenizer = Mock()
    monkeypatch.setattr("social_jev.model.SocialJevModel.Config.from_pretrained", config)
    monkeypatch.setattr("social_jev.model.AutoTokenizer.from_pretrained", tokenizer)
    with pytest.raises(ValueError, match=backend):
        SocialJev.from_pretrained("checkpoint", backend="vllm", attention_backend=backend)
    config.assert_not_called()
    tokenizer.assert_not_called()


@pytest.mark.parametrize("serve", [False, True])
def test_engine_receives_resolved_settings(monkeypatch, checkpoint, serve):
    engine = Mock(submission_settings=("MAX_OUTSTANDING_PROMPTS", "RESULT_BUFFER_FACTOR"))
    monkeypatch.setitem(sys.modules, "social_jev.vllm.offline", SimpleNamespace(OfflineVLLM=engine))
    monkeypatch.setattr("social_jev.vllm.server.OnlineVLLM", engine)
    SocialJev.from_pretrained(checkpoint, backend="vllm", attention_backend="flex", serve=serve)
    settings = engine.call_args.kwargs
    assert settings["splitting_strategy"] == "state"
    assert settings["async_scheduling"] is True
    assert settings["attention_config"] == {"backend": "CUSTOM"}
    assert settings["hf_overrides"]["state_split_attention_backend"] == "flex"
    assert settings["runner"] == "pooling"
    assert settings["pooler_config"]["seq_pooling_type"] == "LAST"


@pytest.mark.parametrize("backend", ["fa4", "fa3", "flex"])
def test_splitting_and_attention_are_independent(monkeypatch, backend):
    monkeypatch.setitem(
        sys.modules,
        "vllm.vllm_flash_attn.flash_attn_interface",
        SimpleNamespace(is_fa_version_supported=lambda _version: True),
    )
    options = engine_settings(
        splitting_strategy="option", attention_backend=backend, enable_prefix_caching=True
    )
    assert options["enable_prefix_caching"]
    assert "enable_chunked_prefill" not in options
    if backend == "flex":
        assert options["attention_config"] == {"backend": "FLEX_ATTENTION"}
    else:
        assert options["attention_config"] == {
            "backend": "FLASH_ATTN",
            "flash_attn_version": int(backend[-1]),
        }
    state = engine_settings(splitting_strategy="state", attention_backend=backend)
    assert state["attention_config"]["backend"] == "CUSTOM"
    assert state["hf_overrides"]["state_split_attention_backend"] == backend
    assert not state["enable_prefix_caching"]
    assert not state["enable_chunked_prefill"]


@pytest.mark.parametrize(
    ("strategy", "backend"), [("option", "FLEX_ATTENTION"), ("state", "CUSTOM")]
)
def test_attention_config_for_local_and_server_inference(strategy, backend):
    class Backend(Enum):
        FLASH_ATTN = "module.Class"

    @dataclass
    class AttentionConfig:
        backend_per_kind: dict[str, Backend]
        backend: Backend = Backend.FLASH_ATTN

    config = AttentionConfig({})
    mapping = {"backend_per_kind": {}, "backend": Backend.FLASH_ATTN}
    for supplied in (config, mapping):
        settings = engine_settings(
            splitting_strategy=strategy, attention_backend="flex", attention_config=supplied
        )
        expected = {"backend": backend, "backend_per_kind": {}}
        assert settings["attention_config"] == expected
        args = cli_arguments(settings)
        assert json.loads(args[args.index("--attention-config") + 1]) == expected
    assert config.backend is Backend.FLASH_ATTN
    assert mapping["backend"] is Backend.FLASH_ATTN

    overrides = {"full_attention": Backend.FLASH_ATTN}
    for supplied in (AttentionConfig(overrides), {"backend_per_kind": overrides}):
        with pytest.raises(ValueError, match=r"Remove backend_per_kind.*attention_backend"):
            engine_settings(
                splitting_strategy=strategy, attention_backend="flex", attention_config=supplied
            )


def test_server_serializes_attention_backend_by_name():
    class Backend(Enum):
        FLASH_ATTN = "module.Class"

    args = cli_arguments({"attention_config": {"backend": Backend.FLASH_ATTN}})
    assert json.loads(args[1]) == {"backend": "FLASH_ATTN"}


def test_invalid_server_attention_setting():
    with pytest.raises(
        ConfigurationError, match=r"attention_config.*Replace the unsupported set.*JSON-compatible"
    ):
        cli_arguments({"attention_config": {"backend": {"FLASH_ATTN"}}})


@pytest.mark.parametrize(
    ("architecture", "shape"),
    [
        ((8, 0), (128, 64)),
        ((8, 9), (128, 64)),
        ((9, 0), (64, 64)),
        ((10, 0), (64, 64)),
        ((12, 0), (128, 128)),
    ],
)
def test_flex_settings(state_worker, architecture, shape):
    block_shape, options = state_worker.attention.flex_attention_settings(architecture)
    assert block_shape == shape
    assert options == (
        {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 2, "num_warps": 4}
        if architecture == (9, 0)
        else {}
    )


def test_state_batch_invariance_fails_before_loading(monkeypatch, state_worker):
    assert not state_worker.attention.StateSplitBackend.supports_batch_invariance()
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    config = Mock()
    monkeypatch.setattr("social_jev.model.SocialJevModel.Config.from_pretrained", config)
    with pytest.raises(ValueError, match="splitting_strategy='option'"):
        SocialJev.from_pretrained("checkpoint", backend="vllm")
    config.assert_not_called()
    assert (
        engine_settings(splitting_strategy="option", attention_backend="flex")["attention_config"][
            "backend"
        ]
        == "FLEX_ATTENTION"
    )


@pytest.mark.parametrize("strategy", ["option", "state"])
def test_state_split_backend_is_reserved(strategy):
    with pytest.raises(ValueError, match=r"Remove it from hf_overrides.*splitting_strategy"):
        engine_settings(
            splitting_strategy=strategy,
            attention_backend="flex",
            hf_overrides={"state_split_attention_backend": "flex"},
        )


@pytest.mark.parametrize("strategy", ["state", "option"])
def test_async_scheduling_can_be_disabled(strategy):
    settings = engine_settings(
        splitting_strategy=strategy, attention_backend="flex", async_scheduling=False
    )
    assert settings["async_scheduling"] is False


def test_invalid_batch_invariance_setting(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "true")
    with pytest.raises(ConfigurationError, match="VLLM_BATCH_INVARIANT"):
        engine_settings()
