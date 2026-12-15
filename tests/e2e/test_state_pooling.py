"""Run the state layout and scalar scoring code on CPU at the optional vLLM boundary."""

import asyncio
import importlib
import sys
from itertools import count
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from social_jev import Query, Request, SocialJev
from social_jev.attention import AttentionLayout, flex_attention_layout
from social_jev.data import Processor, TokenizedSample
from social_jev.vllm import state_pooling_params


class Backbone(torch.nn.Module):
    def __init__(self, **_kwargs):
        super().__init__()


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
        "vllm.model_executor.model_loader.weight_utils": {"default_weight_loader": None},
        "vllm.model_executor.models.adapters": {"as_embedding_model": lambda cls: cls},
        "vllm.model_executor.models.qwen3": {"Qwen3ForCausalLM": Backbone},
    }
    for name, symbols in modules.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**symbols))
    worker = importlib.import_module("social_jev.vllm.pooling")
    yield worker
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
def test_flex_block_tables_preserve_visibility_across_prompts():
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
    mask, _ = attention.build_flex_batch_attention_layout(layouts, lengths, "cpu")
    tokens = torch.arange(sum(lengths))
    expected = mask.mask_mod(0, 0, tokens[:, None], tokens[None, :])

    # Flex skips absent blocks and bypasses the token check for full blocks.
    actual = torch.zeros_like(expected)
    size = attention.BLOCK_SIZE
    for row, start in enumerate(range(0, sum(lengths), size)):
        rows = slice(start, start + size)
        for col in mask.kv_indices[0, 0, row, : mask.kv_num_blocks[0, 0, row]]:
            keys = slice(col * size, (col + 1) * size)
            actual[rows, keys] = expected[rows, keys]
        for col in mask.full_kv_indices[0, 0, row, : mask.full_kv_num_blocks[0, 0, row]]:
            actual[rows, col * size : (col + 1) * size] = True
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("state_split", [False, True])
def test_model_selects_batch_preparation(state_worker, state_split):
    config = SimpleNamespace(backbone_config=SimpleNamespace(hidden_size=1))
    if state_split:
        config.state_split_attention_backend = "flex"
    settings = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=config),
        use_v2_model_runner=state_split,
        with_hf_config=lambda *_args, **_kwargs: config,
    )
    model = state_worker.PoolingModel(vllm_config=settings)
    expected = state_worker.StateSplitModelState if state_split else state_worker.DefaultModelState
    assert model.get_model_state_cls() is expected
    if state_split:
        settings.use_v2_model_runner = False
        with pytest.raises(ValueError, match="V2 model runner"):
            state_worker.PoolingModel(vllm_config=settings)


def test_score_reordered_states(state_worker):
    pooler = state_worker.ScalarPooler(
        SimpleNamespace(backbone_config=SimpleNamespace(hidden_size=1))
    )
    with torch.no_grad():
        pooler.decision_head.network[0].weight.fill_(1)
        pooler.decision_head.network[0].bias.zero_()
    state = state_worker.StateSplitModelState(
        SimpleNamespace(model_config=None), SimpleNamespace(pooler=pooler), None, "cpu"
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
    with pytest.raises(ValueError, match="uncached"):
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

    engine = offline.VllmEngine.__new__(offline.VllmEngine)
    engine.request_ids = count()
    engine.engine = Engine()
    engine.splitting_strategy = "state"
    engine.pooling_params = SimpleNamespace(task="embed")
    prompts = [
        TokenizedSample([1, 2, 3, 4], [0, 1, 2, 3], ["state", "query", "option", "option"])
    ] * 2
    engine.attention_backend = "flex"
    assert asyncio.run(engine.submit_prompts(prompts)) == [3, 4, 3, 4]
    assert submitted_params[0] is not submitted_params[1]
    assert not hasattr(engine.pooling_params, "extra_kwargs")


def test_state_layout_is_built_at_submission(checkpoint, monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(PoolingParams=SimpleNamespace))
    model = SocialJev.from_pretrained(checkpoint)
    request = Request(state="S", queries=[Query(text=q, options=["A", "B"]) for q in ("Q", "R")])
    processor = Processor(model.processor.tokenizer, splitting_strategy="state")
    [sample] = processor.encode(request).inputs
    assert isinstance(sample, TokenizedSample)
    assert sample.attention_layout is None
    params = state_pooling_params(sample, "flex")
    assert sample.attention_layout is not None
    assert params.extra_kwargs["attention_layout"] == sample.attention_layout.visibility
    assert sample.attention_layout.visibility == flex_attention_layout(
        sample.message_boundaries, sample.roles
    )
    assert list(map(len, sample.option_positions)) == [2, 2]
    model.stop()
