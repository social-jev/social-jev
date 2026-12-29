import asyncio
import json
import os
import subprocess
import sys
from itertools import pairwise

import pytest

from social_jev import Query, Request, SocialJev

requires_gpu = pytest.mark.skipif(
    os.environ.get("SOCIAL_JEV_GPU_TESTS") != "1",
    reason="Set SOCIAL_JEV_GPU_TESTS=1 on a Linux CUDA host with social-jev[vllm] installed",
)
pytestmark = [
    pytest.mark.filterwarnings("ignore:.*torch.jit.*is deprecated:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:Unclosed context:ResourceWarning"),
]


@requires_gpu
@pytest.mark.parametrize(
    ("custom", "splitting_strategy"), [(False, "option"), (True, "option"), (True, "state")]
)
@pytest.mark.filterwarnings("ignore:(FA4 |Could not import FlashAttention).*Using .*:UserWarning")
def test_native_vllm_checkpoint_loading_offline_and_online(  # noqa: C901 -- Exercise both native backend lifecycles.
    checkpoint,
    custom_model,
    custom,
    splitting_strategy,
):
    if custom:
        custom_model.decision_head.scale.fill_(3.0)
        custom_model.save_pretrained(checkpoint)
    request = Request(state=" ".join(["S"] * 80), queries=[Query(text="Q", options=["A", "B"])])
    items = [
        request,
        Request(state="S", queries=[Query(text="R", options=["B", "C", "A"])]),
    ]
    # Keep the CPU reference's CUDA graph-capture checks out of the vLLM parent process.
    reference = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
import sys
from social_jev import Request, SocialJev
model = SocialJev.from_pretrained(sys.argv[1], trust_remote_code=sys.argv[2] == "True")
items = [Request.model_validate(item) for item in json.load(sys.stdin)]
results = model.query(items)
print(json.dumps([[result.probabilities for result in group] for group in results]))
model.stop()
""",
            str(checkpoint),
            str(custom),
        ],
        input=json.dumps([item.model_dump() for item in items]),
        capture_output=True,
        text=True,
        check=True,
    )
    expected_batch = json.loads(reference.stdout)

    async def check_calls(model):
        batches = [items, list(reversed(items)), items[:1]]
        expected_batches = [expected_batch, list(reversed(expected_batch)), expected_batch[:1]]
        results = await asyncio.gather(
            *(model.aquery(batch) for batch in batches),
            asyncio.to_thread(model.query, items),
        )
        for actual, expected_groups in zip(
            results, [*expected_batches, expected_batch], strict=True
        ):
            assert [len(group) for group in actual] == [len(group) for group in expected_groups]
            for group, expected_group in zip(actual, expected_groups, strict=True):
                for result, wanted in zip(group, expected_group, strict=True):
                    assert result.probabilities == pytest.approx(wanted, abs=0.01)
        assert model.query([]) == []
        assert await model.aquery([]) == []

    async def check_backend(serve):
        model = SocialJev.from_pretrained(
            checkpoint,
            backend="vllm",
            splitting_strategy=splitting_strategy,
            serve=serve,
            max_num_batched_tokens=16 if splitting_strategy == "option" else 512,
            max_num_seqs=1,
            **({"trust_remote_code": True} if custom else {}),
        )
        try:
            actual = model.query(request)
            assert actual[0][0].probabilities == pytest.approx(expected_batch[0][0], abs=0.01)
            await check_calls(model)
        finally:
            model.stop()
        assert not model.engine.queue.thread.is_alive()
        model.stop()

    for serve in (False, True):
        asyncio.run(check_backend(serve))


SCORE_TOLERANCE = 0.005


def scoring_passages(first_option):
    return [
        Request(
            state="S",
            queries=[
                Query(text="Q", options=[first_option, "B", "C"]),
                Query(text="R", options=["C", "B", "A"]),
            ],
        ),
        # The second passage spans more than one 128-token attention block.
        Request(
            state=" ".join(["S"] * 128),
            queries=[Query(text="R", options=[" ".join(["B"] * 25), "C"])],
        ),
    ]


@pytest.fixture
def reference_scores(scoring_checkpoint):
    reference = SocialJev.from_pretrained(scoring_checkpoint)
    try:
        return [
            list(
                reference.engine.process(
                    reference.processor.encode(scoring_passages(option)).inputs
                )
            )
            for option in ("A", "S S S")
        ]
    finally:
        reference.stop()


def test_reference_distinguishes_every_option(reference_scores):
    original, changed = reference_scores
    for scores in reference_scores:
        assert len(scores) == 8
        assert all(b - a > 2 * SCORE_TOLERANCE for a, b in pairwise(sorted(scores)))
    assert abs(changed[0] - original[0]) > 0.01
    assert changed[1:] == pytest.approx(original[1:], abs=SCORE_TOLERANCE)


@requires_gpu
@pytest.mark.parametrize("serve", [False, True], ids=["offline", "managed-http"])
@pytest.mark.parametrize("attention_backend", ["flex", "fa3", "fa4"])
@pytest.mark.parametrize("splitting_strategy", ["option", "state"])
def test_inference_scores_and_option_independence(
    scoring_checkpoint, reference_scores, attention_backend, splitting_strategy, serve
):
    if attention_backend != "flex":
        flash = pytest.importorskip(
            "vllm.vllm_flash_attn.flash_attn_interface", exc_type=ImportError
        )
        if not flash.is_fa_version_supported(int(attention_backend[-1])):
            pytest.skip(f"{attention_backend} is unavailable on this device")

    model = SocialJev.from_pretrained(
        scoring_checkpoint,
        backend="vllm",
        serve=serve,
        attention_backend=attention_backend,
        splitting_strategy=splitting_strategy,
        max_model_len=256,
        max_num_batched_tokens=512,
    )
    try:
        for option, expected in zip(("A", "S S S"), reference_scores, strict=True):
            passages = scoring_passages(option)
            inputs = model.processor.encode(passages).inputs
            num_prompts = sum(len(batch.prompts) for batch in iter(inputs.next, None))
            assert num_prompts == (2 if splitting_strategy == "state" else 8)
            scores = list(model.engine.process(model.processor.encode(passages).inputs))
            assert scores == pytest.approx(expected, abs=SCORE_TOLERANCE)
            if option == "A":
                original = scores
            else:
                assert abs(scores[0] - original[0]) > 0.01
                assert scores[1:] == pytest.approx(original[1:], abs=SCORE_TOLERANCE)
            results = asyncio.run(model.aquery(passages))
            assert [[len(q.probabilities) for q in row] for row in results] == [[3, 3], [2]]
    finally:
        model.stop()
