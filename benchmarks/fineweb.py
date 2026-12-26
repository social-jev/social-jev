# /// script
# requires-python = ">=3.12"
# dependencies = ["social-jev[compute]"]
# [tool.ty.environment]
# extra-paths = ["."]
# ///

"""Benchmark SocialJev on 100,000 FineWeb documents."""

import argparse
from itertools import islice

from datasets import load_dataset
from telemetry import Telemetry

from social_jev import Query, Request, SocialJev
from social_jev.integrations import Modal


def requests():
    documents = load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train", streaming=True)

    query = Query(
        text="Does this passage discuss education policy?",
        options=["No", "Yes"],
    )

    for document in islice(documents, 100_000):
        text = document["text"]  # ty: ignore[invalid-argument-type, not-subscriptable]
        yield Request(state=text[:12_000], queries=[query])


@Modal(gpu="H100!", timeout=2400)
async def benchmark(size):
    documents = list(requests())
    model = SocialJev.from_pretrained(
        f"social-jev/social-jev-{size}B-preview",
        backend="vllm",
        # Serving is optional. We enable it to collect vLLM metrics.
        serve=True,
        attention_backend="fa4",
        max_model_len=32_768,
        max_num_batched_tokens=32_768,
        gpu_memory_utilization=0.9,
    )
    try:
        async with Telemetry(model, documents) as telemetry:
            async for _ in model.aquery(documents, streaming=True):
                pass
        return telemetry.results
    finally:
        model.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["0.6", "1.7", "4"], default="0.6")
    size = parser.parse_args().size

    results = benchmark(size)
    results.save(f"artifacts/fineweb/socialjev-{size}b-preview")
