# /// script
# requires-python = ">=3.12"
# dependencies = ["social-jev[compute]"]
# [tool.ty.environment]
# extra-paths = ["."]
# ///

"""Benchmark SocialJev on 100,000 Wikipedia articles."""

import argparse
from itertools import islice
from random import Random

from datasets import load_dataset
from telemetry import Telemetry

from social_jev import Query, Request, SocialJev
from social_jev.integrations import Modal


def requests():
    base = "hf://datasets/omarkamali/wikipedia-monthly/20261001/en/train"
    shards = Random(42).sample(range(1450), 1000)
    files = [f"{base}/train_part_{index:03d}.parquet" for index in shards]
    articles = load_dataset("parquet", data_files=files, split="train", streaming=True)
    articles = articles.shuffle(seed=42, buffer_size=10_000)  # ty: ignore[unknown-argument]

    query = Query(
        text="Does this passage discuss education policy?",
        options=["No", "Yes"],
    )

    for article in islice(articles, 100_000):
        text = article["text"]  # ty: ignore[invalid-argument-type, not-subscriptable]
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
    results.save(f"artifacts/wikipedia/socialjev-{size}b-preview")
