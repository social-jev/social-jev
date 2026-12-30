"""Benchmark local reflection on a CCDV patent sample with train and validation splits.

Run with uv run python scripts/benchmarks/local_reflector.py sample.json.
Add --modal to run on a rented H100. Add --dflash to enable speculative decoding.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from social_jev import Query, SocialJev
from social_jev.optim import Reflector


def benchmark(trainset, valset, *, dflash=False):
    """Measure optimization time and balanced validation accuracy on one GPU."""
    from async_gepa.strategies.proposal_sampling import PxNSampling  # noqa: PLC0415

    query = Query(
        "Does the invention primarily concern measurement, testing, optics, timekeeping, "
        "control systems, computing, information storage, speech or audio processing, "
        "or nuclear technology?",
        ["Does not apply", "Applies"],
    )
    counts = [sum(row["label"] == label for row in valset) for label in (0, 1)]
    weights = [len(valset) / (2 * count) for count in counts]

    def weighted_accuracy(predictions, labels):
        scores = [
            weights[label] if probabilities.index(max(probabilities)) == label else 0.0
            for probabilities, label in zip(predictions, labels, strict=True)
        ]
        return scores, None

    speculative_config = None
    if dflash:
        speculative_config = {
            "method": "dflash",
            "model": "modal-labs/Qwen3.5-9B-DFlash",
            "num_speculative_tokens": 7,
        }

    model = SocialJev.from_pretrained(
        "social-jev/social-jev-4B-preview",
        backend="vllm",
        serve=True,
        gpu_memory_utilization=0.2,
        max_model_len=2048,
    )
    try:
        reflector = Reflector.from_pretrained(
            "Qwen/Qwen3.5-9B",
            gpu_memory_utilization=0.7,
            max_model_len=2048,
            dtype="bfloat16",
            reasoning_parser="qwen3",
            language_model_only=True,
            speculative_config=speculative_config,
        )
        try:
            start = perf_counter()
            result = model.optimize(
                query=query,
                trainset=trainset,
                valset=valset,
                metric=weighted_accuracy,
                reflection_strategy=reflector,
                reflection_lm_kwargs={
                    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
                },
                max_in_flight_proposals=64,
                max_in_flight_rollouts=512,
                max_proposal_age=3,
                sampling_strategy=PxNSampling(p=2, n=2),
                max_metric_calls=5000,
            )
            return {
                "optimization_seconds": perf_counter() - start,
                "metric_calls": result.result.total_metric_calls,
                "validation_balanced_accuracy": result.result.val_aggregate_scores[
                    result.result.best_idx
                ],
                "query": result.query.model_dump(),
            }
        finally:
            reflector.stop()
    finally:
        model.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--modal", action="store_true")
    parser.add_argument("--dflash", action="store_true")
    args = parser.parse_args()
    sample = json.loads(args.sample.read_text())
    run = benchmark
    if args.modal:
        from social_jev.integrations import Modal

        run = Modal(gpu="H100", timeout=1800)(benchmark)
    print(
        json.dumps(run(sample["train"], sample["validation"][:128], dflash=args.dflash), indent=2)
    )
