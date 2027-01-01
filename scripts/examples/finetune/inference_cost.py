r"""Measure warm inference on one NVIDIA H100 80GB from the repository root.

    uv run --no-project --with 'social-jev[vllm]' \
        python -m scripts.examples.finetune.inference_cost \
        --model social-jev/social-jev-0.6B-preview

Repeat for 1.7B and 4B. State splitting disables prefix caching.
Each pass times model.evaluate() separately for each benchmark, in seconds.
Model loading, dataset preparation and one warm-up pass are excluded.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts.prepare_css import load_data
from social_jev import SocialJev


def measure(model, test):
    # warm up each benchmark once
    for samples in test.values():
        model.evaluate(data=samples)

    timings = {benchmark: [] for benchmark in test}
    for _ in range(5):
        for benchmark, samples in test.items():
            started = perf_counter()
            model.evaluate(data=samples)
            timings[benchmark].append(perf_counter() - started)
    return timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    _, _, test = load_data()
    model = SocialJev.from_pretrained(
        args.model,
        backend="vllm",
        splitting_strategy="state",
        attention_backend="fa4",
        max_model_len=512,
        max_num_batched_tokens=32768,
    )
    try:
        timings = measure(model, test)
    finally:
        model.stop()

    output = Path("artifacts/finetune") / Path(args.model).name
    output.mkdir(parents=True, exist_ok=True)
    (output / "inference_timings.json").write_text(json.dumps(timings, indent=2) + "\n")


if __name__ == "__main__":
    main()
