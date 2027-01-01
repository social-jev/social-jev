r"""Fine-tune SocialJev on politeness, emotion and figurative language.

This script assumes four local GPUs for data parallelism (DP 4), with one
model replica per GPU. To use two GPUs, set both --nproc-per-node and
TrainConfig.data_parallel_replicate_degree to 2.

Sign in to Hugging Face and run from the repository root

    uv run --no-project --with 'social-jev[train]' --with accelerate \
        torchrun --standalone --nproc-per-node=4 -m examples.finetune \
        --model social-jev/social-jev-0.6B-preview

The trained model goes to a private repository under your account.
Training metrics and test scores go to artifacts/finetune/<model>/.
"""

import argparse
import json
import os
import random
from pathlib import Path
from statistics import mean

from huggingface_hub import HfApi

from scripts.prepare_css import load_data, to_samples
from social_jev import SocialJev
from social_jev.evaluation import OnlineEval
from social_jev.metrics import accuracy
from social_jev.training import TrainConfig
from social_jev.training.lr_schedule import WarmupStableDecay
from social_jev.types import Metrics


def macro_f1(probabilities, labels):
    predictions = [max(range(len(p)), key=p.__getitem__) for p in probabilities]
    return mean(
        2
        * sum(p == y == label for p, y in zip(predictions, labels, strict=True))
        / (predictions.count(label) + labels.count(label))
        for label in set(labels)
    )


METRICS: Metrics = {"accuracy": accuracy, "macro_f1": macro_f1}


def evaluate(model, test):
    return {
        benchmark: model.evaluate(data=samples, metrics=METRICS).scores
        for benchmark, samples in test.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="social-jev/social-jev-0.6B-preview")
    args = parser.parse_args()
    name = args.model.split("/")[-1]
    output = Path("artifacts/finetune") / name
    hub = HfApi()
    destination = f"{hub.whoami()['name']}/{name}-css"
    if hub.repo_exists(destination) and not hub.model_info(destination).private:
        message = f"{destination} is public. Make it private before uploading."
        raise ValueError(message)

    train, validation, test = load_data()
    train_samples = to_samples(train)
    random.Random(0).shuffle(train_samples)

    SocialJev.train(
        model=args.model,
        trainset=train_samples,
        valset=to_samples(validation),
        evals={
            benchmark: OnlineEval(data=samples, metrics=METRICS)
            for benchmark, samples in validation.items()
        },
        config=TrainConfig(
            steps=25,
            seq_len=256,
            local_batch_size=16,
            global_batch_size=64,
            data_parallel_replicate_degree=4,
            data_parallel_shard_degree=1,
            backbone_lr=1e-5,
            head_lr=1e-4,
            lr_schedule=WarmupStableDecay(warmup_steps=5),
            val_steps=5,
            eval_steps=5,
        ),
        run_dir=output,
        final_save_to=destination,
    )

    if int(os.environ["RANK"]) == 0:
        scores = {}
        for stage, checkpoint in (("pre_finetuning", args.model), ("post_finetuning", destination)):
            model = SocialJev.from_pretrained(checkpoint, device_map="cuda")
            scores[stage] = evaluate(model, test)
            model.stop()

        summary = json.dumps(scores, indent=2)
        (output / "summary.json").write_text(summary + "\n")
        print(summary)


if __name__ == "__main__":
    main()
