"""Fine-tune a checkpoint and save the resulting model locally."""

from pathlib import Path

from social_jev import Sample, SocialJev
from social_jev.training import TrainConfig
from social_jev.training.lr_schedule import WarmupStableDecay


def sample(state, label):
    return Sample(
        messages=[
            {"role": "state", "content": state},
            {
                "role": "query",
                "content": "Which policy area is discussed?",
            },
            {"role": "option", "content": "Transport"},
            {"role": "option", "content": "Education"},
        ],
        labels=[label],
    )


if __name__ == "__main__":
    trainset = [
        sample("The council expanded the bus network.", 0),
        sample("The government recruited more teachers.", 1),
        sample("A new railway station opened yesterday.", 0),
        sample("The school introduced smaller classes.", 1),
    ]
    SocialJev.train(
        model="social-jev/social-jev-0.6B-preview",
        trainset=trainset,
        config=TrainConfig(
            steps=20,
            backbone_lr=1e-5,
            head_lr=1e-3,
            lr_schedule=WarmupStableDecay(warmup_steps=10),
        ),
        run_dir=Path("runs/example"),
        final_save_to=Path("models/example"),
    )
