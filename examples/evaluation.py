"""Evaluate two queries on labeled states."""

from social_jev import Query, SocialJev
from social_jev.metrics import accuracy, f1

if __name__ == "__main__":
    queries = [
        Query(
            text="Does the state concern transport?",
            options=["Yes", "No"],
        ),
        Query(
            text="Does the state describe an expansion of public services?",
            options=["Yes", "No"],
        ),
    ]
    data = [
        {
            "state": "The council expanded the bus network.",
            "label": [0, 0],
        },
        {
            "state": "The government closed three schools.",
            "label": [1, 1],
        },
    ]

    model = SocialJev.from_pretrained(
        "social-jev/social-jev-0.6B-preview",
    )
    evaluation = model.evaluate(
        data=data,
        queries=queries,
        metrics={"accuracy": accuracy, "f1": f1},
    )
    model.stop()

    print(evaluation.scores)
    for request_predictions in evaluation.predictions:
        for prediction in request_predictions:
            print(prediction.choice, prediction.probabilities)
