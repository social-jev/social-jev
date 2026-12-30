"""Optimize a query using the hosted reflector (requires OPENROUTER_API_KEY)."""

from social_jev import Query, Request, SocialJev
from social_jev.optim import Reflector

if __name__ == "__main__":
    query = Query(
        text="Does the author support expanding bus services?",
        options=["Supports", "Opposes"],
    )
    trainset = [
        {
            "state": "More frequent buses would make commuting much easier.",
            "label": 0,
        },
        {
            "state": "The proposed bus expansion is a waste of public money.",
            "label": 1,
        },
    ]
    valset = [
        {
            "state": "Our neighbourhood urgently needs another bus route.",
            "label": 0,
        },
        {
            "state": "The council should cancel its plans for additional buses.",
            "label": 1,
        },
    ]

    model = SocialJev.from_pretrained(
        "social-jev/social-jev-0.6B-preview",
        backend="vllm",
        serve=True,
    )
    reflector = Reflector.from_provider("openrouter/z-ai/glm-5.3-flash")

    optimization = model.optimize(
        query=query,
        trainset=trainset,
        valset=valset,
        reflection_strategy=reflector,
        max_metric_calls=50,
    )
    results = model.query(
        Request(
            state="Extending the bus network would benefit everyone.",
            queries=[optimization.query],
        ),
    )
    print(optimization.query)
    print(results[0][0].choice)

    reflector.stop()
    model.stop()
