"""Run inference across two GPUs using data parallelism."""

from social_jev import Query, Request, SocialJev

if __name__ == "__main__":
    query = Query(
        text="Which policy area is discussed?",
        options=["Transport", "Education"],
    )
    requests = [
        Request(
            state="The council expanded the bus network.",
            queries=[query],
        ),
        Request(
            state="The government recruited more teachers.",
            queries=[query],
        ),
    ]

    model = SocialJev.from_pretrained(
        "social-jev/social-jev-0.6B-preview",
        backend="vllm",
        serve=True,
        data_parallel_size=2,
    )
    results = model.query(requests)
    model.stop()

    for request_results in results:
        print(request_results[0].choice)
