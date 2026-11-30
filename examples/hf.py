"""Run a complete inference function remotely with HuggingFaceJobs."""

from social_jev import Query, Request, SocialJev
from social_jev.integrations import HuggingFaceJobs


@HuggingFaceJobs()
def main():
    request = Request(
        state="The council expanded the bus network.",
        queries=[Query(text="Which policy area is discussed?", options=["Transport", "Education"])],
    )
    model = SocialJev.from_pretrained("social-jev/social-jev-0.6B-preview", backend="vllm")
    try:
        return model.query(request)[0][0]
    finally:
        model.stop()


if __name__ == "__main__":
    print(main())
