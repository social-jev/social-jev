"""Submit labelled samples as a public dataset pull request.

Sign in with `uv run hf auth login` before running this example.
Replace the samples and metadata with your own data before submitting.
"""

from social_jev.contribute import Metadata, donate


def main():
    samples = [
        {
            "messages": [
                {
                    "role": "state",
                    "content": "We should expand bus services to underserved villages.",
                },
                {
                    "role": "query",
                    "content": "Does this statement support expanding public transport?",
                },
                {"role": "option", "content": "Supports"},
                {"role": "option", "content": "Opposes"},
            ],
            "labels": [0],
        },
        {
            "messages": [
                {
                    "role": "state",
                    "content": "We should not spend more money expanding bus services.",
                },
                {
                    "role": "query",
                    "content": "Does this statement support expanding public transport?",
                },
                {"role": "option", "content": "Supports"},
                {"role": "option", "content": "Opposes"},
            ],
            "labels": [1],
        },
    ]

    metadata = Metadata(
        citation="Smith, Jane 2026 Transport Policy Examples",
        dataset_description=(
            "Two synthetic English statements written for this example illustrate "
            "opposing positions on public transport expansion. They contain no "
            "personal data and are not quotations from real debates."
        ),
        tasks_description=(
            "Identify whether each statement supports or opposes expanding public "
            "transport. Each sample contains one query with two options, and its "
            "label gives the zero-based index of the correct option."
        ),
        languages=["en"],
        licenses=["cc0-1.0"],
    )

    donate(samples, metadata)


if __name__ == "__main__":
    main()
