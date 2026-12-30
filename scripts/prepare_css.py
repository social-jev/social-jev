"""Reconstruct the three screened datasets from their public sources."""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from datasets import Dataset, DownloadManager
from huggingface_hub import hf_hub_download

from social_jev import Sample

BENCHMARKS = {
    "politeness": ("wiki_politeness/test.json", ["Polite", "Neutral", "Impolite"]),
    "carer_emotion": ("emotion/test.json", ["Fear", "Anger", "Joy", "Sadness", "Love", "Surprise"]),
    "flute": ("flute/test-classification.json", ["Idiom", "Metaphor", "Sarcasm", "Simile"]),
}


def training_texts(revisions, downloads):
    url = "https://zissou.infosci.cornell.edu/convokit/datasets/wikipedia-politeness-corpus/wikipedia-politeness-corpus.zip"
    archive = Path(downloads.download(url)).read_bytes()
    if sha256(archive).hexdigest() != revisions["cornell"]:
        message = "The Cornell politeness archive has changed."
        raise ValueError(message)
    with (
        ZipFile(BytesIO(archive)) as corpus,
        corpus.open("wikipedia-politeness-corpus/utterances.jsonl") as file,
    ):
        politeness = {
            item["id"]: f"{item['user']}: {item['text']}" for item in map(json.loads, file)
        }

    path = hf_hub_download(
        "ColumbiaNLP/FLUTE",
        "train.jsonl",
        repo_type="dataset",
        revision=revisions["flute"],
        token=False,
    )
    with Path(path).open() as file:
        flute = [
            f"premise: {item['premise']}\n\nhypothesis: {item['hypothesis']}"
            for item in map(json.loads, file)
            if item["type"] in BENCHMARKS["flute"][1]
        ]

    texts = {}
    for split in ("train", "validation"):
        path = hf_hub_download(
            "dair-ai/emotion",
            f"split/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=revisions["emotion"],
            token=False,
        )
        texts[split] = {
            "politeness": politeness,
            "flute": flute,
            "carer_emotion": list(Dataset.from_parquet(path)["text"]),
        }
    return texts


def load_data():
    # some labels were incorrect. for example, "i feel amazing right now"
    # was labelled surprise instead of joy. we dropped ambiguous examples
    # and saved each retained source id or index with its reviewed label.
    with Path("assets/examples/corrected_css.json").open() as file:
        selection = json.load(file)

    revisions = selection["revisions"]
    downloads = DownloadManager()
    texts = training_texts(revisions, downloads)
    texts["test"] = {}
    root = f"https://raw.githubusercontent.com/SALT-NLP/LLMs_for_CSS/{revisions['css']}/css_data"
    data = {"train": {}, "validation": {}, "test": {}}
    for benchmark, (path, options) in BENCHMARKS.items():
        with Path(downloads.download(f"{root}/{path}")).open() as file:
            source = json.load(file)
        query = next(iter(source["prompts"].values()))
        texts["test"][benchmark] = source["context"]
        for split, benchmarks in data.items():
            benchmarks[benchmark] = [
                {
                    "state": texts[split][benchmark][index],
                    "query": query,
                    "options": options,
                    "label": label,
                }
                for index, label in selection[benchmark][split]
            ]
    return data["train"], data["validation"], data["test"]


def to_samples(data):
    return [
        Sample(
            messages=[
                {"role": "state", "content": sample["state"]},
                {"role": "query", "content": sample["query"]},
                *[{"role": "option", "content": option} for option in sample["options"]],
            ],
            labels=[sample["label"]],
            metadata={"benchmark": benchmark},
        )
        for benchmark, samples in data.items()
        for sample in samples
    ]
