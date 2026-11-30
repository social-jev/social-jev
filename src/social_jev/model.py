"""Public typed classification through Transformers or vLLM."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, cast

from transformers import AutoTokenizer

from .config import SocialJevConfig
from .data import Processor
from .evaluation import evaluate
from .integrations.context import active_provider
from .metrics import accuracy
from .types import OptimizationResult

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from transformers import PreTrainedTokenizerBase

    from .data import Sample
    from .evaluation import OnlineEval
    from .integrations.context import RemoteClient
    from .training import TrainConfig
    from .types import EvaluationResult, Metrics, Query, QueryResult, Request


class SocialJev:
    """A SocialJev model for classifying documents against candidate answers.

    Use `from_pretrained()` to load a model, then `query()` to obtain the
    selected answer and probabilities for each question. `evaluate()` measures
    performance against labeled examples, and `optimize()` improves the
    wording of a question and its candidate answers.

    Training is a separate operation: `SocialJev.train()` loads its own model,
    saves the requested outputs, and releases its resources when finished.

    Examples:
        Load a model and classify a document:

        >>> from social_jev import Query, Request
        >>> model = SocialJev.from_pretrained(  # doctest: +SKIP
        ...     "social-jev/social-jev-0.6B-preview"
        ... )
        >>> request = Request(
        ...     state="The bus network expanded.",
        ...     queries=[Query(
        ...         text="Which policy area?",
        ...         options=["Transport", "Education"],
        ...     )],
        ... )
        >>> results = model.query(request)  # doctest: +SKIP
        >>> answer = results[0][0].choice  # doctest: +SKIP
        >>> model.stop()  # doctest: +SKIP
    """

    def __init__(
        self,
        processor: Processor | None,
        engine,
        *,
        serve: bool = False,
        remote: RemoteClient | None = None,
    ):
        """A model assembled from local components or a remote connection.

        Users normally construct instances through `from_pretrained()`.

        Args:
            processor: Converts requests into model inputs and scores into
                answers. None when processing happens on a remote machine.
            engine: Runs the model locally. None for a remote model.
            serve: Whether this instance uses a managed vLLM server.
            remote: Connection to a model running on a remote machine.
        """
        self.local_processor = processor
        self.engine = engine
        self.serve = serve
        self.remote = remote

    @property
    def processor(self) -> Processor:
        """Access request processing on the machine that loaded the model."""
        if self.local_processor is None:
            message = "Request processing runs on the remote worker"
            raise AttributeError(message)
        return self.local_processor

    @classmethod
    def from_pretrained(cls, repo, *, backend=None, serve=False, **kwargs):
        """Load a checkpoint and configure its inference backend.

        Args:
            repo: Hugging Face model repository or local checkpoint directory.
            backend: Inference backend: "transformers" or "vllm". Defaults to
                Transformers.
            serve: Launch a managed vLLM HTTP server. Requires backend="vllm".
                Otherwise, inference runs through the local backend.
            **kwargs: Arguments forwarded to the selected backend's model loader.
                Transformers accepts options such as device_map and dtype.
                vLLM accepts options such as tensor_parallel_size,
                gpu_memory_utilization, and max_model_len.

        Returns:
            SocialJev: Loaded model with synchronous query support.
                Both local and server-based vLLM also support asynchronous queries.

        Examples:
            Load with Transformers:

            >>> model = SocialJev.from_pretrained(repo)  # doctest: +SKIP

            Load with local vLLM:

            >>> model = SocialJev.from_pretrained(  # doctest: +SKIP
            ...     repo, backend="vllm", gpu_memory_utilization=0.6
            ... )

            Launch a vLLM server using two GPUs:

            >>> model = SocialJev.from_pretrained(  # doctest: +SKIP
            ...     repo, backend="vllm", serve=True, tensor_parallel_size=2
            ... )
        """
        backend = "transformers" if backend is None else backend
        if backend not in {"transformers", "vllm"} or (serve and backend != "vllm"):
            message = "Choose transformers offline, vllm offline, or vllm with serve=True"
            raise ValueError(message)
        provider = active_provider.get()
        if provider is not None:
            remote = provider.start(str(repo), backend=backend, serve=serve, **kwargs)
            return cls(None, None, serve=serve, remote=remote)
        if isinstance(repo, Path):
            repo = repo.expanduser().resolve()
        else:
            checkpoint_config = SocialJevConfig.from_pretrained(
                repo,
                revision=kwargs.get("revision") or "main",
                token=kwargs.get("hf_token") if backend == "vllm" else kwargs.get("token"),
                local_files_only=kwargs.get("local_files_only", False),
            )
            kwargs["revision"] = getattr(checkpoint_config, "_commit_hash", None) or kwargs.get(
                "revision"
            )
        if backend == "transformers":
            from .transformers import TransformersEngine  # noqa: PLC0415

            engine = TransformersEngine(repo, **kwargs)
            tokenizer = engine.tokenizer
        else:
            repo = str(repo)
            tokenizer = AutoTokenizer.from_pretrained(repo, revision=kwargs.get("revision"))
            if serve:
                from .vllm.server import Server  # noqa: PLC0415

                engine = Server(repo, **kwargs)
            else:
                from .vllm.offline import VllmEngine  # noqa: PLC0415

                engine = VllmEngine(repo, **kwargs)
        processor = Processor(cast("PreTrainedTokenizerBase", tokenizer))
        return cls(processor, engine, serve=serve)

    def query(self, requests: Request | list[Request]) -> list[list[QueryResult]]:
        """Submit requests synchronously; results are ordered by document, then query."""
        if self.remote is not None:
            return self.remote.submit(requests)
        encoded = self.processor.encode(requests)
        scores = self.engine.process(encoded.inputs)
        return self.processor.decode(scores, encoded)

    async def aquery(self, requests: Request | list[Request]) -> list[list[QueryResult]]:
        """Submit requests asynchronously with vLLM; results are ordered by document, then query."""
        if self.remote is not None:
            return await self.remote.asubmit(requests)
        if not hasattr(self.engine, "aprocess"):
            message = "aquery requires backend='vllm'"
            raise RuntimeError(message)
        encoded = await asyncio.to_thread(self.processor.encode, requests)
        scores = await self.engine.aprocess(encoded.inputs)
        return await asyncio.to_thread(self.processor.decode, scores, encoded)

    def evaluate(
        self,
        *,
        data,
        queries: Query | list[Query] | None = None,
        metrics: Metrics = accuracy,
        calibration_bins: int = 10,
    ) -> EvaluationResult:
        """Score shared or per-row queries with named metrics on selected decisions."""
        return evaluate(
            self, data=data, queries=queries, metrics=metrics, calibration_bins=calibration_bins
        )

    def optimize(
        self, *, query: Query, trainset, valset=None, metric=None, **kwargs
    ) -> OptimizationResult:
        """Optimize a query and its options against labeled examples using AsyncGEPA.

        Pass GEPA lists or data loaders as trainset and valset. Continuous rollouts
        are enabled by default and use the async vLLM backend. Other optimizer
        arguments, including the sampling strategy and budget, go to AsyncGEPA.
        """
        from async_gepa import optimize  # noqa: PLC0415

        from social_jev.optim import (  # noqa: PLC0415
            AsyncGEPAAdapter,
            GEPAAdapter,
            accuracy,
            get_proposer_kwargs,
            get_scheduler_kwargs,
        )

        scheduler_kwargs = get_scheduler_kwargs(kwargs)
        adapter_class = (
            AsyncGEPAAdapter if scheduler_kwargs["scheduler"] is not None else GEPAAdapter
        )
        adapter = adapter_class(self, query, accuracy if metric is None else metric)
        proposer_kwargs = get_proposer_kwargs(kwargs)
        result = optimize(
            seed_candidate={"query": query.model_dump_json()},
            trainset=trainset,
            valset=valset,
            adapter=adapter,
            **scheduler_kwargs,
            **proposer_kwargs,
            **kwargs,
        )
        return OptimizationResult(
            query=adapter.candidate_query(result.candidates[result.best_idx]),
            result=result,
        )

    def stop(self):
        """Release model resources and stop any server launched by this instance."""
        if self.remote is not None:
            self.remote.close()
        else:
            self.engine.stop()

    @staticmethod
    def train(  # noqa: PLR0913 -- public training inputs and output destinations.
        *,
        repo: str | Path,
        revision: str | None = None,
        trainset: Callable[[], Iterable[Sample]],
        valset: Callable[[], Iterable[Sample]] | None = None,
        evals: dict[str, OnlineEval] | None = None,
        config: TrainConfig,
        run_dir: str | Path | None = None,
        final_save_to: str | Path | None = None,
    ) -> None:
        """Fine-tune a checkpoint and save the training outputs.

        Training expects the GPUs it uses to be free. If an inference instance
        is running on those GPUs, close it with `model.stop()` first. Training
        loads its own model and does not reuse or stop inference instances.

        A Hugging Face checkpoint starts a new optimizer and schedule. A local
        DCP training checkpoint restores the saved training state so the run
        can continue.

        For multiple GPUs, launch the calling script with `torchrun`.
        Each process participates in training; only the main process writes
        the final Hugging Face export.

        Args:
            repo: Hugging Face repository name, or a Path to a local Hugging
                Face model or DCP training checkpoint.
            revision: Repository revision to load. Applies to Hugging Face
                repositories.
            trainset: Callable returning a fresh iterable of labeled Sample
                objects. For remote training, load the dataset inside this callable
                so fetching happens on the rented machine. Script-defined helper
                functions can travel with it; imported modules must be installed
                remotely. Captured in-memory data may also be serialized.
            valset: Optional callable returning validation samples.
            evals: Optional named benchmarks evaluated using the current model
                weights. Each name identifies its results in the logs.
            config: Training settings, including learning rates, batch sizes,
                checkpoint frequency and validation/evaluation intervals.
            run_dir: Directory for logs and resumable checkpoints. Defaults
                to `artifacts/train-<date>--<time>` when omitted or None.
            final_save_to: Optional destination for the final BF16 model.
                A Path saves locally; a string uploads to a Hugging Face
                repository with private repository creation requested.
                None skips this export. Resumable checkpoints are still
                saved in run_dir.

        Returns:
            None. Outputs are saved before training resources are released.
        """
        inputs = {
            "config": config,
            "repo": repo,
            "revision": revision,
            "trainset": trainset,
            "valset": valset,
            "evals": evals,
            "run_dir": run_dir,
        }
        provider = active_provider.get()
        if provider is not None:
            provider.train(**inputs, final_save_to=final_save_to)
            return

        from .training.trainer import Trainer  # noqa: PLC0415 -- optional training runtime.

        Trainer(**inputs).run(final_save_to=final_save_to)
