"""Model definition and public classification API."""

from __future__ import annotations

import asyncio
import inspect
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import torch
from torch import nn
from transformers import (
    AutoConfig,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
    Qwen3Config,
    Qwen3Model,
)
from transformers.dynamic_module_utils import resolve_trust_remote_code

from .attention import AttentionMask, Positions
from .data import InferenceBatch, Processor, TrainingBatch
from .evaluation import evaluate
from .metrics import accuracy
from .types import OptimizationResult, SocialJevSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from transformers import PreTrainedTokenizerBase

    from .data import Sample
    from .evaluation import OnlineEval
    from .training import TrainConfig
    from .types import EvaluationResult, Metrics, Query, QueryResult, Request


# --- Utilities ---------------------------------------------------------------


def is_dcp_checkpoint(source: str | Path) -> bool:
    """Identify a local distributed checkpoint."""
    return isinstance(source, Path) and (source / ".metadata").is_file()


def load_dcp_weights(source: Path, names: Iterable[str]) -> dict[str, torch.Tensor]:
    """Read the requested model tensors, preserving their saved dtypes."""
    import torch.distributed.checkpoint as dcp  # noqa: PLC0415 -- only needed for DCP.

    reader = dcp.FileSystemReader(source)
    metadata = reader.read_metadata().state_dict_metadata
    weights = {}
    for name in names:
        tensor = metadata[name]
        assert isinstance(tensor, dcp.TensorStorageMetadata)
        weights[name] = torch.empty(tensor.size, dtype=tensor.properties.dtype, device="cpu")
    dcp.load(weights, storage_reader=reader, no_dist=True)
    return weights


# --- Model configuration -----------------------------------------------------


class SocialJevConfig(PretrainedConfig):
    """Describe the backbone and decision head used by SocialJev.

    Args:
        backbone_config: Saved Qwen3 settings.
        decision_head: Serialized decision head settings.
        schema: Architecture format version. Unversioned models use the original linear head.
        **kwargs: Hugging Face checkpoint metadata.

    Examples:
        >>> config = SocialJevConfig(backbone_config={"model_type": "qwen3", "hidden_size": 16})
        >>> config.backbone_config.hidden_size
        16
    """

    model_type = "social_jev"
    """Architecture identifier preserved in mert exports."""
    sub_configs: ClassVar = {"backbone_config": Qwen3Config}
    """Configuration types used by the nested backbone."""

    def __init__(self, backbone_config=None, decision_head=None, schema=1, **kwargs):
        """Load the nested backbone configuration without flattening."""
        if schema not in (1, 2):
            message = f"Unsupported SocialJev schema {schema}."
            raise ValueError(message)
        self.schema = 2
        self.decision_head = (
            {"type": "linear"} if schema == 1 or decision_head is None else decision_head
        )
        # HF constructs an empty config when comparing saved settings with defaults
        self.backbone_config = Qwen3Config(**(backbone_config or {}))
        super().__init__(**kwargs)
        self.tie_word_embeddings = False
        self.backbone_config.tie_word_embeddings = False

    def replace_decision_head(self, decision_head: DecisionHead.Config) -> None:
        """Replace the head and discard the preview model's linear-only AutoModel mapping."""
        self.decision_head = asdict(decision_head)
        if hasattr(self, "auto_map"):
            del self.auto_map

    def get_text_config(self, decoder=None, encoder=None):
        """Expose the nested text configuration to HF and vLLM introspection."""
        del decoder, encoder
        return self.backbone_config


AutoConfig.register("social_jev", SocialJevConfig)


# --- Model architecture ------------------------------------------------------


class DecisionHead:
    """Serialize and validate the module that scores individual options."""

    @dataclass(frozen=True, slots=True)
    class Config:
        """Store only the custom class definition needed by a worker or model export."""

        class_name: str
        definition: str
        type: Literal["custom"] = "custom"

        @classmethod
        def from_class(cls, implementation: type[nn.Module]) -> DecisionHead.Config:
            """Capture one self-contained class from the caller's Python source."""
            try:
                definition = dedent(inspect.getsource(implementation))
            except (OSError, TypeError) as error:
                message = "Define the decision head in a Python file so its source can be saved."
                raise ValueError(message) from error
            return cls(implementation.__name__, definition)

        def load_class(self) -> type[nn.Module]:
            """Execute a caller-supplied or explicitly trusted definition."""
            namespace: dict = {
                "__name__": "social_jev_decision_head",
                "torch": torch,
                "nn": nn,
                "F": nn.functional,
            }
            exec(self.definition, namespace)  # noqa: S102 -- supplied class or opted-in checkpoint.
            return namespace[self.class_name]

    @staticmethod
    def load_saved_class(config: SocialJevConfig, *, trust_remote_code: bool) -> type[nn.Module]:
        """Require permission before running Python from a saved model."""
        if config.decision_head["type"] == "linear":
            return LinearDecisionHead
        if config.decision_head["type"] != "custom":
            message = f"Unknown decision head type: {config.decision_head['type']}"
            raise ValueError(message)
        resolve_trust_remote_code(
            trust_remote_code is True,
            config.name_or_path,
            has_local_code=False,
            has_remote_code=True,
        )
        return DecisionHead.Config(
            class_name=config.decision_head["class_name"],
            definition=config.decision_head["definition"],
        ).load_class()

    @staticmethod
    @torch.no_grad()
    def validate(module: nn.Module, hidden_size: int) -> None:
        """Check custom heads before training materializes their parameters."""
        if dict(module.named_buffers()).keys() - module.state_dict().keys():
            message = "Register all decision head buffers with persistent=True."
            raise ValueError(message)
        reference = next(module.parameters(), torch.empty(0))
        training = module.training
        module.eval()
        for count in (1, 2):
            logits = module(reference.new_zeros((count, hidden_size)))
            if (
                not isinstance(logits, torch.Tensor)
                or not logits.is_floating_point()
                or logits.shape != (count,)
            ):
                message = "The decision head must return a floating tensor of shape (num_options,)."
                raise ValueError(message)
        module.train(training)


class LinearDecisionHead(nn.Module):
    """Score each candidate with a single linear layer.

    Args:
        input_dim: Backbone hidden-state width.
    """

    def __init__(self, input_dim: int):
        super().__init__()
        # this could be a plain Linear, but initial checkpoints also supported multi-layer
        # MLPs; removing Sequential would require translating their saved parameter names
        self.network = nn.Sequential(nn.Linear(input_dim, 1))

    def forward(self, hidden_states):
        """Return one score per candidate hidden state."""
        return self.network(hidden_states).squeeze(-1)


class SocialJevModel(PreTrainedModel):
    """Load the backbone and scalar-head weights from a SocialJev checkpoint.

    Args:
        config: Backbone and decision head settings.
        decision_head: Implementation of the configured scalar classifier.

    Examples:
        >>> model = SocialJevModel.from_pretrained(model)  # doctest: +SKIP
    """

    config_class = SocialJevConfig
    """Configuration class for scalar-head checkpoints."""
    base_model_prefix = "backbone"
    """Checkpoint prefix for backbone parameters."""
    _supports_sdpa = True
    """Enable the backbone's scaled dot-product attention implementation."""

    def __init__(
        self, config: SocialJevConfig, *, decision_head: type[nn.Module] = LinearDecisionHead
    ):
        super().__init__(config)
        self.tokenizer: PreTrainedTokenizerBase | None = None
        self.backbone = Qwen3Model(config.backbone_config)
        self.decision_head = decision_head(config.backbone_config.hidden_size)
        if decision_head is not LinearDecisionHead:
            DecisionHead.validate(self.decision_head, config.backbone_config.hidden_size)
        self.post_init()

    @classmethod
    def from_pretrained(cls, model: str | Path, **kwargs):
        """Load an HF repository or a local HF/DCP checkpoint."""
        source = model.expanduser().resolve() if isinstance(model, Path) else model
        hub_kwargs = {
            key: kwargs[key]
            for key in ("revision", "token", "cache_dir", "local_files_only", "subfolder")
            if key in kwargs
        }
        config = SocialJevConfig.from_pretrained(source, **hub_kwargs)
        decision_head = DecisionHead.load_saved_class(
            config, trust_remote_code=kwargs.pop("trust_remote_code", False)
        )
        weights_path = source
        if is_dcp_checkpoint(source):
            assert isinstance(source, Path)
            with torch.device("meta"):
                structure = cls(config, decision_head=decision_head)
            kwargs["state_dict"] = load_dcp_weights(source, structure.state_dict())
            kwargs.setdefault("dtype", "auto")
            weights_path = None
        model = super().from_pretrained(
            weights_path, config=config, decision_head=decision_head, **kwargs
        )
        model.tokenizer = AutoTokenizer.from_pretrained(source, **hub_kwargs)
        return model

    def save_pretrained(self, save_directory, **kwargs):
        """Save weights and configuration with the attached tokenizer and template."""
        super().save_pretrained(save_directory, **kwargs)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(save_directory)

    def forward(self, batch: InferenceBatch | TrainingBatch):
        """Return a tensor of scores arranged by query and option."""
        input_ids = batch.input_ids
        if isinstance(batch, TrainingBatch):
            attention_mask = {"full_attention": AttentionMask(batch).value}
            position_ids = Positions(batch).value
            option_positions = batch.option_positions
            option_indices = batch.option_indices
        else:
            attention_mask = batch.attention_mask
            position_ids = None
            rows = torch.arange(input_ids.shape[0], device=input_ids.device)
            positions = attention_mask.sum(dim=-1) - 1
            option_positions = torch.stack((rows, positions), dim=-1)
            option_indices = rows[:, None]

        hidden = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        ).last_hidden_state
        batch_indices, token_indices = option_positions.unbind(dim=-1)
        option_hidden_states = hidden[batch_indices, token_indices]
        scores = self.decision_head(option_hidden_states)
        return scores[option_indices.clamp(min=0)].masked_fill(option_indices < 0, -torch.inf)


# --- Public API --------------------------------------------------------------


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

    def __init__(self, processor: Processor | None, engine, *, serve: bool = False):
        """A model assembled from its request processor and inference engine.

        Args:
            processor: Converts requests into model inputs and scores into answers.
                None for a remote client, whose server does this work.
            engine: Local inference engine or remote inference client.
            serve: Whether this instance uses a managed vLLM server.
        """
        self.local_processor = processor
        self.engine = engine
        self.serve = serve

    @property
    def processor(self) -> Processor:
        """The local processor; remote clients process requests on the server."""
        if self.local_processor is None:
            message = "Remote clients process requests on the server."
            raise AttributeError(message)
        return self.local_processor

    @classmethod
    def from_pretrained(cls, model, *, backend=None, serve=False, **kwargs):
        """Load a checkpoint and configure its inference backend.

        Args:
            model: Hugging Face model repository or local checkpoint directory.
            backend: Inference backend: "transformers" or "vllm". Defaults to
                Transformers.
            serve: Launch a managed vLLM HTTP server. Requires backend="vllm".
                Otherwise, inference runs through the local backend.
            **kwargs: Arguments forwarded to the selected backend's model loader.
                Set trust_remote_code=True after reviewing a saved custom head
                in config.json. Transformers accepts device_map and dtype.
                vLLM accepts options such as tensor_parallel_size,
                gpu_memory_utilization, and max_model_len.

        Returns:
            SocialJev: Loaded model with synchronous query support.
                Both local and server-based vLLM also support asynchronous queries.

        Examples:
            Load with Transformers:

            >>> model = SocialJev.from_pretrained(model)  # doctest: +SKIP

            Load with local vLLM:

            >>> model = SocialJev.from_pretrained(  # doctest: +SKIP
            ...     model, backend="vllm", gpu_memory_utilization=0.6
            ... )

            Launch a vLLM server using two GPUs:

            >>> model = SocialJev.from_pretrained(  # doctest: +SKIP
            ...     model, backend="vllm", serve=True, tensor_parallel_size=2
            ... )
        """
        backend = "transformers" if backend is None else backend
        if backend not in {"transformers", "vllm"} or (serve and backend != "vllm"):
            message = "Choose transformers offline, vllm offline, or vllm with serve=True"
            raise ValueError(message)
        if isinstance(model, Path):
            model = model.expanduser().resolve()
        else:
            checkpoint_config = SocialJevConfig.from_pretrained(
                model,
                revision=kwargs.get("revision") or "main",
                token=kwargs.get("hf_token") if backend == "vllm" else kwargs.get("token"),
                local_files_only=kwargs.get("local_files_only", False),
            )
            kwargs["revision"] = getattr(checkpoint_config, "_commit_hash", None) or kwargs.get(
                "revision"
            )
        if backend == "transformers":
            from .transformers import TransformersEngine  # noqa: PLC0415

            engine = TransformersEngine(model, **kwargs)
            tokenizer = engine.tokenizer
        else:
            model = str(model)
            tokenizer = AutoTokenizer.from_pretrained(model, revision=kwargs.get("revision"))
            if serve:
                from .vllm.server import Server  # noqa: PLC0415

                engine = Server(model, **kwargs)
            else:
                from .vllm.offline import VllmEngine  # noqa: PLC0415

                engine = VllmEngine(model, **kwargs)
        processor = Processor(cast("PreTrainedTokenizerBase", tokenizer))
        return cls(processor, engine, serve=serve)

    @classmethod
    def from_endpoint(cls, endpoint: str, *, token: str | None = None):
        """Create a client for an already running inference endpoint.

        Requests are encoded and evaluated on the server. Evaluation and
        optimization use this client through the same query methods as local
        models. Exiting this process leaves the deployment running; stop()
        explicitly requests shutdown for every client. Cached authentication tokens
        are retained because acknowledgement does not confirm compute termination.

        Args:
            endpoint: HTTPS address returned by a provider's endpoint decorator.
            token: Endpoint authentication token. If omitted, use this endpoint's token
                from ~/.social-jev/endpoints/ on the current machine.

        Returns:
            SocialJev: Client supporting query(), aquery(), evaluate(), and optimize().
        """
        from .integrations.core import RemoteInferenceClient  # noqa: PLC0415
        from .integrations.utils import load_authentication_token  # noqa: PLC0415

        return cls(
            None,
            RemoteInferenceClient(
                endpoint, token if token is not None else load_authentication_token(endpoint)
            ),
        )

    @property
    def endpoint(self) -> str | None:
        """The remote server's HTTPS address, or None for a local model."""
        return getattr(self.engine, "endpoint", None)

    def query(self, requests: Request | list[Request]) -> list[list[QueryResult]]:
        """Submit requests synchronously; results follow request order, then query order."""
        if self.local_processor is None:
            return self.engine.query(requests)
        encoded = self.processor.encode(requests)
        scores = self.engine.process(encoded.inputs)
        return self.processor.decode(scores, encoded)

    async def aquery(self, requests: Request | list[Request]) -> list[list[QueryResult]]:
        """Submit requests asynchronously with vLLM or a remote inference endpoint."""
        if self.local_processor is None:
            return await self.engine.aquery(requests)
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
        """Release a local model, or request remote deployment shutdown for all clients."""
        self.engine.stop()

    @staticmethod
    def train(  # noqa: PLR0913 -- public training inputs and output destinations.
        *,
        model: str | Path | SocialJevSpec,
        revision: str | None = None,
        trust_remote_code: bool = False,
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

        For multiple GPUs locally, launch the calling script with `torchrun`.
        Inside a compute-provider decorator, training launches its own GPU processes.
        Each process participates in training; only the main process writes
        the final Hugging Face export.

        Args:
            model: Hugging Face repository name, or a Path to a local Hugging
                Face model or DCP training checkpoint. Supply a SocialJevSpec
                to start with a new decision head on pretrained HF weights.
            trust_remote_code: Allow the saved decision head in config.json to run
                after reviewing its definition. A replacement skips the saved head.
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
            "model": model,
            "trust_remote_code": trust_remote_code,
            "revision": revision,
            "trainset": trainset,
            "valset": valset,
            "evals": evals,
            "run_dir": run_dir,
        }
        if os.environ.get("SOCIAL_JEV_REMOTE_JOB") == "1" and "LOCAL_RANK" not in os.environ:
            import cloudpickle  # noqa: PLC0415 -- optional remote runtime.

            from .integrations.training import run_training_with_torchrun  # noqa: PLC0415

            run_training_with_torchrun(cloudpickle.dumps((inputs, final_save_to)))
            return

        from .training.trainer import Trainer  # noqa: PLC0415 -- optional training runtime.

        Trainer(**inputs).run(final_save_to=final_save_to)
