"""Model definition and public classification API."""

from __future__ import annotations

import inspect
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, ClassVar, Literal, cast, overload

import torch
from torch import nn
from transformers import (
    AutoConfig,
    AutoTokenizer,
    PretrainedConfig,
    PreTrainedModel,
)
from transformers import (
    Qwen3Config as BackboneConfig,
)
from transformers import (
    Qwen3Model as Backbone,
)

from .attention import AttentionMask
from .data import (
    InferenceBatch,
    Processor,
    TrainingBatch,
    is_valid_dataset,
)
from .engine import InferenceEngine
from .evaluation import evaluate
from .exceptions import ConfigurationError
from .types import OptimizationResult, Request

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine, Iterable, Iterator

    from transformers import PreTrainedTokenizerBase

    from .data import Sample
    from .evaluation import OnlineEval
    from .training import TrainConfig
    from .types import EvaluationResult, Metrics, Query, QueryResult


# --- Distributed checkpoint loading ------------------------------------------


def is_dcp_checkpoint(source: str | Path) -> bool:
    """Check for the metadata file that identifies a local distributed checkpoint."""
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


# --- Decision heads ----------------------------------------------------------


class DecisionHead(nn.Module):
    """The default linear layer that maps each option's hidden state to a score."""

    @dataclass(frozen=True, kw_only=True)
    class Spec:
        """The class name and source code of a custom decision head."""

        class_name: str
        """Name of the class to retrieve after executing the saved source."""
        source: str
        """Python source of the custom head class stored with the checkpoint."""

        @classmethod
        def from_class(cls, head_class: type[nn.Module]) -> DecisionHead.Spec:
            """Read the source code of a custom decision head."""
            if not isinstance(head_class, type) or not issubclass(head_class, nn.Module):
                message = "Pass a torch.nn.Module class as decision_head."
                raise ConfigurationError(message)
            try:
                source = inspect.getsource(head_class)
            except (OSError, TypeError) as error:
                message = "Define the decision head in a Python file so its source can be saved."
                raise ConfigurationError(message) from error
            return cls(class_name=head_class.__name__, source=dedent(source))

        def load_class(self) -> type[nn.Module]:
            """Recreate the head class by executing its saved Python source."""
            namespace: dict = {
                "__name__": "social_jev_decision_head",
                "torch": torch,
                "nn": nn,
                "F": nn.functional,
            }
            exec(self.source, namespace)  # noqa: S102 -- caller supplied the class or trusted the checkpoint.
            return namespace[self.class_name]

    @dataclass(frozen=True, kw_only=True)
    class Config:
        """The backbone output width and optional custom head spec."""

        input_dim: int
        """Number of features in the backbone's hidden state for one option."""
        spec: DecisionHead.Spec | None = None
        """Saved custom head definition, or None to use the linear head."""

        def load_saved_class(self, *, trust_remote_code: bool) -> type[nn.Module] | None:
            """Load a custom head from a trusted checkpoint, or return None for the linear head."""
            if self.spec is None:
                return None
            if trust_remote_code is not True:
                message = "Review the decision head and set trust_remote_code=True to load it."
                raise ConfigurationError(message)
            return self.spec.load_class()

    @classmethod
    def from_config(
        cls,
        config: DecisionHead.Config,
        *,
        head_class: type[nn.Module] | None = None,
    ) -> nn.Module:
        """Create the default linear head or the custom head specified by the model."""
        if config.spec is None:
            return cls(config)
        if head_class is None:
            message = "Use from_pretrained() to load the custom decision head from this checkpoint."
            raise ConfigurationError(message)
        head = head_class(config.input_dim)
        cls.validate(head, config.input_dim)
        return head

    @staticmethod
    @torch.no_grad()
    def validate(head: nn.Module, input_dim: int) -> None:
        """Check that the head returns one score per option and saves all its buffers."""
        if dict(head.named_buffers()).keys() - head.state_dict().keys():
            message = "Register all decision head buffers with persistent=True."
            raise ConfigurationError(message)
        reference = next(head.parameters(), torch.empty(0))
        training = head.training
        head.eval()
        for count in (1, 2):
            scores = head(reference.new_zeros((count, input_dim)))
            if (
                not isinstance(scores, torch.Tensor)
                or not scores.is_floating_point()
                or scores.shape != (count,)
            ):
                message = "The decision head must return a floating tensor of shape (num_options,)."
                raise ConfigurationError(message)
        head.train(training)

    def __init__(self, config: DecisionHead.Config):
        super().__init__()
        # this could be a plain Linear, but initial checkpoints also supported multi-layer
        # MLPs; removing Sequential would require translating their saved parameter names
        self.network = nn.Sequential(nn.Linear(config.input_dim, 1))

    def forward(self, hidden_states):
        """Project each option's final hidden state to a single logit."""
        return self.network(hidden_states).squeeze(-1)


# --- Model architecture ------------------------------------------------------


class SocialJevSpec:
    """A pretrained backbone and the decision head to train on its outputs.

    Args:
        backbone: Hugging Face repository ID or Path to a local checkpoint.
        decision_head: A torch.nn.Module class defined in a Python file.
            Omit it to keep the checkpoint's head. The constructor receives
            the backbone's hidden size. Given hidden states of shape
            (num_options, hidden_size), return a floating tensor of shape
            (num_options,). Score each row independently of its neighbors.
            The checkpoint stores the class source with torch, nn and F
            available when the class is loaded.

    Raises:
        ConfigurationError: The head is not a module class or its source
            cannot be read.

    Examples:
        Define the head in a Python file and pass the spec as model to train().

        >>> from torch import nn
        >>> from social_jev import SocialJevSpec
        >>> class TopicHead(nn.Module):
        ...     def __init__(self, hidden_size):
        ...         super().__init__()
        ...         self.score = nn.Linear(hidden_size, 1)
        ...
        ...     def forward(self, hidden_states):
        ...         return self.score(hidden_states).squeeze(-1)
        >>> spec = SocialJevSpec(  # doctest: +SKIP
        ...     "social-jev/social-jev-0.6B-preview", decision_head=TopicHead
        ... )
    """

    def __init__(self, backbone: str | Path, decision_head: type[nn.Module] | None = None):
        self.backbone = backbone
        self.decision_head = (
            DecisionHead.Spec.from_class(decision_head) if decision_head is not None else None
        )


class SocialJevModel(PreTrainedModel):
    """A Qwen3 backbone with a decision head that scores the final token of each option."""

    class Config(PretrainedConfig):
        """The checkpoint settings for the backbone and its decision head."""

        model_type = "social_jev"
        """Model type used to load SocialJev checkpoints with AutoConfig."""
        sub_configs: ClassVar = {"backbone_config": BackboneConfig}
        """Configuration types used by the nested backbone."""

        def __init__(self, backbone_config=None, **kwargs):
            """Load the nested backbone configuration without flattening."""
            # HF constructs an empty config when comparing saved settings with defaults
            self.backbone_config = BackboneConfig(**(backbone_config or {}))
            super().__init__(**kwargs)
            self.tie_word_embeddings = False
            self.backbone_config.tie_word_embeddings = False

        def get_text_config(self, decoder=None, encoder=None):
            """Return the backbone settings used by Transformers and vLLM."""
            del decoder, encoder
            return self.backbone_config

        @property
        def decision_head_config(self) -> DecisionHead.Config:
            """The saved head specification with its input width taken from the backbone."""
            saved_head = getattr(self, "decision_head", None)
            if saved_head is None or saved_head["type"] == "linear":
                spec = None
            elif saved_head["type"] == "custom":
                spec = DecisionHead.Spec(
                    class_name=saved_head["class_name"], source=saved_head["source"]
                )
            else:
                message = f"Unknown decision head type: {saved_head['type']}."
                raise ConfigurationError(message)
            return DecisionHead.Config(input_dim=self.backbone_config.hidden_size, spec=spec)

        def replace_decision_head(self, spec: DecisionHead.Spec) -> None:
            """Use the supplied class in place of the checkpoint's decision head."""
            self.decision_head = {"type": "custom", **asdict(spec)}
            # preview checkpoints point AutoModel to a model that only supports a linear head
            self.__dict__.pop("auto_map", None)

    config_class = Config
    """Configuration class for checkpoints with a linear or custom decision head."""
    base_model_prefix = "backbone"
    """Checkpoint prefix for backbone parameters."""
    _supports_sdpa = True
    """Enable the backbone's scaled dot-product attention implementation."""

    def __init__(
        self,
        config: SocialJevModel.Config,
        *,
        decision_head_class: type[nn.Module] | None = None,
    ):
        super().__init__(config)
        self.tokenizer: PreTrainedTokenizerBase | None = None
        self.backbone = Backbone(config.backbone_config)
        self.decision_head = DecisionHead.from_config(
            config.decision_head_config,
            head_class=decision_head_class,
        )
        self.post_init()

    @classmethod
    def from_pretrained(cls, model: str | Path, **kwargs):
        """Load a model from the Hugging Face Hub or a local checkpoint."""
        source = model.expanduser().resolve() if isinstance(model, Path) else model
        hub_kwargs = {
            key: kwargs[key]
            for key in ("revision", "token", "cache_dir", "local_files_only", "subfolder")
            if key in kwargs
        }
        config = kwargs.pop("config", None)
        if config is None:
            config = cls.config_class.from_pretrained(source, **hub_kwargs)
        head_class = config.decision_head_config.load_saved_class(
            trust_remote_code=kwargs.pop("trust_remote_code", False)
        )
        weights_path = source
        if is_dcp_checkpoint(source):
            assert isinstance(source, Path)
            # distributed checkpoints also contain optimizer state, so request only model tensors
            with torch.device("meta"):
                model_without_weights = cls(config, decision_head_class=head_class)
            weight_names = tuple(model_without_weights.state_dict())
            del model_without_weights
            kwargs["state_dict"] = load_dcp_weights(source, weight_names)
            kwargs.setdefault("dtype", "auto")
            weights_path = None
        model = super().from_pretrained(
            weights_path, config=config, decision_head_class=head_class, **kwargs
        )
        model.tokenizer = AutoTokenizer.from_pretrained(source, **hub_kwargs)
        return model

    def save_pretrained(self, save_directory, **kwargs):
        """Save weights and configuration with the attached tokenizer and template."""
        super().save_pretrained(save_directory, **kwargs)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(save_directory)

    def forward(self, batch: InferenceBatch | TrainingBatch):
        """Score the final token of every option in one forward pass.

        Training rows contain one score per option, with padding set to negative
        infinity. Transformers inference returns a single score per prompt.
        """
        input_ids = batch.input_ids
        if isinstance(batch, TrainingBatch):
            attention_mask = {"full_attention": AttentionMask(batch).value}
            position_ids = batch.position_ids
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
        rows, positions = option_positions.unbind(dim=-1)
        scores = self.decision_head(hidden[rows, positions])
        return scores[option_indices.clamp(min=0)].masked_fill(option_indices < 0, -torch.inf)


AutoConfig.register(SocialJevModel.Config.model_type, SocialJevModel.Config)


# --- Training and inference with SocialJev -----------------------------------


async def collect_results(results: AsyncIterator[list[QueryResult]]) -> list[list[QueryResult]]:
    """Collect the ordered answer stream for a non-streaming aquery() call."""
    return [result async for result in results]


class SocialJev:
    """A local model or remote client that answers questions about documents.

    Load a checkpoint with from_pretrained() or connect to an existing
    deployment with from_endpoint(). Both support query() and aquery().
    Use evaluate() to score a dataset and optimize() to improve a question.
    The train() method loads its own model.

    Attributes:
        processor: The local model's tokenizer and result decoder.
        endpoint: The remote server's address, or None for a local model.

    Examples:
        Classify one document with a local checkpoint.

        >>> from social_jev import Query, Request, SocialJev
        >>> topic = Query("Which policy area?", ["Transport", "Education"])
        >>> request = Request(state="The bus network expanded.", queries=[topic])
        >>> model = SocialJev.from_pretrained(  # doctest: +SKIP
        ...     "social-jev/social-jev-0.6B-preview"
        ... )
        >>> try:  # doctest: +SKIP
        ...     print(model.query(request)[0][0].choice)
        ... finally:
        ...     model.stop()
    """

    def __init__(self, processor: Processor | None, engine):
        """Attach a processor for local inference. Remote servers supply their own."""
        self.local_processor = processor
        self.engine = engine

    @property
    def processor(self) -> Processor:
        """The processor that converts local requests to prompts and scores to answers.

        Raises:
            AttributeError: The model is remote and processes requests on the server.

        Examples:
            >>> encoded = model.processor.encode(request)  # doctest: +SKIP
        """
        if self.local_processor is None:
            message = "Remote clients process requests on the server."
            raise AttributeError(message)
        return self.local_processor

    # --- Model loading and shutdown ------------------------------------------

    @classmethod
    def from_pretrained(  # noqa: C901 -- resolve the model and backend together.
        cls,
        model,
        *,
        backend=None,
        serve=False,
        splitting_strategy=None,
        attention_backend="auto",
        **kwargs,
    ):
        """Load a SocialJev checkpoint for local inference.

        Both Transformers and vLLM support query() and aquery(), with or without
        streaming. Transformers runs one forward pass at a time. Use vLLM to
        schedule many prompts concurrently.

        Args:
            model: A Hugging Face repository ID or a Path to a local checkpoint.
            backend: Inference engine to use. Defaults to "transformers".
                Choose "vllm" to use the optional vLLM backend.
            serve: Start a local vLLM HTTP server. Requires backend="vllm".
            splitting_strategy: With "state", one prompt contains the document
                and all its questions and options. With "option", each option
                gets its own prompt. vLLM defaults to "state". Transformers
                supports only "option".
            attention_backend: With vLLM, "auto" selects the first supported
                backend among "fa4", "fa3" and "flex". Leave this at "auto"
                for Transformers.
            **kwargs: Backend-specific settings, such as batch_size for
                Transformers or max_model_len for vLLM. A saved custom head
                requires trust_remote_code=True. Review its Python code first.

        Returns:
            A model ready to classify documents.

        Raises:
            ConfigurationError: The requested backend and settings are incompatible.
            DeploymentError: The managed vLLM server exits during startup.

        Examples:
            Load a model with Transformers and classify one document.

            >>> from social_jev import Query, Request, SocialJev
            >>> topic = Query("Which policy area?", ["Transport", "Education"])
            >>> request = Request(state="The city added two bus routes.", queries=[topic])
            >>> model = SocialJev.from_pretrained(  # doctest: +SKIP
            ...     "social-jev/social-jev-0.6B-preview"
            ... )
            >>> try:  # doctest: +SKIP
            ...     print(model.query(request)[0][0].choice)
            ... finally:
            ...     model.stop()

            Start a local vLLM server on two GPUs.

            >>> model = SocialJev.from_pretrained(  # doctest: +SKIP
            ...     "social-jev/social-jev-0.6B-preview",
            ...     backend="vllm", serve=True, tensor_parallel_size=2,
            ... )
        """
        backend = "transformers" if backend is None else backend
        if backend not in {"transformers", "vllm"} or (serve and backend != "vllm"):
            message = "Choose transformers offline, vllm offline, or vllm with serve=True"
            raise ConfigurationError(message)
        default_strategy = "state" if backend == "vllm" else "option"
        splitting_strategy = default_strategy if splitting_strategy is None else splitting_strategy
        if splitting_strategy not in ("option", "state"):
            message = f"Unsupported splitting_strategy {splitting_strategy!r}"
            raise ConfigurationError(message)
        if backend == "transformers" and (
            splitting_strategy != "option" or attention_backend != "auto"
        ):
            message = "Use backend='vllm' to configure vLLM splitting and attention."
            raise ConfigurationError(message)
        if backend == "vllm":
            from .vllm import engine_settings  # noqa: PLC0415

            kwargs = engine_settings(
                splitting_strategy=splitting_strategy, attention_backend=attention_backend, **kwargs
            )
            if serve:
                from .vllm.server import OnlineVLLM  # noqa: PLC0415

                engine_class = OnlineVLLM
            else:
                from .vllm.offline import OfflineVLLM  # noqa: PLC0415

                engine_class = OfflineVLLM

            inference_config = InferenceEngine.Config.from_environment(
                engine_class.submission_settings
            )
        else:
            from .transformers import TransformersEngine  # noqa: PLC0415

            batch_size = kwargs.pop("batch_size", 1)
            if type(batch_size) is not int or batch_size < 1:
                message = "batch_size must be a positive integer"
                raise ConfigurationError(message)
            inference_config = TransformersEngine.inference_config(batch_size)
        if isinstance(model, Path):
            model = model.expanduser().resolve()
        else:
            checkpoint_config = SocialJevModel.Config.from_pretrained(
                model,
                revision=kwargs.get("revision") or "main",
                token=kwargs.get("hf_token") if backend == "vllm" else kwargs.get("token"),
                local_files_only=kwargs.get("local_files_only", False),
            )
            kwargs["revision"] = getattr(checkpoint_config, "_commit_hash", None) or kwargs.get(
                "revision"
            )
        if backend == "transformers":
            engine = TransformersEngine(model, inference_config=inference_config, **kwargs)
            tokenizer = engine.tokenizer
        else:
            model = str(model)
            tokenizer = AutoTokenizer.from_pretrained(model, revision=kwargs.get("revision"))
            engine = engine_class(model, inference_config=inference_config, **kwargs)
        processor = Processor(
            cast("PreTrainedTokenizerBase", tokenizer),
            inference_config=inference_config,
            splitting_strategy=splitting_strategy,
            max_model_len=engine.max_model_len,
        )
        return cls(processor, engine)

    @classmethod
    def from_endpoint(cls, endpoint: str, *, token: str | None = None):
        """Connect to an existing SocialJev deployment.

        The server tokenizes requests and scores options. Exiting the client
        leaves the deployment running. Calling stop() requests shutdown for
        everyone using the endpoint.

        Args:
            endpoint: HTTPS address returned by a provider's endpoint decorator.
            token: Authentication token. Defaults to the token cached for this
                address in ~/.social-jev/endpoints/ on the current machine.

        Returns:
            A client with the same query, evaluation and optimization methods
            as a local model.

        Raises:
            ConfigurationError: The URL is not HTTPS or no token is available.

        Examples:
            Connect from the machine that started the deployment.

            >>> from social_jev import SocialJev
            >>> model = SocialJev.from_endpoint(endpoint)  # doctest: +SKIP
            >>> results = model.query(requests)  # doctest: +SKIP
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
        """The HTTPS address of a remote model, or None for a locally loaded model.

        Examples:
            >>> print(model.endpoint)  # doctest: +SKIP
        """
        return getattr(self.engine, "endpoint", None)

    def stop(self):
        """Release the local model or request shutdown of a remote deployment.

        For a remote model, this affects everyone using the endpoint. A successful
        request means the server accepted it. The provider may still be shutting
        down the instance.

        Examples:
            Given a local model and a request, release the model even if the query fails.

            >>> try:  # doctest: +SKIP
            ...     results = model.query(request)
            ... finally:
            ...     model.stop()
        """
        self.engine.stop()

    # --- Synchronous and asynchronous queries --------------------------------

    @overload
    def query(
        self, requests: Request | Iterable[Request], *, streaming: Literal[False] = False
    ) -> list[list[QueryResult]]: ...

    @overload
    def query(
        self, requests: Request | Iterable[Request], *, streaming: Literal[True]
    ) -> Iterator[list[QueryResult]]: ...

    def query(self, requests, *, streaming=False):
        """Classify one or more documents and return the answers in input order.

        Args:
            requests: One request or an iterable of requests. Each request pairs
                a document with the questions to ask about it.
            streaming: If True, yield one document's answers at a time in input
                order, without waiting for the entire dataset.

        Returns:
            A list of lists of QueryResult objects, even for a single request.
            For example, results[0][1] answers the second question about the
            first document. With streaming=True, the return value is an iterator
            over the inner lists.

        Raises:
            InvalidRequestError: A tokenized prompt exceeds the model's context
                limit. When streaming, this can happen during iteration.

        Examples:
            Ask two questions about one document using a loaded model.

            >>> from social_jev import Query, Request
            >>> topic = Query("Which policy area?", ["Transport", "Education"])
            >>> change = Query("Did services expand?", ["Yes", "No"])
            >>> request = Request(state="Two bus routes opened.", queries=[topic, change])
            >>> results = model.query(request)  # doctest: +SKIP
            >>> print(results[0][1].choice)  # doctest: +SKIP
        """
        if isinstance(requests, Request):
            requests = [requests]
        if self.local_processor is None:
            results = self.engine.query(requests)
        else:
            encoded = self.processor.encode(iter(requests))
            scores = self.engine.process(encoded.inputs)
            results = self.processor.decode(scores, encoded)

        return results if streaming else list(results)

    @overload
    def aquery(
        self, requests: Request | Iterable[Request], *, streaming: Literal[False] = False
    ) -> Coroutine[object, object, list[list[QueryResult]]]: ...

    @overload
    def aquery(
        self, requests: Request | Iterable[Request], *, streaming: Literal[True]
    ) -> AsyncIterator[list[QueryResult]]: ...

    def aquery(self, requests, *, streaming=False):
        """Classify documents asynchronously and preserve request order.

        Args:
            requests: One request or an iterable of requests.
            streaming: If True, return an async iterator over completed documents.

        Returns:
            A coroutine that resolves to the same nested lists as query(). With
            streaming=True, use async for directly on the returned iterator.

        Raises:
            InvalidRequestError: A tokenized prompt exceeds the model's context limit.

        Examples:
            With a loaded model, use await for all answers or async for to read
            one document at a time.

            >>> from social_jev import Query, Request
            >>> topic = Query("Which policy area?", ["Transport", "Education"])
            >>> requests = [Request(state="Two bus routes opened.", queries=[topic])]
            >>> results = await model.aquery(requests)  # doctest: +SKIP
            >>> async for answers in model.aquery(requests, streaming=True):  # doctest: +SKIP
            ...     print(answers[0].choice)
        """
        if isinstance(requests, Request):
            requests = [requests]
        if self.local_processor is None:
            results = self.engine.aquery(requests)
        else:
            encoded = self.processor.encode(iter(requests))
            scores = self.engine.aprocess(encoded.inputs)
            results = self.processor.adecode(scores, encoded)

        return results if streaming else collect_results(results)

    # --- Evaluation and query optimization -----------------------------------

    def evaluate(
        self,
        *,
        data,
        queries: Query | list[Query] | None = None,
        metrics: Metrics | None = None,
        calibration_bins: int = 10,
    ) -> EvaluationResult:
        """Compare the model's predictions with labeled answers.

        Args:
            data: Rows containing state and label. For one question, supply an
                option index or a probability vector. For multiple questions,
                supply one label per question in query order.
            queries: A question or list of questions shared by all rows. Omit
                this argument when each row supplies its own query and options.
            metrics: A scoring function, a list of functions, or a mapping from
                names to functions. By default, integer and one-hot labels use
                accuracy. Other probability distributions use Brier loss.
                Each function receives probability vectors and labels in query
                order and returns one aggregate score. To select metrics per row,
                include a list of metric names under "metrics" in every row.
            calibration_bins: Number of bins for comparing confidence with accuracy.

        Returns:
            An EvaluationResult with scores, predictions, reference labels and
            calibration measurements. Each score covers only the questions
            assigned to that metric.

        Raises:
            InvalidRequestError: A label does not match the question's options.
            ConfigurationError: Accuracy was selected for a distribution without
                a single correct option.
            ValueError: Query sources conflict, a metric name is unknown, or the
                calibration bin count is invalid.

        Examples:
            Evaluate a loaded model against a distribution of annotator votes.

            >>> from social_jev import Query
            >>> topic = Query("Which policy area?", ["Transport", "Education"])
            >>> data = [{"state": "The city added school buses.", "label": [0.8, 0.2]}]
            >>> result = model.evaluate(data=data, queries=topic)  # doctest: +SKIP
            >>> print(result.scores["brier_loss"])  # doctest: +SKIP
        """
        return evaluate(
            self, data=data, queries=queries, metrics=metrics, calibration_bins=calibration_bins
        )

    def optimize(
        self, *, query: Query, trainset, valset=None, metric=None, **kwargs
    ) -> OptimizationResult:
        """Optimize the wording of a query and its options using labeled examples.

        By default, AsyncGEPA sends examples and predictions to
        openrouter/z-ai/glm-5.3-flash. This requires OPENROUTER_API_KEY.
        Pass a Reflector as reflection_strategy to use another model.

        Args:
            query: Initial query. Revisions preserve the number of options.
            trainset: List or GEPA data loader of examples with state and label.
                An optional explanation gives the reflection model more context.
            valset: Optional held-out examples for selecting a rewrite.
            metric: Function called with one prediction vector and one label,
                each in a list. Return a pair of a one-element score list and
                optional feedback. Higher scores are better. The default uses
                accuracy for integer and one-hot labels and 1 - Brier loss / 2
                for other distributions.
            **kwargs: AsyncGEPA settings such as max_metric_calls,
                reflection_strategy, reflection_prompt_template and
                reflection_lm_kwargs. Continuous rollouts are enabled by default.

        Returns:
            An OptimizationResult with the selected query and search history.

        Raises:
            InvalidRequestError: A label does not match the options.
            TypeError: Rollout settings were supplied alongside an explicit scheduler.

        Examples:
            Optimize a query and its options using a loaded model and labeled rows.

            >>> from social_jev import Query
            >>> topic = Query("Which policy area?", ["Transport", "Education"])
            >>> best = model.optimize(  # doctest: +SKIP
            ...     query=topic, trainset=train_rows, valset=held_out_rows, max_metric_calls=50
            ... )
            >>> print(best.query.text)  # doctest: +SKIP
        """
        from async_gepa import optimize  # noqa: PLC0415

        from .optim import (  # noqa: PLC0415
            AsyncGEPAAdapter,
            GEPAAdapter,
            get_proposer_kwargs,
            get_scheduler_kwargs,
        )

        scheduler_kwargs = get_scheduler_kwargs(kwargs)
        adapter_class = (
            AsyncGEPAAdapter if scheduler_kwargs["scheduler"] is not None else GEPAAdapter
        )
        adapter = adapter_class(self, query, metric)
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
            query=adapter.candidate_to_query(result.candidates[result.best_idx]),
            result=result,
        )

    # --- Training and export -------------------------------------------------

    @staticmethod
    def train(  # noqa: PLR0913 -- public training inputs and output destinations.
        *,
        model: str | Path | SocialJevSpec,
        revision: str | None = None,
        trust_remote_code: bool = False,
        trainset: Iterable[Sample] | Callable[[], Iterable[Sample]],
        valset: Iterable[Sample] | Callable[[], Iterable[Sample]] | None = None,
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
        Only the main process writes the final Hugging Face export.

        Args:
            model: Hugging Face repository name, or a Path to a local Hugging
                Face model or DCP training checkpoint. Pass a SocialJevSpec to
                train a new decision head on a pretrained backbone.
            revision: Repository revision to load. Applies to Hugging Face
                repositories.
            trust_remote_code: Allow the saved head's Python code to run. Supplying
                a replacement head skips the saved class.
            trainset: A re-iterable collection of labeled samples or a callable
                returning a fresh iterable for each epoch. For remote training,
                load large datasets inside the callable to avoid transferring
                them to the remote machine.
            valset: Optional validation samples in the same format as trainset.
            evals: Optional named benchmarks evaluated using the current model
                weights. Each name identifies its results in the logs.
            config: Training settings, including learning rates, batch sizes,
                checkpoint frequency and validation/evaluation intervals.
            run_dir: Directory for logs and resumable checkpoints. Defaults
                to `artifacts/train-<date>--<time>` when omitted or None.
            final_save_to: Optional destination for the final BF16 model.
                A Path saves locally. A string uploads to a Hugging Face
                repository and requests private visibility at creation.
                None skips this export. Resumable checkpoints are still
                saved in run_dir.

        Raises:
            RuntimeError: No CUDA device is available for training.
            ConfigurationError: A saved head needs permission to run, or a new
                head was supplied when resuming a training checkpoint.

        Examples:
            Train the decision head for 100 updates. Supply a function that
            returns a fresh iterable of labeled samples for each pass.

            >>> from pathlib import Path
            >>> from social_jev import SocialJev
            >>> from social_jev.training import TrainConfig
            >>> SocialJev.train(  # doctest: +SKIP
            ...     model="social-jev/social-jev-0.6B-preview",
            ...     trainset=load_samples,
            ...     config=TrainConfig(steps=100),
            ...     final_save_to=Path("topic-model"),
            ... )
        """
        for name, data in (("trainset", trainset), ("valset", valset)):
            if name == "valset" and data is None:
                continue
            if not is_valid_dataset(data):
                message = (
                    f"{name} expects a re-iterable dataset (e.g. list[Sample]) "
                    f"or a dataset factory, got {type(data).__name__}."
                )
                raise ConfigurationError(message)

        inputs = {
            "config": config,
            "model": model,
            "revision": revision,
            "trust_remote_code": trust_remote_code,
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
