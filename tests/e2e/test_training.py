"""Exercise training orchestration on CPU when the TorchTitan runtime is installed."""

import json
import logging
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch
from torch.distributed import checkpoint as dcp

from social_jev import SocialJev, SocialJevSpec
from social_jev.data import Sample, SampleStep, TokenizedSample, packed_batches
from social_jev.evaluation import OnlineEval
from social_jev.exceptions import ConfigurationError

pytest.importorskip("torchtitan")
pytest.importorskip("triton")

from social_jev.training import BrierLoss, CrossEntropy, FocalLoss, TrainConfig
from social_jev.training.evaluation import ValAndEvalOrchestrator
from social_jev.training.logging import Logger
from social_jev.training.titan import (
    TitanLoader,
    TitanModel,
    TitanTrainer,
    clip_gradients,
)
from social_jev.training.trainer import Trainer


class ScoringModel(torch.nn.Module):
    """Score option positions to exercise training orchestration without attention kernels."""

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(1, 1)
        torch.nn.init.constant_(self.head.weight, 0.1)
        torch.nn.init.zeros_(self.head.bias)

    @property
    def device(self):
        return self.head.weight.device

    def forward(self, batch):
        positions = batch.option_positions[:, 1:].float()
        scores = self.head(positions).squeeze(-1)
        return scores[batch.option_indices.clamp(min=0)].masked_fill(~batch.option_mask, -torch.inf)


def source():
    yield Sample(
        [
            {"role": "state", "content": "S"},
            {"role": "query", "content": "Q"},
            {"role": "option", "content": "A"},
            {"role": "option", "content": "B"},
        ],
        labels=[[0.25, 0.75]],
        metadata={"language": "en"},
    )


@pytest.mark.parametrize("interval", [None, 2])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                reason="requires a CUDA GPU with BF16 support",
            ),
        ),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_validation_schedule_and_custom_loss(checkpoint, interval, device, dtype):
    model = SocialJev.from_pretrained(checkpoint)
    if device == "cuda":
        wrapped = TitanModel(TitanModel.Config(checkpoint=str(checkpoint), train_backbone=True))
        wrapped.load_state_dict(model.engine.model.state_dict())
    else:
        wrapped = ScoringModel()
    wrapped.to(device)
    forward_dtypes = []
    wrapped.register_forward_hook(
        lambda _model, _inputs, output: forward_dtypes.append(output.dtype)
    )
    loss_fn = Mock(wraps=BrierLoss())
    metrics = Mock()
    validator = ValAndEvalOrchestrator.Config(
        enable=True,
        valset=source,
        loss_function=loss_fn,
        val_steps=interval,
        total_steps=5,
        compute_dtype=dtype,
    ).build(
        seq_len=64,
        local_batch_size=2,
        loss_fn=torch.nn.CrossEntropyLoss(),
        dp_world_size=1,
        dp_rank=0,
        tokenizer=SimpleNamespace(tokenizer=model.processor.tokenizer),
        parallel_dims=SimpleNamespace(dp_enabled=False),
        metrics_processor=metrics,
    )
    assert validator.should_validate(0)
    validator.validate([wrapped], 0)
    scheduled = [step for step in range(6) if validator.should_validate(step)]
    assert scheduled == ([5] if interval is None else [2, 4, 5])
    assert loss_fn.call_count == 1
    assert forward_dtypes == [dtype if device == "cuda" else torch.float32]
    assert loss_fn.call_args.args[0].dtype == torch.float32
    assert all(parameter.dtype == torch.float32 for parameter in wrapped.parameters())
    assert wrapped.training
    logged, step, extras = metrics.log_validation.call_args.args
    assert step == 0
    assert extras["validation_metrics/language/en/loss"] == pytest.approx(logged)
    assert 0 <= logged <= 2
    assert all(parameter.grad is None for parameter in wrapped.parameters())
    model.stop()


def test_gradient_metrics():
    model = torch.nn.Module()
    model.decision_head = torch.nn.Linear(2, 1, bias=False)
    model.backbone = torch.nn.Linear(1, 1)
    model.decision_head.weight.grad = torch.tensor([[3.0, 4.0]])
    model.backbone.weight.grad = torch.tensor([[12.0]])
    # The unused bias has no gradient and does not enter the RMS denominator.

    norm, metrics = clip_gradients(model, 1.0, log_metrics=True)

    assert norm.item() == pytest.approx(13.0)
    assert metrics == pytest.approx(
        {
            "grad_norm/head": 5.0,
            "grad_rms/head": 5.0 / 2**0.5,
            "grad_norm/backbone": 12.0,
            "grad_rms/backbone": 12.0,
        }
    )
    torch.testing.assert_close(model.decision_head.weight.grad, torch.tensor([[3.0, 4.0]]) / 13)
    torch.testing.assert_close(model.backbone.weight.grad, torch.tensor([[12.0]]) / 13)


@pytest.mark.parametrize("active", ["head", "backbone"])
def test_frozen_gradient_metrics(active):
    model = torch.nn.Module()
    model.decision_head = torch.nn.Linear(1, 1, bias=False).requires_grad_(active == "head")
    model.backbone = torch.nn.Linear(1, 1, bias=False).requires_grad_(active == "backbone")
    trainable = model.decision_head if active == "head" else model.backbone
    trainable.weight.grad = torch.tensor([[2.0]])

    norm, metrics = clip_gradients(model, 1.0, log_metrics=True)

    assert norm.item() == pytest.approx(2.0)
    assert metrics == {f"grad_norm/{active}": 2.0, f"grad_rms/{active}": 2.0}


@pytest.mark.parametrize("loss_fn", [CrossEntropy(), FocalLoss(), BrierLoss()])
def test_accumulated_update_matches_mean_query_loss(checkpoint, loss_fn):
    loaded = SocialJev.from_pretrained(checkpoint)
    model = ScoringModel()
    reference = deepcopy(model)
    batches = packed_batches(
        SampleStep(source, 0, 1, infinite=False),
        loaded.processor.tokenizer,
        seq_len=64,
        local_batch_size=1,
    )
    batch = batches.next()
    assert batch is not None
    assert batch.labels is not None
    repeated = deepcopy(batch)
    repeated.labels = 1 - batch.labels
    inputs = [({"batch": item}, item.labels) for item in (batch, repeated, repeated)]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    expected_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    # exercise the actual update without initializing CUDA or distributed startup
    scheduler = Mock()
    trainer = cast(
        "TitanTrainer",
        SimpleNamespace(
            config=SimpleNamespace(training=SimpleNamespace(max_norm=100.0)),
            loss=loss_fn,
            model_parts=[model],
            device=torch.device("cpu"),
            compute_dtype=torch.bfloat16,
            gradient_accumulation_steps=len(inputs),
            parallel_dims=SimpleNamespace(dp_enabled=False),
            optimizers=optimizer,
            lr_schedulers=scheduler,
            metrics_processor=SimpleNamespace(
                should_log=lambda _step: False, ntokens_since_last_log=0
            ),
            train_context=nullcontext,
            step=1,
            ntokens_seen=0,
        ),
    )
    TitanTrainer.train_step(trainer, iter(inputs))

    expected = torch.cat(
        [
            loss_fn(reference(item), item.labels, item.option_indices >= 0)
            for item in (batch, repeated, repeated)
        ]
    ).mean()
    expected.backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 100.0)
    expected_optimizer.step()
    for actual, expected_parameter in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual, expected_parameter)
    scheduler.step.assert_called_once()
    loaded.stop()


def test_run_validates_before_training_and_once_at_end(checkpoint, monkeypatch):
    events = []
    model = torch.nn.Linear(1, 1)
    validator = SimpleNamespace(last_step=None)

    def validate(model_parts, step):
        assert model_parts == [model]
        events.append(("validate", step))
        validator.last_step = step

    def restore():
        trainer.step = 2
        events.append(("load", 2))

    def train():
        events.append(("train", trainer.step))
        trainer.step = 3
        validator.validate([model], 3)

    validator.validate = validate
    validator.should_validate = lambda step: validator.last_step != step
    trainer = SimpleNamespace(
        step=0,
        config=SimpleNamespace(dump_folder="run", validator=SimpleNamespace(is_enabled=True)),
        checkpointer=SimpleNamespace(load=restore),
        validator=validator,
        train=train,
        model_parts=[model],
        tokenizer=SimpleNamespace(tokenizer=None),
        close=lambda: events.append(("close", 3)),
    )
    build_trainer = Mock(return_value=trainer)
    monkeypatch.setattr(TitanTrainer, "from_checkpoint", build_trainer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    trained = SocialJev.train(
        model=checkpoint,
        revision=None,
        trainset=source,
        valset=source,
        evals={"benchmark": OnlineEval(data=[])},
        config=TrainConfig(steps=3),
        run_dir=None,
        final_save_to=None,
    )
    assert events == [("load", 2), ("validate", 2), ("train", 2), ("validate", 3), ("close", 3)]
    assert trained is None
    assert "benchmark" in build_trainer.call_args.kwargs["evals"]


@pytest.mark.parametrize(("shards", "replicas"), [(1, 4), (2, 2), (4, 1)])
def test_training_configures_replication_and_checkpoints(tmp_path, monkeypatch, shards, replicas):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setattr(TitanTrainer.Config, "build", lambda self: self)
    config = TitanTrainer.from_checkpoint(
        tmp_path,
        TrainConfig(steps=100, data_parallel_shard_degree=shards, checkpoint_steps=25),
        source,
        None,
        {},
        tmp_path / "run",
    )
    assert config.parallelism.data_parallel_replicate_degree == replicas
    assert config.parallelism.data_parallel_shard_degree == shards
    assert config.training.max_norm == 1.0
    assert config.optimizer.param_groups[0].optimizer_kwargs == {
        "lr": 1e-3,
        "weight_decay": 0.1,
        "betas": (0.9, 0.95),
        "eps": 1e-8,
    }
    assert config.metrics.log_freq == 1
    assert config.validator.val_steps == 10
    assert config.checkpoint.enable
    assert config.checkpoint.interval == 25
    assert not config.checkpoint.last_save_model_only
    assert config.training.dtype == "float32"
    assert config.training.mixed_precision_param == "bfloat16"
    assert config.training.mixed_precision_reduce == "float32"
    assert config.model_spec.parallelize_fn.keywords["compute_dtype"] == torch.bfloat16


def test_default_run_directory_keeps_checkpointing_enabled(monkeypatch):
    monkeypatch.setattr(TitanTrainer.Config, "build", lambda self: self)
    trainer = Trainer(TrainConfig(steps=3, checkpoint_steps=1), model="org/model", trainset=source)
    config = TitanTrainer.from_checkpoint(
        Path("checkpoint").resolve(),
        trainer.config,
        source,
        None,
        trainer.evals,
        trainer.run_dir,
    )
    assert config.run_dir == "artifacts/train-%Y-%m-%d--%H-%M"
    assert config.checkpoint.enable
    assert config.checkpoint.interval == 1


def test_training_export_roundtrip_preserves_weights_and_tokenizer(
    checkpoint, tmp_path, monkeypatch
):
    loaded = SocialJev.from_pretrained(checkpoint)
    model = TitanModel(TitanModel.Config(checkpoint=str(checkpoint), train_backbone=True))
    model.load_state_dict(loaded.engine.model.state_dict())
    # represent an update before exporting
    with torch.no_grad():
        model.decision_head.network[0].weight.add_(0.25)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    exported = model.to_hf(loaded.processor.tokenizer)
    assert exported is not None
    assert not exported.training
    assert all(parameter.dtype == torch.bfloat16 for parameter in exported.parameters())
    assert all(parameter.device.type == "cpu" for parameter in exported.parameters())
    destination = tmp_path / "export"
    exported.save_pretrained(destination, max_shard_size="5GB")
    restored = SocialJev.from_pretrained(destination, dtype="auto")
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(
            restored.engine.model.state_dict()[name], parameter.to(torch.bfloat16)
        )
    assert restored.processor.tokenizer.chat_template == loaded.processor.tokenizer.chat_template
    assert restored.processor.tokenizer.get_vocab() == loaded.processor.tokenizer.get_vocab()
    assert model.backbone.config._attn_implementation == "flex_attention"
    loaded.stop()
    restored.stop()


@pytest.mark.parametrize("destination", ["local", "hub", "none", "other-rank", "failure"])
def test_training_saves_requested_destination_and_cleans_up(tmp_path, monkeypatch, destination):
    exported = Mock()
    model = Mock()
    model.to_hf.return_value = None if destination == "other-rank" else exported
    trainer = SimpleNamespace(
        step=0,
        config=SimpleNamespace(dump_folder="run", validator=SimpleNamespace(is_enabled=False)),
        checkpointer=SimpleNamespace(load=Mock()),
        train=Mock(),
        model_parts=[model],
        tokenizer=SimpleNamespace(tokenizer=object()),
        close=Mock(),
    )
    monkeypatch.setattr(TitanTrainer, "from_checkpoint", lambda *_args, **_kwargs: trainer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    save = tmp_path / "export" if destination == "local" else "org/model"
    if destination == "none":
        save = None
    if destination == "failure":
        exported.push_to_hub.side_effect = RuntimeError("upload failed")
    context = (
        pytest.raises(RuntimeError, match="upload failed")
        if destination == "failure"
        else nullcontext()
    )
    with context:
        result = SocialJev.train(
            model=tmp_path,
            revision=None,
            trainset=source,
            valset=None,
            config=TrainConfig(steps=1),
            run_dir=None,
            final_save_to=save,
        )
        assert result is None
    trainer.close.assert_called_once()
    if destination == "local":
        exported.save_pretrained.assert_called_once_with(save, max_shard_size="5GB")
        exported.push_to_hub.assert_not_called()
    elif destination in {"hub", "failure"}:
        exported.push_to_hub.assert_called_once_with(save, private=True, max_shard_size="5GB")
        exported.save_pretrained.assert_not_called()
    else:
        exported.save_pretrained.assert_not_called()
        exported.push_to_hub.assert_not_called()
    if destination == "none":
        model.to_hf.assert_not_called()


class ReplacementHead(torch.nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.projection = torch.nn.Linear(hidden_size, 1)
        torch.nn.init.constant_(self.projection.weight, 0.125)
        torch.nn.init.zeros_(self.projection.bias)

    def forward(self, hidden):
        return self.projection(hidden).squeeze(-1)


def test_final_checkpoint_retains_optimizer_state(checkpoint, tmp_path, monkeypatch):  # noqa: PLR0915 -- save, perturb and restore the full training state.
    from torchtitan.components.optimizer import (  # noqa: PLC0415 -- optional runtime.
        LRSchedulersContainer,
        OptimizersContainer,
        ParamGroupConfig,
    )

    monkeypatch.setattr(TitanTrainer.Config, "build", lambda self: self)
    config = TitanTrainer.from_checkpoint(
        tmp_path, TrainConfig(steps=2, checkpoint_steps=2), source, None, {}, tmp_path / "run"
    )
    torch.distributed.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1
    )
    manager = None
    try:
        loaded = SocialJev.from_pretrained(checkpoint)
        model = TitanModel.Config(
            checkpoint=str(checkpoint),
            train_backbone=False,
            decision_head=SocialJevSpec(checkpoint, decision_head=ReplacementHead).decision_head,
        ).build()
        weight = model.decision_head.projection.weight
        loader = TitanLoader(
            TitanLoader.Config(trainset=source),
            dp_rank=0,
            dp_world_size=1,
            tokenizer=SimpleNamespace(tokenizer=loaded.processor.tokenizer),
            seq_len=64,
            local_batch_size=1,
        )
        loader.consumed = 2
        state = {"step": 2}
        optimizers = OptimizersContainer.Config(
            param_groups=[
                ParamGroupConfig(
                    pattern=".*", optimizer_name="AdamW", optimizer_kwargs={"lr": 0.01}
                )
            ],
            implementation="for-loop",
        ).build(model_parts=[model])
        schedulers = LRSchedulersContainer(optimizers, lambda step: 1 - step / 4)
        model.decision_head(torch.ones(1, 128)).sum().backward()
        optimizers.step()
        schedulers.step()
        expected = weight.detach().clone()
        optimizer = optimizers.optimizers[0]
        expected_state = deepcopy(optimizer.state[weight])
        expected_lr = optimizer.param_groups[0]["lr"]
        expected_scheduler = schedulers.state_dict()
        manager = config.checkpoint.build(
            dataloader=loader,
            model_parts=[model],
            optimizers=optimizers,
            lr_schedulers=schedulers,
            states={"train_state": state},
            sd_adapter=None,
            base_folder=str(tmp_path / "run"),
        )
        manager.tokenizer = loaded.processor.tokenizer
        save = Mock(wraps=manager.dcp_save)
        monkeypatch.setattr(manager, "dcp_save", save)
        assert not manager.save(1)
        assert manager.save(2, last_step=True)
        save.assert_called_once()
        saved = tmp_path / "run" / "step-2"
        metadata = dcp.FileSystemReader(saved).read_metadata()
        assert any("exp_avg" in key for key in metadata.state_dict_metadata)
        assert any("lr_scheduler" in key for key in metadata.state_dict_metadata)
        assert "train_state.step" in metadata.state_dict_metadata
        schedulers.step()
        optimizer.param_groups[0]["lr"] = 0.123
        for value in optimizer.state[weight].values():
            value.zero_()
        with torch.no_grad():
            weight.zero_()
        loader.consumed = 99
        state["step"] = 99
        manager.close()
        manager = replace(
            config.checkpoint,
            initial_load_path=str(saved),
            initial_load_in_hf=False,
            initial_load_model_only=False,
        ).build(
            dataloader=loader,
            model_parts=[model],
            optimizers=optimizers,
            lr_schedulers=schedulers,
            states={"train_state": state},
            sd_adapter=None,
            base_folder=str(tmp_path / "run"),
        )
        # torch titan recomputes the learning rate through get_lr() on restore
        with pytest.warns(UserWarning, match="To get the last learning rate"):
            assert manager.load()
        assert not manager.load()
        assert loader.consumed == 2
        assert state["step"] == 2
        assert (saved / "config.json").is_file()
        assert (saved / "tokenizer_config.json").is_file()
        loaded.stop()
        with pytest.warns(UserWarning, match="torch.distributed"):
            restored = SocialJev.from_pretrained(saved, trust_remote_code=True)
        torch.testing.assert_close(restored.engine.model.decision_head.projection.weight, expected)
        restored.stop()
        torch.testing.assert_close(weight, expected)
        torch.testing.assert_close(optimizer.state[weight], expected_state)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(expected_lr)
        assert schedulers.state_dict() == expected_scheduler
        assert schedulers.schedulers[0].get_last_lr() == pytest.approx([expected_lr])
        manager.close()
        assert (saved / ".metadata").is_file()
    finally:
        if manager is not None:
            manager.close()
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("head", [None, ReplacementHead])
def test_training_initializes_from_hf_weights(checkpoint, tmp_path, monkeypatch, head):
    monkeypatch.setattr(TitanTrainer.Config, "build", lambda self: self)
    config = TitanTrainer.from_checkpoint(
        checkpoint,
        TrainConfig(steps=1),
        source,
        None,
        {},
        tmp_path / "run",
        decision_head=SocialJevSpec(checkpoint, decision_head=head).decision_head,
    )
    torch.distributed.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1
    )
    manager = None
    loaded = SocialJev.from_pretrained(checkpoint)
    try:
        with torch.device("meta"):
            model = config.model_spec.model.build()
        model.to_empty(device="cpu")
        model.init_weights()
        manager = config.checkpoint.build(
            dataloader=None,
            model_parts=[model],
            optimizers=None,
            lr_schedulers=None,
            states={},
            sd_adapter=None,
            base_folder=str(tmp_path / "run"),
        )
        assert manager.load()
        assert not manager.load()
        torch.testing.assert_close(
            model.backbone.state_dict(), loaded.engine.model.backbone.state_dict()
        )
        expected = loaded.engine.model.decision_head if head is None else head(128)
        torch.testing.assert_close(model.decision_head.state_dict(), expected.state_dict())
        if head is not None:
            optimizer = torch.optim.SGD(model.decision_head.parameters(), lr=0.25)
            model.decision_head(torch.ones(1, 128)).sum().backward()
            optimizer.step()
            exported = model.to_hf(loaded.processor.tokenizer)
            assert exported is not None
            exported.save_pretrained(tmp_path / "updated")
            restored = SocialJev.from_pretrained(tmp_path / "updated", trust_remote_code=True)
            actual = restored.engine.model.decision_head.projection.weight.float()
            torch.testing.assert_close(actual, torch.full_like(actual, -0.125))
            restored.stop()
    finally:
        loaded.stop()
        if manager is not None:
            manager.close()
        torch.distributed.destroy_process_group()


def run_partitioned_validation(rank, checkpoint, directory, count):
    """Compare partitioned validation with one-rank validation on identical weights."""
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=(directory / "rendezvous").as_uri(), rank=rank, world_size=2
    )
    try:
        loaded = SocialJev.from_pretrained(checkpoint)
        model = ScoringModel()
        tokenizer = loaded.processor.tokenizer
        samples = [replace(next(source()), labels=[index % 2]) for index in range(count)]
        config = ValAndEvalOrchestrator.Config(
            enable=True,
            valset=partial(iter, samples),
            loss_function=CrossEntropy(),
            val_steps=None,
            total_steps=1,
        )
        metrics = Mock()
        dimensions = SimpleNamespace(
            dp_enabled=True,
            get_mesh=lambda _name: SimpleNamespace(get_group=lambda: torch.distributed.group.WORLD),
        )
        validator = config.build(
            seq_len=len(TokenizedSample.from_sample(samples[0], tokenizer)),
            local_batch_size=1,
            loss_fn=torch.nn.CrossEntropyLoss(),
            dp_world_size=1,
            dp_rank=0,
            tokenizer=SimpleNamespace(tokenizer=tokenizer),
            parallel_dims=dimensions,
            metrics_processor=metrics,
        )
        validator.validate([model], 0)
        expected = metrics.log_validation.call_args.args[2]
        validation = validator.tasks[0]
        validation.dp_rank = rank
        validation.dp_world_size = 2
        validation.group = torch.distributed.group.WORLD
        forwards = []

        def synchronize_forward(_model, _inputs, _output):
            # a collective on every forward catches unmatched placeholder calls
            marker = torch.ones(1)
            torch.distributed.all_reduce(marker)
            forwards.append(marker.item())

        handle = model.register_forward_hook(synchronize_forward)
        validator.validate([model], 1)
        handle.remove()
        actual = metrics.log_validation.call_args.args[2]
        assert actual == pytest.approx(expected)
        assert model.training
        assert all(task.placeholder is None for task in validator.tasks)
        (directory / f"rank-{rank}.json").write_text(json.dumps(forwards))
        loaded.stop()
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("count", [1, 3])
def test_validation_partitions_samples_and_excludes_placeholders(checkpoint, tmp_path, count):
    torch.multiprocessing.spawn(
        run_partitioned_validation,
        args=(checkpoint, tmp_path, count),
        nprocs=2,
    )
    forwards = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]
    assert forwards == [[2.0] * ((count + 1) // 2)] * 2


def test_training_logs_metrics_and_plain_text(tmp_path, caplog):
    """Persist Titan output without changing terminal messages or leaking handlers."""
    downstream = Mock()
    output = Logger(tmp_path, downstream)
    try:
        logging.getLogger().warning("\x1b[31mcheckpoint saved\x1b[0m")
        output.log({"validation_metrics/loss": 0.25}, 10)
        assert json.loads((tmp_path / "metrics.jsonl").read_text()) == {
            "step": 10,
            "validation_metrics/loss": 0.25,
        }
        text = (tmp_path / "run.log").read_text()
        assert "checkpoint saved" in text
        assert "\x1b" not in text
        assert "\x1b[31m" in caplog.records[-1].getMessage()
        downstream.log.assert_called_once_with({"validation_metrics/loss": 0.25}, 10)
    finally:
        output.close()
    assert output.file_handler not in logging.getLogger().handlers
    assert output.metrics_file.closed
    downstream.close.assert_called_once()


def test_training_uses_only_the_requested_definition(checkpoint):
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    config["auto_map"] = {"AutoModel": "model.SocialJevModel"}
    config["decision_head"] = {
        "type": "custom",
        "class_name": "Old",
        "source": "raise AssertionError()",
    }
    path.write_text(json.dumps(config))
    saved = TitanModel.Config(checkpoint=str(checkpoint), train_backbone=False)
    with pytest.raises(ConfigurationError, match="trust_remote_code"):
        saved.build()
    replacement = SocialJevSpec(checkpoint, decision_head=ReplacementHead).decision_head
    fresh = replace(saved, decision_head=replacement)
    model = fresh.build()
    assert model.config.decision_head["class_name"] == "ReplacementHead"
    assert "auto_map" not in model.config.to_dict()
    assert not any(p.requires_grad for p in model.backbone.parameters())
    model.config.save_pretrained(checkpoint)
    restored = replace(saved, trust_remote_code=True).build()
    assert type(restored.decision_head).__name__ == "ReplacementHead"
    (checkpoint / ".metadata").touch()
    with pytest.raises(ConfigurationError, match="Cannot replace"):
        fresh.build()


def run_sharded_initialization(rank, checkpoint):
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor  # noqa: PLC0415

    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=(checkpoint / "rendezvous").as_uri(), rank=rank, world_size=2
    )
    try:
        mesh = torch.distributed.init_device_mesh("cpu", (2,))
        spec = SocialJevSpec(checkpoint, decision_head=RandomHead)
        with torch.device("meta"):
            model = TitanModel.Config(
                checkpoint=str(checkpoint), train_backbone=False, decision_head=spec.decision_head
            ).build()
        model.to_empty(device="cpu")
        projection = model.decision_head.projection
        projection.weight = torch.nn.Parameter(
            distribute_tensor(projection.weight.detach(), mesh, [Shard(0)])
        )
        torch.manual_seed(55 + rank)
        model.init_weights()
        torch.manual_seed(55)
        expected = RandomHead(128).projection
        assert isinstance(projection.weight, DTensor)
        torch.testing.assert_close(projection.weight.full_tensor(), expected.weight)
        torch.testing.assert_close(projection.bias, expected.bias)
    finally:
        torch.distributed.destroy_process_group()


class RandomHead(torch.nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.projection = torch.nn.Linear(hidden_size, 8)

    def forward(self, hidden):
        return self.projection(hidden).sum(-1)


def test_replacement_initialization_broadcasts_rank_zero_weights(checkpoint):
    torch.multiprocessing.spawn(run_sharded_initialization, args=(checkpoint,), nprocs=2)
