"""Record GPU and vLLM measurements during inference."""

import asyncio
import csv
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from io import StringIO
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Self

import aiohttp
import cloudpickle

from social_jev import Request

# The worker receives the decorated function without the local benchmark directory.
cloudpickle.register_pickle_by_value(sys.modules[__name__])

GPU_UTILIZATION_THRESHOLD = 50

METRICS = {
    "input_tokens": "vllm:prompt_tokens_total",
    "finished": "vllm:request_success_total",
    "running": "vllm:num_requests_running",
    "waiting": "vllm:num_requests_waiting",
    "cache_usage": "vllm:kv_cache_usage_perc",
    "preemptions": "vllm:num_preemptions_total",
}
"""vLLM counters and gauges included in the server trace."""


@dataclass
class Results:
    """Measurements returned by the worker for local storage."""

    summary: dict
    gpu_csv: str
    server_jsonl: str

    def save(self, output):
        directory = Path(output)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.json").write_text(json.dumps(self.summary, indent=2) + "\n")
        (directory / "gpu.csv").write_text(self.gpu_csv)
        (directory / "server.jsonl").write_text(self.server_jsonl)


class Telemetry:
    """Time one streaming query and sample GPU and vLLM statistics once per second."""

    results: Results

    def __init__(self, model, documents):
        self.model = model
        self.num_documents = len(documents)
        self.queries = documents[0].queries
        self.server_trace = StringIO()
        self.gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        self.stopping = asyncio.Event()
        self.samples: list[dict[str, float]] = []
        self.markers: dict[str, float] = {}

    async def __aenter__(self) -> Self:
        """Start a persistent GPU sampler and periodic server collection."""
        await self.model.aquery(Request(state="Funding for public schools.", queries=self.queries))
        info_process = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--id=" + self.gpu_id,
            "--query-gpu=uuid,name,memory.total",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
        )
        info, _ = await info_process.communicate()
        if info_process.returncode != 0:
            message = "nvidia-smi could not query the selected GPU"
            raise RuntimeError(message)
        self.gpu_info = info.decode().strip()
        self.client = aiohttp.ClientSession(
            base_url=self.model.engine.url, timeout=aiohttp.ClientTimeout(total=10)
        )
        try:
            self.before = await self.wait_completed(1)
            self.gpu_process = await asyncio.create_subprocess_exec(
                "nvidia-smi",
                "--id=" + self.gpu_id,
                "--query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,nounits",
                "--loop-ms=1000",
                stdout=asyncio.subprocess.PIPE,
                env={**os.environ, "TZ": "UTC"},
            )
        except BaseException:
            await self.client.close()
            raise
        self.gpu_output = asyncio.create_task(self.gpu_process.communicate())
        self.task = asyncio.create_task(self.sample_server())
        self.mark("start")
        self.start = perf_counter()
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        elapsed = perf_counter() - self.start
        self.mark("end")
        try:
            if exc_type is None:
                after = await self.wait_completed(self.before["finished"] + self.num_documents)
        finally:
            self.stopping.set()
            if self.gpu_process.returncode is None:
                self.gpu_process.terminate()
            try:
                gpu_csv, _ = await self.gpu_output
                await self.task
            finally:
                await self.client.close()

        if exc_type is None:
            summary = self.report(self.before, after, elapsed, gpu_csv.decode())
            self.results = Results(summary, gpu_csv.decode(), self.server_trace.getvalue())

    async def snapshot(self) -> dict[str, float]:
        """Read cumulative counters and current scheduler gauges from vLLM."""
        # Only the remote vLLM installation includes the Prometheus parser.
        from prometheus_client.parser import text_string_to_metric_families  # noqa: PLC0415

        async with self.client.get("/metrics") as response:
            response.raise_for_status()
            metrics = await response.text()
        samples = [
            sample
            for family in text_string_to_metric_families(metrics)
            for sample in family.samples
        ]
        values = {
            key: sum(sample.value for sample in samples if sample.name == name)
            for key, name in METRICS.items()
        }
        for key, source in [
            ("computed_tokens", "local_compute"),
            ("cached_tokens", "local_cache_hit"),
        ]:
            values[key] = sum(
                sample.value
                for sample in samples
                if sample.name == "vllm:prompt_tokens_by_source_total"
                and sample.labels["source"] == source
            )
        values["timestamp"] = datetime.now(UTC).timestamp()
        return values

    async def sample_server(self) -> None:
        """Append timestamped scheduler and token measurements once per second."""
        while not self.stopping.is_set():
            sample = await self.snapshot()
            self.samples.append(sample)
            self.server_trace.write(json.dumps(sample) + "\n")

            await asyncio.sleep(1)

    async def wait_completed(self, expected: float) -> dict[str, float]:
        """Wait outside inference timing for metrics to include completed candidates."""
        async with asyncio.timeout(30):
            while (sample := await self.snapshot())["finished"] < expected:
                await asyncio.sleep(0.2)
        self.server_trace.write(json.dumps({"event": "counters", **sample}) + "\n")

        return sample

    def mark(self, event: str) -> None:
        """Record timed boundaries so summaries exclude warmup and metric drain."""
        self.markers[event] = datetime.now(UTC).timestamp()
        self.server_trace.write(
            json.dumps({"event": event, "timestamp": self.markers[event]}) + "\n"
        )

    def report(
        self, before: dict[str, float], after: dict[str, float], elapsed: float, gpu_csv: str
    ) -> dict:
        """Summarize token deltas and samples falling inside the inference interval."""
        report: dict[str, float] = {
            key: int(after[key] - before[key])
            for key in ["input_tokens", "computed_tokens", "cached_tokens", "preemptions"]
        }
        report.update(
            {
                key + "_per_second": report[key] / elapsed
                for key in ["input_tokens", "computed_tokens"]
            }
        )
        with StringIO(gpu_csv) as handle:
            gpu_samples = [
                {key.strip().split(" [")[0]: value.strip() for key, value in row.items()}
                for row in csv.DictReader(handle)
                if self.markers["start"]
                <= datetime.strptime(row["timestamp"].strip(), "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=UTC)
                .timestamp()
                <= self.markers["end"]
            ]
        server_samples = [
            sample
            for sample in self.samples
            if self.markers["start"] <= sample["timestamp"] <= self.markers["end"]
        ]
        report["gpu_samples"] = len(gpu_samples)
        report["server_samples"] = len(server_samples)
        if gpu_samples:
            utilization = [float(row["utilization.gpu"]) for row in gpu_samples]
            for index, value in enumerate(utilization):
                if value > GPU_UTILIZATION_THRESHOLD:
                    report["gpu_utilization_mean_percent_from_first_above_50"] = mean(
                        utilization[index:]
                    )
                    break
            report.update(
                {
                    "gpu_utilization_mean_percent": mean(utilization),
                    "gpu_memory_peak_mib": max(float(row["memory.used"]) for row in gpu_samples),
                    "gpu_power_mean_watts": mean(float(row["power.draw"]) for row in gpu_samples),
                }
            )
        if server_samples:
            report.update(
                {
                    "running_requests_mean": mean(sample["running"] for sample in server_samples),
                    "waiting_requests_peak": max(sample["waiting"] for sample in server_samples),
                    "kv_cache_usage_peak_fraction": max(
                        sample["cache_usage"] for sample in server_samples
                    ),
                }
            )
        return {
            "params": {
                "model": self.model.processor.tokenizer.name_or_path,
                "documents": self.num_documents,
                "query": self.queries[0].model_dump(),
                "gpu": self.gpu_info,
                "splitting_strategy": self.model.engine.splitting_strategy,
                "inference_config": asdict(self.model.processor.inference_config),
                "telemetry_interval_seconds": 1,
                "versions": {
                    name: version(name)
                    for name in ("social-jev", "vllm", "transformers", "torch", "datasets")
                },
            },
            "results": {
                "elapsed_seconds": elapsed,
                "classifications": self.num_documents,
                "documents_per_second": self.num_documents / elapsed,
                "classifications_per_second": self.num_documents / elapsed,
                "completed_prompts": int(after["finished"] - before["finished"]),
                **report,
            },
        }
