"""MLflow experiment lifecycle and strict, artifact-backed resume."""

import json
import math
import os
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

from mlflow import MlflowClient
from mlflow.entities import Metric, Param
from mlflow.exceptions import MlflowException

from gqa_lab.failures import failure_reason

METRICS = {"exact_match", "processed_examples", "kv_bytes_after_prefill",
           "prefill_median_ms", "decode_step_median_ms", "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes"}


def digest(payload) -> str:
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def recipe(cfg, length, examples, runtime, source):
    return {**cfg.model_dump(exclude={"contexts"}), "context": length, "generation": "greedy_fixed_budget",
            "data_sha256": digest([asdict(ex) for ex in examples]), "source_sha256": source,
            **runtime}


def complete_result(metrics, path, examples):
    if not METRICS.issubset(metrics) or metrics["processed_examples"] != len(examples):
        return False
    if not all(math.isfinite(metrics[k]) and metrics[k] >= 0 for k in METRICS):
        return False
    if min(metrics[k] for k in ("kv_bytes_after_prefill", "prefill_median_ms", "decode_step_median_ms")) <= 0:
        return False
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) != len(examples):
            return False
        correct = 0
        for line, ex in zip(lines, examples, strict=True):
            row = json.loads(line)
            matched = row["prediction"].strip() == ex.reference
            if (row["example_id"] != ex.example_id or row["input_length"] != len(ex.input_ids)
                    or row["fact_position"] != ex.fact_position or row["fact_token_offset"] != ex.fact_token_offset
                    or row["reference"] != ex.reference or row["exact_match"] is not matched):
                return False
            correct += matched
    except (ValueError, KeyError, TypeError, AttributeError):
        return False
    return metrics["exact_match"] == correct / len(examples)


class Tracker:
    def __init__(self, uri):
        self.client = MlflowClient(tracking_uri=uri)
        self.experiment_id = self._experiment_id()

    @classmethod
    def for_output(cls, root):
        return cls(os.environ.get("MLFLOW_TRACKING_URI") or (Path(root).resolve() / "mlruns").as_uri())

    def _experiment_id(self):
        name = "gqa-kv"
        experiment = self.client.get_experiment_by_name(name)
        if experiment is None:
            try:
                return self.client.create_experiment(name)
            except MlflowException:
                experiment = self.client.get_experiment_by_name(name)
                if experiment is None:
                    raise
        return experiment.experiment_id

    def completed(self, protocol, examples):
        token = None
        while True:
            runs = self.client.search_runs(
                [self.experiment_id], page_token=token, order_by=["attributes.start_time DESC"],
                filter_string=f"attributes.status = 'FINISHED' AND tags.`gqa.protocol` = '{protocol}'",
            )
            for run in runs:
                if not METRICS.issubset(run.data.metrics):
                    continue
                rid = run.info.run_id
                files = self.client.list_artifacts(rid)
                if not any(f.path == "predictions.jsonl" and not f.is_dir for f in files):
                    continue
                with TemporaryDirectory() as directory:
                    path = self.client.download_artifacts(rid, "predictions.jsonl", directory)
                    if complete_result(run.data.metrics, Path(path), examples):
                        return rid
            token = runs.token
            if not token:
                return None

    @contextmanager
    def attempt(self, series_id, params, source_tags):
        tags = {**source_tags, "gqa.protocol": digest(params), "gqa.series_id": series_id}
        run_name = f"{params['device_model']} / {params['dtype']} / {params['attention_backend']} / {series_id}"
        run = self.client.create_run(self.experiment_id, tags=tags, run_name=run_name)
        rid = run.info.run_id
        try:
            self.log_params(rid, params)
            yield rid
        except (KeyboardInterrupt, Exception) as error:
            status = "KILLED" if isinstance(error, KeyboardInterrupt) else "FAILED"
            try:
                self.client.set_terminated(rid, status=status)
                self.client.set_tag(rid, "gqa.failure", failure_reason(error))
            except Exception as tracking_error:
                error.add_note(f"Could not record MLflow failure: {tracking_error}")
            raise
        else:
            self.client.set_terminated(rid, status="FINISHED")

    def log_params(self, rid, params):
        self.client.log_batch(rid, params=[Param(k, str(v)) for k, v in params.items() if v is not None],
                              synchronous=True)

    def publish(self, rid, result, path, examples):
        metrics = result["metrics"]
        if not complete_result(metrics, path, examples):
            raise ValueError(f"Incomplete worker result for {rid}")
        self.client.log_artifact(rid, str(path))
        self.log_params(rid, result["architecture"])
        timestamp = int(time() * 1000)
        self.client.log_batch(rid, metrics=[Metric(k, v, timestamp, 0) for k, v in metrics.items()],
                              synchronous=True)
