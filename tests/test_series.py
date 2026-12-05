import json
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import unquote, urlparse

import pytest

from gqa_lab import benchmark
from gqa_lab.data import make_example
from gqa_lab.failures import WorkerFailed
from gqa_lab.monitoring.client import MonitorSession
from gqa_lab.tracking import Tracker, digest, recipe


def test_resume_after_isolated_worker_oom(local_hub, tokenizer, tmp_path, monkeypatch):
    cfg = local_hub
    work = tmp_path / "notebook"
    work.mkdir()
    monkeypatch.chdir(work)
    uri = (tmp_path / "mlruns").as_uri()
    original = subprocess.Popen
    workers, sent = [], []
    monkeypatch.setenv("GQA_KV_MONITOR_ENDPOINT", "https://monitor.test/events")
    monkeypatch.setenv("GQA_KV_MONITOR_TOKEN", "test-token")
    monkeypatch.setenv("MGS_KAN_MONITOR_TOKEN", "other-project-token")
    monkeypatch.setattr(MonitorSession, "_post", lambda self, event: sent.append(event) or 204)

    def launch(args, *rest, **kwargs):
        if "gqa_lab.worker" in args:
            assert "GQA_KV_MONITOR_TOKEN" not in kwargs["env"]
            assert "MGS_KAN_MONITOR_TOKEN" not in kwargs["env"]
            workers.append(args)
            if len(workers) == 2:
                # The real child main catches this exception and serializes its reason.
                script = ("import torch, sys; from unittest.mock import patch; from gqa_lab import worker; "
                          "patch.object(worker.AutoModelForCausalLM, 'from_pretrained', "
                          "side_effect=torch.cuda.OutOfMemoryError('simulated CUDA OOM')).start(); worker.main()")
                args = [args[0], "-P", "-c", script, args[-1]]
        return original(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    kwargs = dict(output_dir=tmp_path / "results")
    with pytest.raises(WorkerFailed) as err:
        benchmark.run_series(cfg, **kwargs)
    assert err.value.reason == "cuda_oom" and len(workers) == 2
    assert len({e.session_id for e in sent}) == 1
    failed = sent[-1]
    assert failed.kind == "failed" and failed.reason == "cuda_oom"
    assert failed.completed == 1 and failed.total == 2 and failed.series_id.endswith("/keep_all/4096")
    assert failed.trial is None and failed.first_result is None and failed.run_id == err.value.run_id

    tracker = Tracker(uri)
    runs = tracker.client.search_runs([tracker.experiment_id])
    assert {r.data.params["context"]: r.info.status for r in runs} == {"2048": "FINISHED", "4096": "FAILED"}
    first = next(r.info.run_id for r in runs if r.info.status == "FINISHED")
    assert tracker.client.get_run(failed.run_id).data.tags["gqa.failure"] == "cuda_oom"
    sent.clear()
    resumed = benchmark.run_series(cfg, **kwargs)
    assert resumed[2048] == first and resumed[4096] != failed.run_id
    assert len(workers) == 3 and sent[-1].kind == "finished" and sent[-1].completed == 2
    assert benchmark.run_series(cfg, **kwargs) == resumed and len(workers) == 3

    # A corrupt artifact, even under a FINISHED run with all metrics, cannot be reused.
    run = tracker.client.get_run(first)
    path = Path(unquote(urlparse(run.info.artifact_uri).path)) / "predictions.jsonl"
    row = json.loads(path.read_text())
    row["input_length"] = 1
    path.write_text(json.dumps(row))
    rerun = benchmark.run_series(cfg, **kwargs)
    assert len(workers) == 4 and rerun[2048] != first and rerun[4096] == resumed[4096]
    path = Path(unquote(urlparse(tracker.client.get_run(rerun[2048]).info.artifact_uri).path))
    (path / "predictions.jsonl").unlink()
    examples = [make_example(tokenizer, cfg.seed, 0, 2048)]
    assert tracker.completed(run.data.tags["gqa.protocol"], examples) is None
    other = tracker.client.get_run(resumed[4096])
    tracker.client.set_tag(resumed[4096], "gqa.protocol", "old-protocol")
    assert tracker.completed(other.data.tags["gqa.protocol"], [make_example(tokenizer, cfg.seed, 0, 4096)]) is None


def test_protocol_invalidation(local_hub, tokenizer):
    cfg = local_hub
    ex = make_example(tokenizer, 42, 0, 2048)
    runtime = {"device_model": "one", "torch": "X", "transformers": "Y"}
    def key(config=cfg, example=ex, hw=runtime, src="source"):
        return digest(recipe(config, 2048, [example], hw, src))
    for k, v in (("revision", "b"*40), ("dtype", "float16"), ("attention_backend", "eager"),
                 ("max_new_tokens", 4), ("policy", "future")):
        assert key(config=cfg.model_copy(update={k: v})) != key()
    for k in runtime:
        assert key(hw={**runtime, k: "changed"}) != key()
    assert key(src="changed") != key()
    assert key(example=replace(ex, input_ids=ex.input_ids[:-1] + [42])) != key()
    assert key(config=cfg.model_copy(update={"contexts": (2048,)})) == key()


def test_interrupted_worker_is_reaped(monkeypatch):
    proc = Mock()
    proc.communicate.side_effect = KeyboardInterrupt
    proc.poll.return_value = None
    proc.wait.side_effect = [subprocess.TimeoutExpired("worker", 5), 1]
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=proc))
    with pytest.raises(KeyboardInterrupt):
        benchmark.run_worker({"config": {"device": "cpu", "cpu_threads": 1}})
    proc.kill.assert_called_once()
    assert proc.wait.call_count == 2
