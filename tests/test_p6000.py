from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gqa_lab import p6000
from gqa_lab.config import BenchmarkConfig
from gqa_lab.tracking import digest, recipe


@pytest.mark.parametrize(("gpu", "capability"), [("Quadro P6000", "6.1"), ("Quadro RTX 6000", "7.5")])
def test_p6000_stage_order_and_timing_summary(monkeypatch, tmp_path, gpu, capability):
    probe = Mock(return_value={"device_model": gpu, "compute_capability": capability})
    monkeypatch.setattr(p6000, "probe", probe)
    calls = []

    def run(cfg, *, output_dir, reuse=True):
        assert output_dir == tmp_path
        assert cfg.device == "cuda:1" and cfg.gpu_memory_limit_gib == 12.5
        assert cfg.warmup >= 1 and cfg.batch_size == 1 and cfg.attention_backend == "eager"
        calls.append((cfg.contexts, cfg.examples, cfg.dtype, cfg.max_new_tokens, reuse))
        return {length: f"run-{len(calls)}-{length}" for length in cfg.contexts}

    monkeypatch.setattr(p6000, "run_series", run)
    metrics = {"prefill_median_ms": 10.0, "decode_step_median_ms": 2.0}
    client = Mock()
    client.get_run.return_value.data.metrics = metrics
    monkeypatch.setattr(p6000.Tracker, "for_output", lambda _: SimpleNamespace(client=client))
    report = p6000.run_p6000(output_dir=tmp_path, device="cuda:1", gpu_memory_limit_gib=12.5,
                             expected_gpu=gpu)
    probe.assert_called_once_with("cuda:1")
    assert calls == [
        ((256,), 1, "float16", 2, False),
        ((2048,), 3, "float16", 24, True), ((2048,), 3, "float32", 24, True),
        ((2048, 4096), 40, "float16", 24, True), ((8192,), 1, "float16", 24, True),
    ]
    assert report["comparison_2048"]["float32"] == {"run_id": "run-3-2048", **metrics}
    assert report["trial_8192"] == "run-5-8192"
    assert report["runtime"] == {"device_model": gpu, "compute_capability": capability}


def test_rtx_requires_explicit_selection_and_correct_capability(monkeypatch):
    bench = Mock()
    monkeypatch.setattr(p6000, "run_series", bench)
    runtime = {"device_model": "Quadro RTX 6000", "compute_capability": "7.5"}
    monkeypatch.setattr(p6000, "probe", lambda _: runtime)
    with pytest.raises(RuntimeError, match="Quadro RTX 6000"):
        p6000.run_p6000()
    runtime["compute_capability"] = "8.9"
    with pytest.raises(RuntimeError, match="8.9"):
        p6000.run_p6000(expected_gpu="Quadro RTX 6000")
    bench.assert_not_called()


def test_rejects_wrong_card_and_stops_after_failed_preflight(monkeypatch):
    bench = Mock(side_effect=RuntimeError("kernel unavailable"))
    monkeypatch.setattr(p6000, "run_series", bench)
    monkeypatch.setattr(p6000, "probe", lambda _: {"device_model": "GTX 1660 Ti", "compute_capability": "7.5"})
    with pytest.raises(RuntimeError, match="GTX 1660 Ti"):
        p6000.run_p6000()
    bench.assert_not_called()
    monkeypatch.setattr(p6000, "probe", lambda _: {"device_model": "Quadro P6000", "compute_capability": "6.1"})
    with pytest.raises(RuntimeError, match="kernel unavailable"):
        p6000.run_p6000()
    bench.assert_called_once()


def test_gpu_and_precision_are_distinct_mlflow_protocols():
    cfg = BenchmarkConfig.load("configs/week1.yaml")
    protocols = set()
    for gpu in ("Quadro P6000", "Quadro RTX 6000", "GTX 1660 Ti"):
        for dtype in ("float32", "float16"):
            runtime = {"device_model": gpu, "cuda_build": "12.6", "torch": "2.7.1+cu126"}
            params = recipe(cfg.model_copy(update={"dtype": dtype}), 2048, [], runtime, "source")
            assert params["attention_backend"] == "eager" and params["dtype"] == dtype
            protocols.add(digest(params))
    assert len(protocols) == 6
