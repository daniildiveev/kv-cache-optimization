import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from pydantic import ValidationError

from gqa_lab import runtime, worker
from gqa_lab.config import BenchmarkConfig
from gqa_lab.tracking import digest, recipe


def test_inventory_uses_visible_cuda_order_and_joins_driver_readings_by_uuid(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    props = [SimpleNamespace(name="Quadro P6000", uuid=uuid, major=6, minor=1,
                             total_memory=24 << 30, multi_processor_count=30)
             for uuid in ("CARD-C", "CARD-A")]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(props))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: props[index])
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "GPU-card-a, 8192\nGPU-card-b, 4096\nGPU-card-c, 12288\n")
    rows = runtime._gpu_inventory()
    assert [(r["device"], r["uuid"], r["free_gib"]) for r in rows] == [
        ("cuda:0", "CARD-C", 12), ("cuda:1", "CARD-A", 8)]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,0"
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=FileNotFoundError))
    assert all(r["free_gib"] is None for r in runtime._gpu_inventory())
    for invalid in ("cuda:2", "cuda:256"):
        with pytest.raises(ValueError, match="visible CUDA range"):
            runtime.runtime_info(invalid)


def test_budget_uses_total_capacity_of_selected_device(monkeypatch):
    device = torch.device("cuda:1")
    cuda = Mock()
    cuda.mem_get_info.return_value = (4 << 30, 24 << 30)
    monkeypatch.setattr(torch, "cuda", cuda)
    assert worker.configure_cuda(device, 12, 1.0) == {"cuda_allocator_limit_bytes": 12 << 30}
    assert cuda.mock_calls == [
        call.set_device(device), call.mem_get_info(device), call.set_per_process_memory_fraction(0.5, device=device)]
    assert worker.configure_cuda(device, 12, 0.25) == {"cuda_allocator_limit_bytes": 6 << 30}
    cuda.set_per_process_memory_fraction.assert_called_with(0.25, device=device)
    cuda.reset_mock()
    assert worker.configure_cuda(device, None, 1.0) == {}
    assert cuda.mock_calls == [call.set_device(device)]
    with pytest.raises(ValueError, match="exceeds"):
        worker.configure_cuda(device, 25, 1.0)
    cuda.set_per_process_memory_fraction.assert_not_called()
    monkeypatch.setenv("PYTORCH_NO_CUDA_MEMORY_CACHING", "1")
    with pytest.raises(ValueError, match="caching allocator"):
        worker.configure_cuda(device, 12, 1.0)


def test_worker_applies_shared_gpu_limit_before_loading_weights(monkeypatch):
    cfg = BenchmarkConfig.load("configs/week1.yaml", device="cuda:1", gpu_memory_limit_gib=12)
    hw = {"gpu_uuid": "GPU-C", "cuda_initial_allocator_fraction": 1.0}
    cuda = Mock()
    cuda.mem_get_info.return_value = (20 << 30, 24 << 30)
    monkeypatch.setattr(torch, "cuda", cuda)
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(torch, "set_num_interop_threads", Mock())
    monkeypatch.setattr(worker.SourceVersion, "tags", lambda _: {"gqa.source_sha256": "source"})
    monkeypatch.setattr(worker, "runtime_info", lambda _: hw)
    monkeypatch.setattr(worker.AutoTokenizer, "from_pretrained", Mock())

    def load_weights(*args, **kwargs):
        cuda.set_device.assert_called_once_with(torch.device("cuda:1"))
        cuda.set_per_process_memory_fraction.assert_called_once_with(0.5, device=torch.device("cuda:1"))
        raise torch.OutOfMemoryError("test allocation exceeds budget")

    monkeypatch.setattr(worker.AutoModelForCausalLM, "from_pretrained", load_weights)
    with pytest.raises(torch.OutOfMemoryError, match="exceeds budget"):
        worker.execute({"config": cfg.model_dump(), "source_sha256": "source", "runtime": hw})


def test_budget_validation_and_resume_identity():
    path = "configs/week1.yaml"
    base = BenchmarkConfig.load(path)
    assert base.gpu_memory_limit_gib is None
    limited = BenchmarkConfig.load(path, device="cuda:1", gpu_memory_limit_gib=12.5)
    assert limited.device == "cuda:1" and limited.gpu_memory_limit_gib == 12.5
    for invalid in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises(ValidationError):
            BenchmarkConfig.load(path, gpu_memory_limit_gib=invalid)
    with pytest.raises(ValidationError, match="requires a CUDA device"):
        BenchmarkConfig.load(path, device="cpu", gpu_memory_limit_gib=12)
    hw = {"gpu_uuid": "GPU-123"}
    assert digest(recipe(limited, 2048, [], hw, "source")) != digest(
        recipe(BenchmarkConfig.load(path, device="cuda:1"), 2048, [], hw, "source"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_allocator_rejects_allocation_above_cap_in_fresh_worker():
    # Keep CUDA state and the test's tiny cap out of the parent process.
    code = """
import torch
from gqa_lab.worker import configure_cuda

device = torch.device('cuda:0')
configure_cuda(device, 32 / 1024, torch.cuda.get_per_process_memory_fraction(device))
torch.empty(1024, dtype=torch.uint8, device=device)
try:
    torch.empty(64 << 20, dtype=torch.uint8, device=device)
except torch.cuda.OutOfMemoryError:
    pass
else:
    raise AssertionError('64 MiB allocation succeeded with a 32 MiB cap')
"""
    subprocess.run([sys.executable, "-P", "-c", code], check=True)
