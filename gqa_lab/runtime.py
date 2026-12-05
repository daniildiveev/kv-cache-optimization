"""Identify the device used for measurements without reserving GPU memory in the parent."""

import json
import platform
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

import torch
import transformers


def _cpu_model() -> str:
    if sys.platform == "linux":
        with suppress(OSError):
            info = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
            fields = {}
            for line in info.splitlines():
                key, _, value = line.partition(":")
                fields.setdefault(key.strip(), value.strip())
            for key in ("model name", "Hardware"):
                if fields.get(key):
                    return fields[key]
            if fields.get("CPU implementer") and fields.get("CPU part"):
                return f"{fields['CPU implementer']} / {fields['CPU part']}"
    if sys.platform == "darwin":
        with suppress(OSError, subprocess.SubprocessError):
            name = subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL,
            ).strip()
            if name:
                return name
        # sysctl can be restricted in a sandbox. Keep only the chip identifier.
        with suppress(OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
            hardware = subprocess.check_output(
                ["/usr/sbin/system_profiler", "SPHardwareDataType", "-json"],
                text=True, stderr=subprocess.DEVNULL,
            )
            return json.loads(hardware)["SPHardwareDataType"][0]["chip_type"]
    return platform.processor() or platform.machine() or "unknown CPU"


def runtime_info(device: str) -> dict:
    info = {"torch": str(torch.__version__), "transformers": transformers.__version__,
            "device": device, "platform": platform.system(), "cuda_build": torch.version.cuda}
    if device == "cpu":
        return {**info, "device_model": _cpu_model()}
    if not torch.cuda.is_available():
        raise RuntimeError(f"No CUDA device visible to {sys.executable} "
                           f"(PyTorch {torch.__version__}, CUDA build {torch.version.cuda})")
    index = int(device.removeprefix("cuda:"))
    count = torch.cuda.device_count()
    if not 0 <= index < count:
        raise ValueError(f"{device} is outside the visible CUDA range 0..{count - 1}")
    card = torch.cuda.get_device_properties(device)
    # A worker may start with a site-wide allocator limit. Include it in timing identity.
    get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if get_fraction is not None:
        info["cuda_initial_allocator_fraction"] = min(1.0, get_fraction(device))
    return {**info, "device_model": card.name, "gpu_bytes": card.total_memory,
            "gpu_uuid": str(getattr(card, "uuid", "")),
            "compute_capability": f"{card.major}.{card.minor}", "sm_count": card.multi_processor_count}


def _gpu_inventory() -> list[dict]:
    # CUDA supplies visible ordinals. Match optional driver readings by physical UUID.
    free_mib = {}
    with suppress(OSError, subprocess.SubprocessError):
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        )
        for line in output.splitlines():
            uuid, _, mib = line.partition(",")
            if mib.strip().isdecimal():
                free_mib[uuid.strip().upper().removeprefix("GPU-")] = int(mib)
    rows = []
    for index in range(torch.cuda.device_count()):
        card = torch.cuda.get_device_properties(index)
        uuid = str(getattr(card, "uuid", ""))
        free = free_mib.get(uuid.upper().removeprefix("GPU-"))
        rows.append({"device": f"cuda:{index}", "name": card.name, "uuid": uuid,
                     "total_gib": round(card.total_memory / 2**30, 2),
                     "free_gib": round(free / 1024, 2) if free is not None else None})
    return rows


def _probe_process(argument):
    proc = subprocess.run([sys.executable, "-P", "-m", "gqa_lab.runtime", argument],
                          capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or f"CUDA probe exited with status {proc.returncode}")
    return json.loads(proc.stdout)


def probe(device: str) -> dict:
    return runtime_info(device) if device == "cpu" else _probe_process(device)


def list_gpus() -> list[dict]:
    """Inventory the devices visible to workers, using a short-lived subprocess."""
    return _probe_process("--list-gpus")


if __name__ == "__main__":
    arg = sys.argv[1]
    print(json.dumps(_gpu_inventory() if arg == "--list-gpus" else runtime_info(arg), indent=2))
