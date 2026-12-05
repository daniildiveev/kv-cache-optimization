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
    card = torch.cuda.get_device_properties(device)
    return {**info, "device_model": card.name, "gpu_bytes": card.total_memory,
            "gpu_uuid": str(getattr(card, "uuid", "")),
            "compute_capability": f"{card.major}.{card.minor}", "sm_count": card.multi_processor_count}


def probe(device: str) -> dict:
    if device == "cpu":
        return runtime_info(device)
    proc = subprocess.run([sys.executable, "-P", "-m", "gqa_lab.runtime", device],
                          capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or f"CUDA probe exited with status {proc.returncode}")
    return json.loads(proc.stdout)


if __name__ == "__main__":
    print(json.dumps(runtime_info(sys.argv[1])))
