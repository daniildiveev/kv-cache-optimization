"""Replay the recorded 4K keep_all benchmark, or inspect its reference without a GPU."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "configs" / "baseline-4k.json"


def reproduce(reference, device, memory_limit_gib, output_dir):
    from gqa_lab.benchmark import run_series
    from gqa_lab.config import BenchmarkConfig
    from gqa_lab.provenance import SourceVersion
    from gqa_lab.runtime import probe
    from gqa_lab.tracking import Tracker

    cfg = BenchmarkConfig.model_validate({
        **reference["config"], "device": device, "gpu_memory_limit_gib": memory_limit_gib,
    })
    if SourceVersion().tags()["gqa.source_sha256"] != reference["source_sha256"]:
        raise ValueError("Installed gqa_lab differs from the baseline. Use the baseline-4k-v1 checkout and its editable install.")

    runtime = probe(cfg.device)
    for key in ("device_model", "compute_capability", "platform", "torch", "cuda_build", "transformers"):
        expected = reference["runtime"][key]
        if runtime.get(key) != expected:
            raise ValueError(f"{key}: expected {expected!r}, found {runtime.get(key)!r} on {cfg.device}")

    length, = cfg.contexts
    run_id = run_series(cfg, output_dir=output_dir, reuse=False)[length]
    run = Tracker.for_output(output_dir).client.get_run(run_id)
    for key in ("source_sha256", "data_sha256"):
        if run.data.params[key] != reference[key]:
            raise RuntimeError(f"Run {run_id}: {key} differs from the reference")
    metrics = {
        key: {"reference": value, "measured": run.data.metrics[key], "delta": run.data.metrics[key] - value}
        for key, value in reference["metrics"].items()
    }
    return {
        "reference_run_id": reference["run_id"], "new_run_id": run_id,
        "same_mlflow_protocol": run.data.tags["gqa.protocol"] == reference["protocol"],
        "data_sha256": run.data.params["data_sha256"],
        "runtime_differences": {
            key: {"reference": value, "measured": run.data.params.get(key)}
            for key, value in reference["runtime"].items()
            if run.data.params.get(key) != (None if value is None else str(value))
        },
        "gpu_memory_limit_gib": cfg.gpu_memory_limit_gib,
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--show", action="store_true", help="Print the archived reference without running inference")
    mode.add_argument("--device", help="Run a fresh measurement on the selected visible Quadro RTX 6000, e.g. cuda:3")
    parser.add_argument("--gpu-memory-limit-gib", type=float, help="Override the original uncapped allocator setting")
    args = parser.parse_args()
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if args.show:
        if args.gpu_memory_limit_gib is not None:
            parser.error("--gpu-memory-limit-gib requires --device")
        print(json.dumps(reference, indent=2))
        return

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    report = reproduce(reference, args.device, args.gpu_memory_limit_gib, ROOT / "results")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
