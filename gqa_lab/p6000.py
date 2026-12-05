"""Run the Pascal preflight, paired timing comparison, baseline and 8K trial."""

import argparse
import json

from gqa_lab.benchmark import add_resource_arguments, run_series
from gqa_lab.config import BenchmarkConfig
from gqa_lab.runtime import probe
from gqa_lab.tracking import Tracker


def run_p6000(config="configs/week1.yaml", *, output_dir="results", device=None, gpu_memory_limit_gib=None):
    cfg = BenchmarkConfig.load(config, device=device, gpu_memory_limit_gib=gpu_memory_limit_gib)
    if (not cfg.device.startswith("cuda:") or cfg.attention_backend != "eager"
            or cfg.dtype != "float16" or cfg.contexts != (2048, 4096)):
        raise ValueError("Expected the CUDA FP16 / eager baseline at 2048 and 4096 tokens")
    runtime = probe(cfg.device)
    print(json.dumps({**runtime, "gpu_memory_limit_gib": cfg.gpu_memory_limit_gib}, indent=2), flush=True)
    if "P6000" not in runtime["device_model"] or runtime["compute_capability"] != "6.1":
        raise RuntimeError(f"Select the Quadro P6000 GPU in JupyterLab; found {runtime['device_model']}")

    # Always exercise the installed CUDA build, even if all previous timings are reusable.
    check = cfg.model_copy(update={"contexts": (256,), "examples": 1, "max_new_tokens": 2})
    preflight = run_series(check, output_dir=output_dir, reuse=False)[256]
    print(f"GPU prefill + decode passed, run_id={preflight}", flush=True)

    tracker = Tracker.for_output(output_dir)
    comparison = {}
    for dtype in ("float16", "float32"):
        paired = cfg.model_copy(update={"contexts": (2048,), "examples": 3, "dtype": dtype})
        rid = run_series(paired, output_dir=output_dir)[2048]
        run = tracker.client.get_run(rid)
        comparison[dtype] = {"run_id": rid, "prefill_median_ms": run.data.metrics["prefill_median_ms"],
                             "decode_step_median_ms": run.data.metrics["decode_step_median_ms"]}
        print(f"2048 tokens, {dtype}: {comparison[dtype]}", flush=True)

    baseline = run_series(cfg, output_dir=output_dir)
    trial = cfg.model_copy(update={"contexts": (8192,), "examples": 1})
    trial_id = run_series(trial, output_dir=output_dir)[8192]
    return {"runtime": runtime, "gpu_memory_limit_gib": cfg.gpu_memory_limit_gib,
            "attention_backend": cfg.attention_backend, "preflight": preflight,
            "comparison_2048": comparison, "baseline": baseline, "trial_8192": trial_id}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/week1.yaml")
    add_resource_arguments(parser)
    print(json.dumps(run_p6000(**vars(parser.parse_args())), indent=2))
