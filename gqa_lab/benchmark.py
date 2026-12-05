"""Run a week-one series from the CLI or a notebook."""

import argparse
import json
import os
import signal
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from transformers import AutoTokenizer

from gqa_lab.config import MONITOR_ENV_PREFIX, BenchmarkConfig, MonitorSettings
from gqa_lab.data import make_example
from gqa_lab.failures import WorkerFailed, failure_reason
from gqa_lab.monitoring.client import MonitorSession
from gqa_lab.provenance import SourceVersion
from gqa_lab.run_log import run_log
from gqa_lab.runtime import probe
from gqa_lab.tracking import Tracker, digest, recipe


def run_worker(request):
    cfg = request["config"]
    # A shared kernel can also hold credentials from an MGS-KAN session.
    monitor_prefixes = (MONITOR_ENV_PREFIX, "MGS_KAN_MONITOR_")
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(monitor_prefixes)}
    if cfg["device"] == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[k] = str(cfg["cpu_threads"])
    with TemporaryDirectory() as directory:
        result = Path(directory) / "result.json"
        proc = subprocess.Popen(
            [sys.executable, "-P", "-m", "gqa_lab.worker", str(result)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, start_new_session=True,
        )
        try:
            _, errors = proc.communicate(json.dumps({**request, "parent_pid": os.getpid()}))
        except BaseException:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            raise
        if proc.returncode:
            reason = "worker_exit"
            if result.is_file():
                try:
                    reason = json.loads(result.read_text())["reason"]
                except (ValueError, KeyError, OSError):
                    pass
            raise WorkerFailed(errors.strip() or f"Worker exited with status {proc.returncode}",
                               reason, request["run_id"])
        return json.loads(result.read_text(encoding="utf-8"))


def run_series(config: str | Path | BenchmarkConfig, *, output_dir="results", reuse=True):
    cfg = config if isinstance(config, BenchmarkConfig) else BenchmarkConfig.load(config)
    root = Path(output_dir).resolve()
    name = f"{cfg.model}/{cfg.policy}"
    series = name + "/" + "+".join(map(str, cfg.contexts))
    total = len(cfg.contexts)
    started = monotonic()
    session = MonitorSession(MonitorSettings(), series, total, cfg.device, grid_id=series)
    completed = {}
    session.update(completed=0)
    try:
        session.start()
        with run_log(root / "logs") as log:
            log.info("Starting %s on %s", series, cfg.device)
            tracker = Tracker.for_output(root)
            runtime = probe(cfg.device)
            source = SourceVersion().tags()
            tokenizer = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision)
            pending = []
            for length in cfg.contexts:
                examples = [make_example(tokenizer, cfg.seed, i, length) for i in range(cfg.examples)]
                params = recipe(cfg, length, examples, runtime, source["gqa.source_sha256"])
                rid = tracker.completed(digest(params), examples) if reuse else None
                if rid:
                    completed[length] = rid
                    log.info("Reused context=%d run_id=%s", length, rid)
                else:
                    pending.append((length, examples, params))
            session.update(completed=len(completed))
            for length, examples, params in pending:
                identity = f"{name}/{length}"
                session.begin_series(identity, len(completed))
                with tracker.attempt(identity, params, source) as rid:
                    session.update(run_id=rid)
                    directory = root / "runs" / rid
                    directory.mkdir(parents=True)
                    log.info("Started %s run_id=%s", identity, rid)
                    try:
                        result = run_worker({"config": cfg.model_dump(), "examples": [asdict(ex) for ex in examples],
                                             "runtime": runtime, "source_sha256": params["source_sha256"],
                                             "run_id": rid, "output": str(directory)})
                        tracker.publish(rid, result, directory / "predictions.jsonl", examples)
                    except Exception as error:
                        error.add_note(f"Configuration {identity}, run_id={rid}, reason={failure_reason(error)}")
                        raise
                completed[length] = rid
                log.info("Finished %s run_id=%s metrics=%s", identity, rid, result["metrics"])
                session.record_result(len(completed))
            log.info("Series finished %d/%d in %.2fs", len(completed), total, monotonic() - started)
    except KeyboardInterrupt:
        session.finish("interrupted")
        raise
    except Exception as error:
        session.finish("failed", failure_reason(error))
        raise
    session.begin_series(series, total)
    session.finish("finished", elapsed_seconds=int(monotonic() - started))
    return {length: completed[length] for length in cfg.contexts}


def add_resource_arguments(parser):
    parser.add_argument("--device", help="CUDA ordinal visible to this job, e.g. cuda:1")
    parser.add_argument("--gpu-memory-limit-gib", type=float, help="PyTorch allocator limit per worker in GiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    add_resource_arguments(parser)
    args = parser.parse_args()
    cfg = BenchmarkConfig.load(args.config, device=args.device, gpu_memory_limit_gib=args.gpu_memory_limit_gib)
    print(json.dumps(run_series(cfg), indent=2))


if __name__ == "__main__":
    main()
