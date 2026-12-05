import json
import runpy
import subprocess
import sys
from pathlib import Path

from gqa_lab.benchmark import run_series
from gqa_lab.config import BenchmarkConfig
from gqa_lab.runtime import probe
from gqa_lab.tracking import Tracker, digest, recipe


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_baseline.py"


def test_archived_reference_matches_cluster_protocol(tmp_path):
    # Inspect the archived result even with no project dependencies or checkout cwd.
    output = subprocess.check_output([sys.executable, "-S", str(SCRIPT), "--show"], cwd=tmp_path)
    ref = json.loads(output)
    cfg = BenchmarkConfig.model_validate(ref["config"])
    assert cfg.contexts == (4096,)
    params = recipe(cfg, 4096, [], ref["runtime"], ref["source_sha256"])
    params["data_sha256"] = ref["data_sha256"]
    assert digest(params) == ref["protocol"] == "d53be82ff40e6dfc44c1f770745dfe2a8ea8b7e1d42eb6810e42631cef2db6bd"


def test_reproduction_makes_an_independent_measurement(local_hub, tmp_path, monkeypatch):
    cfg = local_hub.model_copy(update={"contexts": (256,)})
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    rid = run_series(cfg, output_dir=tmp_path)[256]
    original = Tracker.for_output(tmp_path).client.get_run(rid).data
    ref = {
        "config": cfg.model_dump(), "run_id": rid, "runtime": {**probe("cpu"), "compute_capability": None},
        "data_sha256": original.params["data_sha256"], "source_sha256": original.params["source_sha256"],
        "protocol": original.tags["gqa.protocol"], "metrics": original.metrics,
    }
    repeat = runpy.run_path(str(SCRIPT))["reproduce"](ref, "cpu", None, tmp_path)
    assert repeat["new_run_id"] != rid
    assert repeat["same_mlflow_protocol"] and not repeat["runtime_differences"]
    assert repeat["data_sha256"] == ref["data_sha256"]
    for metric in ("exact_match", "processed_examples", "kv_bytes_after_prefill"):
        assert repeat["metrics"][metric]["delta"] == 0
