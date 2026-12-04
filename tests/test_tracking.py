import json

from gqa_lab.data import Example
from gqa_lab.provenance import SourceVersion
from gqa_lab.tracking import METRICS, complete_result


def test_source_digest_without_git(tmp_path):
    root = tmp_path / "gqa_lab"
    root.mkdir()
    module = root / "inference.py"
    module.write_text("policy = 'keep_all'\n")
    version = SourceVersion(root)
    first = version.tags()
    assert set(first) == {"gqa.source_sha256"}
    (tmp_path / "unrelated.py").write_text("x = 1\n")
    assert version.tags() == first
    module.write_text("policy = 'other'\n")
    assert version.tags() != first


def test_missing_metric_missing_row_or_duplicate_is_incomplete(tmp_path):
    size = 8
    examples = [Example(str(i), [i]*size, "middle", 4, f"RX-{i}") for i in range(2)]
    metrics = dict.fromkeys(METRICS, 1)
    metrics["processed_examples"] = 2
    path = tmp_path / "predictions.jsonl"
    rows = [json.dumps({"example_id": e.example_id, "input_length": size,
                        "fact_position": e.fact_position, "fact_token_offset": e.fact_token_offset,
                        "reference": e.reference, "prediction": e.reference, "exact_match": True})
            for e in examples]
    path.write_text("\n".join(rows))
    assert complete_result(metrics, path, examples)
    for key in METRICS:
        assert not complete_result({k: v for k, v in metrics.items() if k != key}, path, examples)
    assert not complete_result({**metrics, "processed_examples": 1}, path, examples)
    path.write_text(rows[0])
    assert not complete_result(metrics, path, examples)
    path.write_text(rows[0] + "\n" + rows[0])
    assert not complete_result(metrics, path, examples)
