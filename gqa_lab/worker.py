"""One model load and one benchmark configuration in a disposable process."""

import json
import os
import sys
from contextlib import suppress
from pathlib import Path
from statistics import median
from threading import Thread
from time import perf_counter_ns, sleep

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from gqa_lab.config import BenchmarkConfig
from gqa_lab.data import Example
from gqa_lab.failures import failure_reason
from gqa_lab.inference import attention_implementation, decode_step, expected_bytes, kv_bytes, prefill
from gqa_lab.provenance import SourceVersion
from gqa_lab.runtime import runtime_info


def timed(device, function, *args):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter_ns()
    result = function(*args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, (perf_counter_ns() - start) / 1e6


def greedy_token(logits, stage):
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError(f"Non-finite {stage} logits")
    return logits.argmax(dim=-1, keepdim=True)


@torch.inference_mode()
def generate(model, ids, budget):
    (logits, state), prefill_ms = timed(ids.device, prefill, model, ids)
    size = kv_bytes(state.cache)
    if size != expected_bytes(model.config, ids.size(1), model.dtype):
        raise ValueError(f"Unexpected full KV payload for {ids.size(1)} tokens: {size} bytes")
    token = greedy_token(logits, "prefill")
    tokens = [token]
    durations = []
    for _ in range(budget - 1):
        (logits, state), ms = timed(ids.device, decode_step, model, token, state)
        durations.append(ms)
        token = greedy_token(logits, "decode")
        tokens.append(token)
    return torch.cat(tokens, dim=1)[0].tolist(), size, prefill_ms, durations


def configure_cuda(device: torch.device, limit_gib: float | None, initial_fraction: float) -> dict:
    torch.cuda.set_device(device)
    if limit_gib is None:
        return {}
    bypass_settings = ("PYTORCH_NO_CUDA_MEMORY_CACHING", "PYTORCH_NO_HIP_MEMORY_CACHING")
    if any(os.environ.get(key) == "1" for key in bypass_settings):
        raise ValueError("The GPU memory limit requires the PyTorch caching allocator")
    _, total = torch.cuda.mem_get_info(device)
    if limit_gib > total / 2**30:
        raise ValueError(f"Limit {limit_gib:g} GiB exceeds {device} capacity ({total / 2**30:.2f} GiB)")
    limit_bytes = min(int(limit_gib * 2**30), int(initial_fraction * total))
    torch.cuda.set_per_process_memory_fraction(limit_bytes / total, device=device)
    return {"cuda_allocator_limit_bytes": limit_bytes}


def execute(request: dict) -> dict:
    cfg = BenchmarkConfig.model_validate(request["config"])
    device = torch.device(cfg.device)
    torch.set_num_threads(cfg.cpu_threads)
    torch.set_num_interop_threads(1)
    if SourceVersion().tags()["gqa.source_sha256"] != request["source_sha256"]:
        raise RuntimeError("Worker source differs from the runner's installed package")
    info = runtime_info(cfg.device)
    if info != request["runtime"]:
        raise RuntimeError("Worker device or runtime changed after the series probe")
    resources = {}
    if device.type == "cuda":
        resources = configure_cuda(device, cfg.gpu_memory_limit_gib, info.get("cuda_initial_allocator_fraction", 1.0))
    tokenizer = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision)
    implementation = attention_implementation(cfg)
    model = AutoModelForCausalLM.from_pretrained(cfg.model, revision=cfg.revision,
                                                dtype=getattr(torch, cfg.dtype), use_safetensors=True,
                                                attn_implementation=implementation).to(device).eval()
    if model.config._commit_hash != cfg.revision:
        raise ValueError(f"Loaded model does not match pinned revision {cfg.revision}")
    if model.dtype != getattr(torch, cfg.dtype) or model.device != device:
        raise RuntimeError(f"Unexpected model placement: {model.dtype} on {model.device}")
    if model.config._attn_implementation != implementation:
        raise RuntimeError(f"Unexpected attention backend: {model.config._attn_implementation}")
    examples = [Example(**data) for data in request["examples"]]
    inputs = [torch.tensor([ex.input_ids], device=device) for ex in examples]
    length = inputs[0].size(1)
    if length + cfg.max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt plus generation exceeds the model context")
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else [eos])
    for _ in range(cfg.warmup):
        generate(model, inputs[0], cfg.max_new_tokens)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    correct = 0
    prefill_times, decode_times = [], []
    path = Path(request["output"]) / "predictions.jsonl"
    with path.open("x", encoding="utf-8") as file:
        for example, ids in zip(examples, inputs, strict=True):
            tokens, size, ms, steps = generate(model, ids, cfg.max_new_tokens)
            end = next((i for i, t in enumerate(tokens) if t in stop_ids), len(tokens))
            answer = tokenizer.decode(tokens[:end], skip_special_tokens=False)
            matched = answer.strip() == example.reference
            row = {"example_id": example.example_id, "input_length": ids.size(1),
                   "fact_position": example.fact_position, "fact_token_offset": example.fact_token_offset,
                   "reference": example.reference, "prediction": answer, "exact_match": matched}
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
            correct += matched
            prefill_times.append(ms)
            decode_times.extend(steps)
    shape = model.config
    return {"metrics": {"exact_match": correct / len(inputs), "processed_examples": len(inputs),
                        "kv_bytes_after_prefill": size, "prefill_median_ms": median(prefill_times),
                        "decode_step_median_ms": median(decode_times),
                        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
                        if device.type == "cuda" else 0,
                        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
                        if device.type == "cuda" else 0},
            "architecture": {**resources, "attention_implementation": implementation, "layers": shape.num_hidden_layers, "attention_heads": shape.num_attention_heads,
                             "kv_heads": shape.num_key_value_heads,
                             "head_dim": getattr(shape, "head_dim", None) or shape.hidden_size // shape.num_attention_heads}}


def _watch_parent(parent_pid: int) -> None:
    while os.getppid() == parent_pid:
        sleep(0.5)
    os._exit(1)


def main():
    result_path = Path(sys.argv[1])
    request = json.load(sys.stdin)
    if os.name == "posix":
        Thread(target=_watch_parent, args=(request["parent_pid"],), daemon=True).start()
    try:
        result = execute(request)
    except Exception as error:
        with suppress(OSError):
            result_path.write_text(json.dumps({"reason": failure_reason(error)}), encoding="utf-8")
        raise
    result_path.write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
