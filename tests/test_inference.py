import pytest
import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

from gqa_lab.inference import decode_step, expected_bytes, kv_bytes, prefill


@pytest.mark.parametrize("dtype,backend,device", [
    (torch.float32, "eager", "cpu"),
    (torch.float16, "sdpa", "cpu"),
    (torch.float16, "eager", "cpu"),
    pytest.param(torch.float16, "eager", "cuda:0",
                 marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
@torch.inference_mode()
def test_logits_against_uncached_full_prefix(dtype, backend, device):
    torch.manual_seed(19)
    torch.set_num_threads(2)
    config = Qwen2Config(hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=97,
                         attn_implementation=backend)
    model = Qwen2ForCausalLM(config).to(device=device, dtype=dtype).eval()
    tokens = torch.randint(0, config.vocab_size, (1, 23), device=device)
    policies = []

    def spy(cache):
        policies.append(cache)
        return cache

    logits, state = prefill(model, tokens[:, :17], spy)
    assert kv_bytes(state.cache) == expected_bytes(config, 17, dtype)
    # fp16 matmuls can round differently for a single query vs a full prefix.
    # Absolute tolerance handles logits near zero, relative tolerance larger logits.
    rtol, atol = (1e-5, 1e-6) if dtype == torch.float32 else (3e-3, 5e-4)
    for length in range(17, 24):
        if length > 17:
            logits, state = decode_step(model, tokens[:, length-1:length], state)
        reference = model(tokens[:, :length], use_cache=False).logits[:, -1]
        torch.testing.assert_close(logits, reference, rtol=rtol, atol=atol)
        assert state.next_position == state.cache.get_seq_length() == length
    assert policies == [state.cache]


def test_logical_position_survives_shorter_physical_cache():
    config = Qwen2Config(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, vocab_size=8)
    model = Qwen2ForCausalLM(config).eval()
    ids = torch.ones(1, 8, dtype=torch.long)
    _, state = prefill(model, ids)
    state.cache.crop(3)
    captured = []
    hook = model.register_forward_pre_hook(lambda module, args, kw: captured.append(kw["position_ids"].item()),
                                           with_kwargs=True)
    _, state = decode_step(model, ids[:, :1], state)
    hook.remove()
    assert captured == [8] and state.next_position == 9 and state.cache.get_seq_length() == 4


def test_qwen_1_5b_full_cache_tensor_bytes():
    cache = DynamicCache()
    for i in range(28):
        k, v = [torch.empty(1, 2, 4096, 128, dtype=torch.float16) for _ in range(2)]
        cache.update(k, v, i)
    assert kv_bytes(cache) == 117440512 == 112 * 2**20


def test_prescaled_eager_matches_fp32_on_overflowing_scores():
    from types import SimpleNamespace
    from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward
    from gqa_lab.inference import prescaled_qwen_eager

    module = SimpleNamespace(num_key_value_groups=2, training=False)
    q = torch.full((1, 2, 2, 128), 32.0, dtype=torch.float16)
    k = torch.full((1, 1, 2, 128), 32.0, dtype=torch.float16)
    k[:, :, 1] = -k[:, :, 1]
    v = torch.randn(k.shape, dtype=torch.float16)
    mask = torch.zeros(1, 1, 2, 2, dtype=torch.float16)
    mask[:, :, 0, 1] = -torch.inf
    scale = 128**-0.5
    assert (q @ k.transpose(-2, -1)).isinf().any()
    actual, _ = prescaled_qwen_eager(module, q, k, v, mask, scale)
    ref, _ = eager_attention_forward(module, q.float(), k.float(), v.float(), mask.float(), scaling=scale)
    torch.testing.assert_close(actual.float(), ref, rtol=0.001, atol=0.0005)


def test_registered_eager_mask_and_decode_agree_with_native_qwen():
    from gqa_lab.config import BenchmarkConfig
    from gqa_lab.inference import attention_implementation

    cfg = BenchmarkConfig.load("configs/week1.yaml")
    name = attention_implementation(cfg)
    config = Qwen2Config(hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=53,
                         attn_implementation=name)
    model = Qwen2ForCausalLM(config).eval()
    ids = torch.arange(20).unsqueeze(0)
    with torch.inference_mode():
        actual = model(ids, use_cache=False).logits
        _, state = prefill(model, ids[:, :-1])
        step, _ = decode_step(model, ids[:, -1:], state)
        model.set_attn_implementation("eager")
        reference = model(ids, use_cache=False).logits
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(step, reference[:, -1], rtol=1e-5, atol=1e-6)
