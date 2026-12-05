"""Incremental, unpadded batch-one Qwen inference."""

from dataclasses import dataclass

import torch
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.cache_utils import Cache
from transformers.masking_utils import eager_mask
from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward


def prescaled_qwen_eager(module, query, key, value, attention_mask, scaling, **kwargs):
    # Some Qwen logits fit in float16 only after division by sqrt(head_dim).
    # Scale Q before the dot product, then use the stock eager GQA/softmax path.
    return eager_attention_forward(module, query * scaling, key, value, attention_mask,
                                   scaling=1.0, **kwargs)


def attention_implementation(cfg):
    if not cfg.prescale_query:
        return cfg.attention_backend
    name = "qwen_eager_prescaled"
    AttentionInterface.register(name, prescaled_qwen_eager)
    AttentionMaskInterface.register(name, eager_mask)
    return name


@dataclass
class DecodeState:
    cache: Cache
    next_position: int


def keep_all(cache: Cache) -> Cache:
    return cache


@torch.inference_mode()
def prefill(model, input_ids, policy=keep_all):
    output = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    return output.logits[:, -1], DecodeState(policy(output.past_key_values), input_ids.size(1))


@torch.inference_mode()
def decode_step(model, token, state: DecodeState):
    # RoPE uses the original document coordinate. The dynamic cache appends at
    # its own physical end, including when a future policy retains fewer tokens.
    position_ids = torch.full_like(token, state.next_position)
    output = model(input_ids=token, past_key_values=state.cache, position_ids=position_ids,
                   use_cache=True, logits_to_keep=1)
    return output.logits[:, -1], DecodeState(output.past_key_values, state.next_position + 1)


def kv_bytes(cache: Cache) -> int:
    return sum(t.numel() * t.element_size() for layer in cache.layers for t in (layer.keys, layer.values))


def expected_bytes(config, length: int, dtype: torch.dtype) -> int:
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return 2 * config.num_hidden_layers * config.num_key_value_heads * length * head_dim * dtype.itemsize
