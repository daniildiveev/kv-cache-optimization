"""Incremental, unpadded batch-one Qwen inference."""

from dataclasses import dataclass

import torch
from transformers.cache_utils import Cache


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
