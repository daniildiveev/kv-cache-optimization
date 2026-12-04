"""Seeded ledger lookup tasks, packed to an exact chat-formatted token budget."""

import random
from dataclasses import dataclass

from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class Example:
    example_id: str
    input_ids: list[int]
    fact_position: str
    fact_token_offset: int
    reference: str


def make_example(tokenizer: PreTrainedTokenizerBase, seed: int, index: int, length: int) -> Example:
    # Sample without replacement so both the queried key and its answer are unique.
    keys = random.Random(f"keys/{seed}/{index}").sample(range(10000, 100000), length // 8 + 4)
    codes = random.Random(f"codes/{seed}/{index}").sample(range(100000, 1000000), len(keys))

    def code(number):
        return f"RX-{number // 1000:03d}-{number % 1000:03d}"

    records = [f"File {key} | release code {code(value)}" for key, value in zip(keys, codes)]
    position = ("beginning", "middle", "end")[index % 3]

    def render(count, padding=0):
        rows = records[1:count + 1]
        slot = {"beginning": 0, "middle": count // 2, "end": count}[position]
        rows.insert(slot, records[0])
        ledger = "\n".join(rows)
        body = (f"Release ledger\n{ledger}\nEnd of ledger." + " -" * padding
                + f"\nWhat is the release code for file {keys[0]}? Reply with the code only.")
        messages = [{"role": "system", "content": "Look up the requested record in the supplied document."},
                    {"role": "user", "content": body}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    # Keep whole distractors and the target. Spend the final few tokens inside the
    # user message, so the assistant generation prefix remains intact.
    lo, hi = 2, len(records) - 1
    if len(encode(render(lo))) > length:
        raise ValueError(f"{length} tokens cannot fit the question and three records")
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(encode(render(mid))) <= length:
            lo = mid
        else:
            hi = mid - 1
    padding = length - len(encode(render(lo)))
    prompt = render(lo, padding)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded.input_ids
    if len(ids) != length:
        raise ValueError(f"Chat tokenizer produced {len(ids)} tokens for requested {length}")
    reference = code(codes[0])
    if len(encode(reference)) < 2:
        raise ValueError("Reference must contain multiple tokens")
    fact_char = prompt.index(records[0])
    offset = next(i for i, (_, end) in enumerate(encoded.offset_mapping) if end > fact_char)
    return Example(f"ledger-{index:03d}", ids, position, offset, reference)
