from collections import Counter

from gqa_lab.data import make_example


def test_paired_balanced_exact_length_chat_tasks(tokenizer):
    positions = []
    for i in range(40):
        a = make_example(tokenizer, 42, i, 512)
        b = make_example(tokenizer, 42, i, 1024)
        assert (a.example_id, a.reference) == (b.example_id, b.reference)
        assert len(a.input_ids) == 512 and len(b.input_ids) == 1024
        low, high = {"beginning": (0, .2), "middle": (.4, .6), "end": (.8, 1)}[a.fact_position]
        assert low < a.fact_token_offset / 512 < high
        positions.append(a.fact_position)
    assert Counter(positions) == dict(beginning=14, middle=13, end=13)
    assert a == make_example(tokenizer, 42, 39, 512)
