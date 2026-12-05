import os

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for key in list(os.environ):
        if key.upper().startswith(("GQA_KV_MONITOR_", "MGS_KAN_MONITOR_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


@pytest.fixture
def tokenizer():
    words = ["[UNK]", "[EOS]", "-", "RX", "File", "release", "code", "ledger", "|", "."]
    raw = Tokenizer(WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]", eos_token="[EOS]")
    tok.chat_template = "{% for m in messages %}{{ m.role }} {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    return tok


@pytest.fixture
def local_hub(tmp_path, tokenizer, monkeypatch):
    from gqa_lab.config import BenchmarkConfig

    cfg = BenchmarkConfig(model="fixture/tiny-qwen", revision="a" * 40, device="cpu", dtype="float32",
                          contexts=(2048, 4096), examples=1, max_new_tokens=3)
    hub = tmp_path / "hub"
    snapshot = hub / "models--fixture--tiny-qwen" / "snapshots" / cfg.revision
    snapshot.mkdir(parents=True)
    tokenizer.save_pretrained(snapshot)
    torch.manual_seed(7)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=16,
                                        intermediate_size=32, num_hidden_layers=1,
                                        num_attention_heads=2, num_key_value_heads=1,
                                        eos_token_id=1, max_position_embeddings=8192))
    model.save_pretrained(snapshot)
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setattr("gqa_lab.benchmark.AutoTokenizer.from_pretrained", lambda *a, **k: tokenizer)
    return cfg
