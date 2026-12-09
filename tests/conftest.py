import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM


def qwen25_05b_config() -> Qwen2Config:
    """Published Qwen/Qwen2.5-0.5B sizes (no weights needed)."""
    return Qwen2Config(vocab_size=151936, hidden_size=896, intermediate_size=4864, num_hidden_layers=24,
                       num_attention_heads=14, num_key_value_heads=2, tie_word_embeddings=True)


@pytest.fixture
def real_config():
    return qwen25_05b_config()


@pytest.fixture
def tiny_model():
    """Same structure as the smoke test's model (GQA 4 heads over 2 KV heads)."""
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      initializer_range=0.15, tie_word_embeddings=True)
    return Qwen2ForCausalLM(cfg).eval().requires_grad_(False)
