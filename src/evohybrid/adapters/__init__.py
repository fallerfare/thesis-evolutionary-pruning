"""Model adapters.  Only ``qwen`` is implemented; the protocol keeps the
database and search architecture-independent."""

from .base import BlockEntry, BlockSpec, ModelAdapter  # noqa: F401
from .qwen import (  # noqa: F401
    KLFitness,
    Qwen2Adapter,
    Qwen2BlockCompressor,
    SVDLinear,
    SearchedAttention,
    load_model,
    load_tokenizer,
)
