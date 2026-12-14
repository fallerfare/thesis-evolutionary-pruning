"""Final evaluation on the held-out test split (streamed KL and perplexity).

Search fitness is never computed here.  The dense and compressed forwards use
the same truncated test tensor, and KL and PPL see exactly the same tokens.
"""

from __future__ import annotations

import math
import sys
from typing import Sequence

import torch
import torch.nn.functional as F


def versions() -> dict:
    import numpy
    import safetensors
    import torch
    import transformers
    return {"python": sys.version.split()[0], "torch": torch.__version__,
            "transformers": transformers.__version__, "numpy": numpy.__version__,
            "safetensors": safetensors.__version__}


@torch.no_grad()
def evaluate_test(model, compressor, entries: Sequence, ids: torch.Tensor, *, db,
                  context_len: int, batch_size: int = 2) -> dict:
    """Stream dense and compressed forwards per batch.

    Returns KL(dense || compressed), compressed PPL, dense PPL, token count and
    the context actually used, plus the per-window KL and negative
    log-likelihood of both models (W2/G1.2: the paired estimator in Section
    3.6.5 has no input without them).  No complete test log-prob cache is built,
    so a 2048-token test would not exceed the 8 GB GPU limit; the per-window
    values are accumulated one window at a time for the same reason.
    """
    if context_len > ids.shape[1]:
        raise ValueError(f"test context {context_len} exceeds stored windows ({ids.shape[1]})")
    ids = ids[:, :context_len].long()
    device = next(model.parameters()).device
    kl_sum, nll_c, nll_d, n_tok = 0.0, 0.0, 0.0, 0
    window_kl: list[float] = []
    window_nll: list[float] = []
    window_dense_nll: list[float] = []
    window_tokens: list[int] = []
    entries = list(entries)
    for i in range(0, ids.shape[0], batch_size):
        b = ids[i:i + batch_size].to(device)
        compressor.set_dense()
        logits_d = model(input_ids=b, use_cache=False).logits.float()
        compressor.apply(entries, db)
        logits_c = model(input_ids=b, use_cache=False).logits.float()
        # KL is summed over exactly the positions PPL is scored on: the last
        # logit of a window has no next token, so ``logits[:, :-1]`` against
        # ``tokens[:, 1:]`` is the same T-1 predictions cross_entropy uses.
        # Summing over all T positions and dividing by T-1 (the earlier version)
        # overstated KL by T/(T-1) — 0.2 % at 512 tokens, 0.05 % at 2,048 (V12).
        for j in range(b.shape[0]):
            logp_c = F.log_softmax(logits_c[j:j + 1, :-1], dim=-1)
            logp_d = F.log_softmax(logits_d[j:j + 1, :-1], dim=-1)
            kl_j = F.kl_div(logp_c, logp_d, reduction="sum", log_target=True).item()
            nllc_j = F.cross_entropy(logits_c[j:j + 1, :-1].reshape(-1, logits_c.shape[-1]),
                                     b[j, 1:].reshape(-1), reduction="sum").item()
            nlld_j = F.cross_entropy(logits_d[j:j + 1, :-1].reshape(-1, logits_d.shape[-1]),
                                     b[j, 1:].reshape(-1), reduction="sum").item()
            n_kl = int(logp_c.numel() // logp_c.shape[-1])
            n_ppl = int(b[j, 1:].numel())
            if n_kl != n_ppl:  # V12: the two metrics must see the same token count
                raise AssertionError(f"KL scored {n_kl} tokens, PPL {n_ppl}")
            kl_sum += kl_j
            nll_c += nllc_j
            nll_d += nlld_j
            n_tok += n_kl
            window_kl.append(kl_j / n_kl)
            window_nll.append(nllc_j / n_kl)
            window_dense_nll.append(nlld_j / n_kl)
            window_tokens.append(n_kl)
            del logp_c, logp_d
        del logits_d, logits_c
    return {
        "kl": kl_sum / max(n_tok, 1),
        "ppl": math.exp(nll_c / max(n_tok, 1)),
        "dense_ppl": math.exp(nll_d / max(n_tok, 1)),
        "n_tokens": n_tok,
        "context_len": context_len,
        "n_windows": int(ids.shape[0]),
        "window_kl": window_kl,
        "window_nll": window_nll,
        "window_dense_nll": window_dense_nll,
        "window_tokens": window_tokens,
    }
