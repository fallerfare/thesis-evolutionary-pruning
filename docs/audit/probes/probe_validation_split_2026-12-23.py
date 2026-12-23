"""Dense Qwen2.5-0.5B on the WikiText-2 validation split (D1.2 = B, 2026-12-23).

The 2026-12-23 resolution moves the confirmatory test stream to the unused
WikiText-2 validation split.  This probe measures the facts the paper quotes
for it: token count, complete 2,048-token windows, scored positions, and the
dense reference perplexity at 256 / 512 / 1,024 / 2,048 token windows, using
the production scoring convention (reset context per window, score every token
after the first).

    ./.venv/Scripts/python.exe docs/audit/probes/probe_validation_split_2026-12-23.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from evohybrid.adapters import qwen as qm
from evohybrid.config import load_config

OUT = Path("docs/audit/probes/out/probe_validation_split_2026-12-23.json")


@torch.no_grad()
def dense_ppl(model, ids: torch.Tensor, batch_size: int = 1) -> tuple[float, float, int]:
    """Total NLL (nats), perplexity and scored positions for the dense model."""
    device = next(model.parameters()).device
    total, n_tok = 0.0, 0
    for i in range(0, ids.shape[0], batch_size):
        b = ids[i:i + batch_size].to(device).long()
        logits = model(input_ids=b, use_cache=False).logits.float()
        n = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                            b[:, 1:].reshape(-1), reduction="sum").item()
        total += n
        n_tok += int(b[:, 1:].numel())
        del logits
    return total, math.exp(total / max(n_tok, 1)), n_tok


def main() -> int:
    cfg = load_config("configs/qwen05_probe.json")
    tok = qm.load_tokenizer(cfg.model["id"], cfg.model.get("revision"))
    from datasets import load_dataset
    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    except Exception:
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    text = "\n\n".join(ds["text"])
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n = int(ids.numel())
    report = {"source": "wikitext-2-raw-v1 validation", "n_tokens": n, "by_context": {},
              "windows_2048": {}, "model": cfg.model["id"], "dtype": cfg.model["dtype"]}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = qm.load_model(cfg.model["id"], device, cfg.model["dtype"], cfg.model.get("revision"))
    for ctx in (2048, 1024, 512, 256):
        n_win = n // ctx
        w = ids[: n_win * ctx].reshape(n_win, ctx).to(torch.int32)
        t0 = time.perf_counter()
        total, ppl, n_tok = dense_ppl(model, w, batch_size=int(cfg.evaluation["test"]["batch_size"]))
        dt = time.perf_counter() - t0
        report["by_context"][str(ctx)] = {
            "windows": n_win, "tokens_used": n_win * ctx, "unused": n - n_win * ctx,
            "scored_positions": n_tok, "total_nll_nats": total, "perplexity": ppl,
            "seconds": dt}
        print(f"ctx {ctx:5d}: {n_win:4d} windows, {n_tok:,} scored positions, "
              f"PPL {ppl:.6f}, {dt:.1f}s", flush=True)
    report["windows_2048"] = report["by_context"]["2048"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
