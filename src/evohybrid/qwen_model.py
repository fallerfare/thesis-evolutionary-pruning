"""
Qwen2.5 glue for EvoHybrid-SLM
==============================

Everything model-specific lives here:

  * load_model / load_tokenizer       - HF loading (bf16 by default)
  * load_calibration                  - disjoint token windows: Hessian ("cov"),
                                        held-out fitness ("eval"), final report ("test")
  * discover_modules                  - which linear layers are searched, as ModuleSpecs
  * collect_hessians                  - X X^T for every searched layer (one pass over data)
  * HybridLinear / ModelCompressor    - swap a layer between dense / pruned / low-rank
                                        at run time, from database payloads
  * KLFitness                         - one-shot KL(dense || compressed) fitness
  * perplexity                        - final sanity metric

Searched layers (Phase 1 of the spec)
-------------------------------------
    down_proj : {prune, svd, dense}   (block type 'mlp')        d_in = intermediate size
    o_proj    : {prune, svd, dense}   (block type 'attention')  d_in = n_heads * head_dim
    q_proj    : {prune, dense}        (block type 'attention')  d_in = hidden size
k_proj / v_proj / gate_proj / up_proj are not searched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters import adapter_for
from .algorithm import DBEntry, ModuleSpec

if TYPE_CHECKING:  # pragma: no cover
    from .database import HybridDatabase


# =============================================================================
# Which layers are searched
# =============================================================================

@dataclass(frozen=True)
class KindConfig:
    attr_path: Tuple[str, str]          # (sub-module of the decoder layer, linear name)
    block_type: str                     # mutation never crosses block types
    allowed_ops: Tuple[str, ...]
    default_op: str                     # operator used by the uniform initialisation


# Order matters: it fixes the module order inside the chromosome.
DEFAULT_KINDS: Dict[str, KindConfig] = {
    "down_proj": KindConfig(("mlp", "down_proj"), "mlp", ("prune", "svd"), "prune"),
    "o_proj":    KindConfig(("self_attn", "o_proj"), "attention", ("prune", "svd"), "svd"),
    "q_proj":    KindConfig(("self_attn", "q_proj"), "attention", ("prune",), "prune"),
}


@dataclass
class ModuleHandle:
    spec: ModuleSpec
    hf_path: str                        # e.g. "model.layers.3.mlp.down_proj"
    linear: nn.Linear


def discover_modules(model: nn.Module, kinds: Dict[str, KindConfig] = DEFAULT_KINDS,
                     layers: Optional[Sequence[int]] = None) -> List[ModuleHandle]:
    """One ModuleHandle per (decoder layer, searched kind), in chromosome order.
    Layer count and module paths come from the model adapter (adapters.py)."""
    adapter = adapter_for(model)
    handles: List[ModuleHandle] = []
    for i in range(adapter.n_layers):
        if layers is not None and i not in layers:
            continue
        paths = adapter.linear_paths(i)
        for kind, kc in kinds.items():
            if kind not in paths:
                raise KeyError(f"adapter {type(adapter).__name__} has no linear named {kind!r}")
            path = paths[kind]
            if not path.endswith(f"{kc.attr_path[0]}.{kc.attr_path[1]}"):
                raise ValueError(f"{kind}: adapter path {path} disagrees with attr_path {kc.attr_path}")
            lin = model.get_submodule(path)
            if not isinstance(lin, nn.Linear):
                raise TypeError(f"layer {i} {kind}: expected nn.Linear, got {type(lin).__name__} "
                                "(model already wrapped?)")
            spec = ModuleSpec(f"L{i}.{kind}", kc.block_type, lin.out_features, lin.in_features,
                              kc.allowed_ops, kc.default_op)
            handles.append(ModuleHandle(spec, path, lin))
    if not handles:
        raise ValueError("No searchable modules found (check --layers).")
    return handles


# =============================================================================
# Model / tokenizer loading
# =============================================================================

def load_model(model_id: str, device: str = "cuda", dtype: str = "bfloat16") -> nn.Module:
    """Load a causal LM in eval mode with gradients off, on `device`."""
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM

    td = getattr(torch, dtype)
    # `torch_dtype` was renamed to `dtype` in transformers 4.56.
    key = "dtype" if Version(transformers.__version__) >= Version("4.56.0") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(model_id, **{key: td})
    model.config.use_cache = False
    model.eval().requires_grad_(False)
    return model.to(device)


def load_tokenizer(model_id: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id)


# =============================================================================
# Calibration data
# =============================================================================

def _windows(ids: torch.Tensor, seq_len: int) -> torch.Tensor:
    n = ids.numel() // seq_len
    return ids[: n * seq_len].view(n, seq_len)


def load_calibration(tokenizer, source: str = "wikitext2", seq_len: int = 512,
                     n_cov: int = 128, n_eval: int = 32, n_test: int = 40,
                     seed: int = 0) -> Dict[str, torch.Tensor]:
    """Return int32 token windows {'cov','eval','test'}, each (n, seq_len).

    cov  - used to build the Hessians (X_cov in the spec)
    eval - held-out sequences for the KL fitness / layer-wise errors (X_eval)
    test - never touched by build or search; only for the final perplexity report
    cov and eval are disjoint windows of the same stream.

    source: 'wikitext2' (downloads via `datasets`) or a path to a UTF-8 text file.
    """
    def tok(text: str) -> torch.Tensor:
        return tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

    rng = np.random.default_rng(seed)
    if source == "wikitext2":
        from datasets import load_dataset

        def get(split):
            try:
                return load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
            except Exception:  # older datasets / mirrors still use the bare name
                return load_dataset("wikitext", "wikitext-2-raw-v1", split=split)

        train = _windows(tok("\n\n".join(get("train")["text"])), seq_len)
        test = _windows(tok("\n\n".join(get("test")["text"])), seq_len)
        if train.shape[0] < n_cov + n_eval:
            raise ValueError(f"Only {train.shape[0]} training windows; need {n_cov + n_eval}.")
        perm = rng.permutation(train.shape[0])
        cov, ev = train[perm[:n_cov]], train[perm[n_cov:n_cov + n_eval]]
        test = test[:n_test]
    else:
        with open(source, encoding="utf-8") as f:
            win = _windows(tok(f.read()), seq_len)
        need = n_cov + n_eval + n_test
        if win.shape[0] < need:
            raise ValueError(f"{source}: only {win.shape[0]} windows of {seq_len} tokens, need {need} "
                             f"(cov {n_cov} + eval {n_eval} + test {n_test}). Use a bigger file or lower the counts.")
        perm = rng.permutation(win.shape[0])
        cov = win[perm[:n_cov]]
        ev = win[perm[n_cov:n_cov + n_eval]]
        test = win[perm[n_cov + n_eval:need]]
    return {"cov": cov.to(torch.int32).contiguous(), "eval": ev.to(torch.int32).contiguous(),
            "test": test.to(torch.int32).contiguous()}


# =============================================================================
# Hessians  H = (1/n) sum_t x_t x_t^T  of every searched layer's input
# =============================================================================

@torch.no_grad()
def collect_hessians(model: nn.Module, linears: Dict[str, nn.Linear], ids: torch.Tensor,
                     batch_size: int = 8, device: Optional[str] = None
                     ) -> Dict[str, torch.Tensor]:
    """Run the DENSE model over `ids` and accumulate the input second-moment
    matrix of each layer in `linears` (float32, accumulated on `device`, returned on CPU).
    Only the decoder stack is executed (no lm_head), which saves a lot of time."""
    device = device or next(model.parameters()).device
    H = {n: torch.zeros(l.in_features, l.in_features, dtype=torch.float32, device=device)
         for n, l in linears.items()}
    count = {n: 0 for n in linears}

    def make_hook(n: str):
        def hook(_mod, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            H[n].addmm_(x.t(), x)
            count[n] += x.shape[0]
        return hook

    handles = [l.register_forward_pre_hook(make_hook(n)) for n, l in linears.items()]
    body = adapter_for(model).body(model)
    try:
        for i in range(0, ids.shape[0], batch_size):
            body(input_ids=ids[i:i + batch_size].to(device).long(), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    out = {}
    for n in list(H):
        out[n] = H[n].div_(max(count[n], 1)).cpu()
        del H[n]
    return out


# =============================================================================
# Run-time layer swapping
# =============================================================================

class HybridLinear(nn.Module):
    """Drop-in replacement for an nn.Linear that can run in one of three modes:

        dense : y = x W^T + b                          (original weights, untouched)
        prune : y = x[..., idx] W_keep^T + b           (OBS-compensated kept columns)
        svd   : y = (x B^T) A^T + b                    (whitened low-rank factors)

    so the compressed modes really do fewer MACs than the dense one.
    """

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.mode = "dense"
        self._idx = self._w = self._a = self._b = None

    def set_dense(self):
        self.mode = "dense"
        self._idx = self._w = self._a = self._b = None

    def set_prune(self, idx: torch.Tensor, weight: torch.Tensor):
        self.mode, self._idx, self._w = "prune", idx, weight
        self._a = self._b = None

    def set_svd(self, a: torch.Tensor, b: torch.Tensor):
        self.mode, self._a, self._b = "svd", a, b
        self._idx = self._w = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = self.base.bias
        if self.mode == "dense":
            return F.linear(x, self.base.weight, bias)
        if self.mode == "prune":
            return F.linear(x.index_select(-1, self._idx), self._w, bias)
        return F.linear(F.linear(x, self._b), self._a, bias)


class ModelCompressor:
    """Wraps every searched layer of `model` in a HybridLinear and applies a list
    of database entries (one per module) to it.  Only layers whose entry changed
    since the previous call are touched, which keeps fitness evaluations cheap."""

    def __init__(self, model: nn.Module, specs: Sequence[ModuleSpec], hf_paths: Sequence[str]):
        self.model, self.specs = model, list(specs)
        self.layers: List[HybridLinear] = []
        self._parents: List[Tuple[nn.Module, str]] = []
        for spec, path in zip(specs, hf_paths):
            parent_path, attr = path.rsplit(".", 1)
            parent = model.get_submodule(parent_path)
            lin = getattr(parent, attr)
            if isinstance(lin, HybridLinear):
                hl = lin
            else:
                if (lin.out_features, lin.in_features) != (spec.d_out, spec.d_in):
                    raise ValueError(f"{path}: model layer is {lin.out_features}x{lin.in_features}, "
                                     f"database expects {spec.d_out}x{spec.d_in}")
                hl = HybridLinear(lin)
                setattr(parent, attr, hl)
            self.layers.append(hl)
            self._parents.append((parent, attr))
        self.current: List[Tuple[str, int]] = [("dense", 0)] * len(self.layers)
        self.set_dense()

    def set_dense(self):
        for hl in self.layers:
            hl.set_dense()
        self.current = [("dense", 0)] * len(self.layers)

    def apply(self, entries: Sequence[DBEntry], db: "HybridDatabase"):
        if len(entries) != len(self.layers):
            raise ValueError("one entry per module is required")
        for i, e in enumerate(entries):
            key = (e.operator, e.level)
            if self.current[i] == key:
                continue
            hl = self.layers[i]
            if e.operator == "dense":
                hl.set_dense()
            else:
                w = hl.base.weight
                p = db.payload(e.module, e.operator, e.level)
                if e.operator == "prune":
                    hl.set_prune(p["idx"].to(w.device).long(),
                                 p["weight"].to(w.device, w.dtype).contiguous())
                else:
                    hl.set_svd(p["A"].to(w.device, w.dtype).contiguous(),
                               p["B"].to(w.device, w.dtype).contiguous())
            self.current[i] = key

    def restore(self):
        """Remove the wrappers and put the original nn.Linear modules back."""
        for hl, (parent, attr) in zip(self.layers, self._parents):
            setattr(parent, attr, hl.base)


# =============================================================================
# Fitness: one-shot KL(dense || compressed) on held-out sequences
# =============================================================================

class KLFitness:
    """Mean per-token KL(P_dense || P_compressed) over fixed held-out sequences.

    The dense model's log-probabilities are computed once and cached (float16,
    on `cache_device`); each evaluation applies the entries to the model and runs
    one forward pass per batch.  No fine-tuning, no gradients."""

    def __init__(self, model: nn.Module, compressor: ModelCompressor, db: "HybridDatabase",
                 ids: torch.Tensor, batch_size: int = 4, cache_device: Optional[str] = None):
        self.model, self.compressor, self.db = model, compressor, db
        self.device = next(model.parameters()).device
        self.ids = ids.long()
        self.bs = batch_size
        self.n_tokens = int(self.ids.numel())
        self.n_calls = 0
        cache_device = cache_device or str(self.device)

        compressor.set_dense()
        self.ref: List[torch.Tensor] = []
        with torch.no_grad():
            for b in self._batches():
                lp = F.log_softmax(self.model(input_ids=b, use_cache=False).logits.float(), dim=-1)
                self.ref.append(lp.to(torch.float16).to(cache_device))
        # With the dense configuration the KL is 0 up to float16 rounding of the cache.
        self.noise_floor = self._kl()

    def _batches(self):
        for i in range(0, self.ids.shape[0], self.bs):
            yield self.ids[i:i + self.bs].to(self.device)

    @torch.no_grad()
    def _kl(self) -> float:
        total = 0.0
        for b, ref in zip(self._batches(), self.ref):
            lp = F.log_softmax(self.model(input_ids=b, use_cache=False).logits.float(), dim=-1)
            total += F.kl_div(lp, ref.to(self.device).float(), reduction="sum", log_target=True).item()
        kl = total / self.n_tokens
        return kl if math.isfinite(kl) else float("inf")

    def __call__(self, entries: Sequence[DBEntry]) -> float:
        self.n_calls += 1
        self.compressor.apply(entries, self.db)
        return self._kl()


@torch.no_grad()
def perplexity(model: nn.Module, ids: torch.Tensor, batch_size: int = 4) -> float:
    device = next(model.parameters()).device
    nll, n = 0.0, 0
    for i in range(0, ids.shape[0], batch_size):
        b = ids[i:i + batch_size].to(device).long()
        logits = model(input_ids=b, use_cache=False).logits.float()
        nll += F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                               b[:, 1:].reshape(-1), reduction="sum").item()
        n += b[:, 1:].numel()
    return math.exp(nll / n)