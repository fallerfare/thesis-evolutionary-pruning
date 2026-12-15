"""Qwen2.5 adapter: blocks, covariances, splits, and the D1 attention path.

The attention execution path is deliberately narrow: dense and SVD modes
delegate to the unmodified Hugging Face ``Qwen2Attention.forward``.  Pruned
attention replaces the uniform ``repeat_kv`` expansion with an explicit
original-query-to-KV gather and then calls the installed HF
``eager_attention_forward`` primitive, preserving RoPE, masks, and the cache.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import contract
from ..config import Config
from .base import BlockEntry, BlockSpec


# =============================================================================
# Loading and data
# =============================================================================

def load_model(model_id: str, device: str = "cuda", dtype: str = "bfloat16",
               revision: str | None = None) -> nn.Module:
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM

    td = getattr(torch, dtype)
    key = "dtype" if Version(transformers.__version__) >= Version("4.56.0") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, **{key: td})
    model.config.use_cache = False
    model.eval().requires_grad_(False)
    return model.to(device)


def load_tokenizer(model_id: str, revision: str | None = None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id, revision=revision)


def _windows(ids: torch.Tensor, seq_len: int) -> torch.Tensor:
    n = ids.numel() // seq_len
    return ids[: n * seq_len].view(n, seq_len)


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()[:16]


def load_splits(tokenizer, cfg: Config) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Build disjoint cov / fitness / test token windows.

    ``cov`` and ``fitness`` come from disjoint windows of the training stream
    (assigned through one permutation); ``test`` comes from the held-out test
    stream and is never touched by the build, the search, or target selection.
    Local reconstruction diagnostics are measured on the first windows of
    ``cov`` and are in-sample by construction.
    """
    cal = cfg.calibration
    source, seq_len = cal["source"], int(cal["seq_len"])
    # The test context is independent of the calibration context: segmentation of the
    # held-out stream is a reporting choice (2,048 tokens is the field's comparable
    # length), not a property of how the covariance was estimated.  Defaults to
    # ``seq_len`` so existing builds hash and behave exactly as before.
    test_seq_len = int(cal.get("test_seq_len", seq_len))
    n_cov = int(cal["n_cov"])
    n_fit, n_test = int(cal["n_fitness"]), int(cal["n_test"])
    seed = int(cal.get("split_seed", 0))

    def tok(text: str) -> torch.Tensor:
        return tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

    if source == "wikitext2":
        from datasets import load_dataset

        def get(split):
            try:
                return load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
            except Exception:  # older datasets / mirrors
                return load_dataset("wikitext", "wikitext-2-raw-v1", split=split)

        train_tokens = tok("\n\n".join(get("train")["text"]))
        test_tokens = tok("\n\n".join(get("test")["text"]))
        train_name, test_name = "wikitext2-train", "wikitext2-test"
    else:
        text = Path(source).read_text(encoding="utf-8")
        ids = tok(text)
        cut = int(0.9 * ids.numel())
        train_tokens, test_tokens = ids[:cut], ids[cut:]
        train_name = test_name = str(source)

    train = _windows(train_tokens, seq_len)
    test = _windows(test_tokens, test_seq_len)
    need_train = n_cov + n_fit
    if train.shape[0] < need_train:
        raise ValueError(f"{train_name}: only {train.shape[0]} windows of {seq_len} tokens; "
                         f"need {need_train} for cov+fitness.")
    if test.shape[0] < n_test:
        raise ValueError(f"{test_name}: only {test.shape[0]} windows of {test_seq_len} tokens; "
                         f"need {n_test}.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(train.shape[0])
    idx_cov = perm[:n_cov]
    idx_fit = perm[n_cov:need_train]
    idx_test = np.arange(n_test)

    def take(stream, idx):
        return torch.stack([stream[int(i)] for i in idx]).to(torch.int32).contiguous()

    splits = {
        "cov": take(train, idx_cov),
        "fitness": take(train, idx_fit),
        "test": take(test, idx_test),
    }
    meta = {
        "source": source,
        "seq_len": seq_len,
        "test_seq_len": test_seq_len,
        "streams": {"train": train_name, "test": test_name},
        "windows": {"cov": [int(i) for i in idx_cov],
                    "fitness": [int(i) for i in idx_fit],
                    "test": [int(i) for i in idx_test]},
        "checksums": {k: _sha(v) for k, v in splits.items()},
        "counts": {k: int(v.shape[0]) for k, v in splits.items()},
        "block_error": {
            "split": "cov",
            "windows": [int(i) for i in idx_cov[:contract.BLOCK_ERROR_WINDOWS]],
            "in_sample": True,
        },
    }
    assigned = [int(i) for i in idx_cov] + [int(i) for i in idx_fit]
    assert len(set(assigned)) == need_train
    return splits, meta


# =============================================================================
# Adapter: blocks, MAC validation, covariance collection
# =============================================================================

class Qwen2Adapter:
    def __init__(self, model: nn.Module, cfg: Config):
        self.model = model
        self.cfg = cfg
        self.dims = contract.ModelDims.from_config(model.config)
        declared = getattr(cfg, "dims", None)
        if declared is not None and declared != self.dims:
            raise ValueError(f"config model.dims {declared.as_dict()} does not match the loaded "
                             f"checkpoint {self.dims.as_dict()}")
        model_meta = getattr(cfg, "model", None) or {}
        self.dims.validate_for_model(str(model_meta.get("id", "")),
                                     allow_unknown=bool(model_meta.get("allow_unknown_dims", False)))
        self.layers = cfg.layers if cfg.layers is not None else list(range(self.dims.layers))
        self.blocks = self._discover()

    def _discover(self) -> List[BlockSpec]:
        blocks: List[BlockSpec] = []
        for l, layer in enumerate(self.model.model.layers):
            if l not in self.layers:
                continue
            attn, mlp = layer.self_attn, layer.mlp
            if list(attn.q_proj.weight.shape) != [self.dims.q_heads * self.dims.head_dim, self.dims.hidden]:
                raise ValueError(f"layer {l}: unexpected q_proj shape {tuple(attn.q_proj.weight.shape)}")
            if list(attn.o_proj.weight.shape) != [self.dims.hidden, self.dims.q_heads * self.dims.head_dim]:
                raise ValueError(f"layer {l}: unexpected o_proj shape {tuple(attn.o_proj.weight.shape)}")
            if list(attn.k_proj.weight.shape) != [self.dims.kv_heads * self.dims.head_dim, self.dims.hidden]:
                raise ValueError(f"layer {l}: unexpected k_proj shape {tuple(attn.k_proj.weight.shape)}")
            if list(mlp.gate_proj.weight.shape) != [self.dims.intermediate, self.dims.hidden]:
                raise ValueError(f"layer {l}: unexpected gate_proj shape")
            blocks.append(BlockSpec(f"L{l:02d}.attention", "attention", ("q_proj", "o_proj"),
                                    self.dims.attention_block, l))
            blocks.append(BlockSpec(f"L{l:02d}.mlp", "mlp", ("gate_proj", "up_proj", "down_proj"),
                                    self.dims.mlp_block, l))
        expected = 2 * len(self.layers)
        if len(blocks) != expected:
            raise ValueError(f"expected {expected} blocks, discovered {len(blocks)}")
        return blocks

    def validate(self) -> str:
        attn = sum(b.dense_macs for b in self.blocks if b.block_type == "attention")
        mlp = sum(b.dense_macs for b in self.blocks if b.block_type == "mlp")
        total = attn + mlp
        lines = [
            f"Qwen2Adapter: {len(self.blocks)} blocks in {len(self.layers)} layers",
            f"  attention blocks {attn:,} MACs ({len(self.layers)} x {self.dims.attention_block:,})",
            f"  MLP blocks       {mlp:,} MACs ({len(self.layers)} x {self.dims.mlp_block:,})",
            f"  target blocks    {total:,} MACs",
            f"  lm_head          {self.dims.lm_head:,} MACs",
            f"  whole model      {self.dims.whole_model:,} MACs",
        ]
        assert total == self.dims.layers * self.dims.layer_macs
        assert total + self.dims.lm_head == self.dims.whole_model
        return "\n".join(lines)

    # -- covariance collection --------------------------------------------
    SPACES = ("layer_input", "mlp_input", "o_input", "intermediate")

    @torch.no_grad()
    def collect_covariances(self, ids: torch.Tensor, batch_size: int = 8,
                            device: str | None = None,
                            layers: Sequence[int] | None = None) -> Dict[str, torch.Tensor]:
        """One dense pass collecting the four distinct input spaces per layer.

        layer_input  (hidden)        : q OBS/SVD        -- post-``input_layernorm`` input
        mlp_input    (hidden)        : gate, up OBS/SVD -- post-``post_attention_layernorm`` input
        o_input      (hidden)        : o OBS/SVD
        intermediate (intermediate)  : down OBS/SVD

        ``mlp_input`` has the same width as ``layer_input`` but is a different
        distribution (it is the attention output added to the residual, then
        normalised).  Using ``layer_input`` for ``gate``/``up`` -- whitening and
        scoring them against the attention-input covariance -- is a silent
        mismatch that the dimension check cannot catch (audit C1).

        Accumulators are float32 on the CPU, filled from a single GPU scratch
        set that every layer reuses and that is flushed when the layer's forward
        returns.  Holding one Gram matrix per layer on the GPU instead costs
        28 x 8960^2 x 4 B = 9 GB for a 1.5B model, which cannot fit an 8 GB
        card; here peak VRAM is one layer's worth (~0.35 GB) plus the model, and
        ``layers`` bounds the CPU side per call.
        """
        device = device or next(self.model.parameters()).device
        layers = list(self.layers if layers is None else layers)
        widths = {"layer_input": self.dims.hidden, "mlp_input": self.dims.hidden,
                  "o_input": self.dims.hidden, "intermediate": self.dims.intermediate}
        acc: Dict[str, torch.Tensor] = {}
        counts: Dict[str, int] = {}
        for l in layers:
            for space in self.SPACES:
                key = f"L{l:02d}.{space}"
                acc[key] = torch.zeros(widths[space], widths[space], dtype=torch.float32)
                counts[key] = 0
        scratch: Dict[str, torch.Tensor] = {}   # one GPU buffer per space, reused per layer

        def hook(space: str, key: str):
            width = widths[space]

            def fn(_mod, args):
                x = args[0].detach()
                if x.shape[-1] != width:
                    raise ValueError(f"{key}: activation width {x.shape[-1]} != {width}; "
                                     "a covariance would silently be built in the wrong space")
                x = x.reshape(-1, width).float()
                buf = scratch.get(space)
                if buf is None or buf.device != x.device:
                    buf = torch.zeros(width, width, dtype=torch.float32, device=x.device)
                    scratch[space] = buf
                buf.addmm_(x.t(), x)
                counts[key] += x.shape[0]
            return fn

        def flush(layer: int):
            def fn(_mod, _args, _out):
                for space in self.SPACES:
                    buf = scratch.get(space)
                    if buf is not None:
                        acc[f"L{layer:02d}.{space}"].add_(buf.cpu())
                        buf.zero_()
            return fn

        handles = []
        for l in layers:
            layer = self.model.model.layers[l]
            handles.append(layer.self_attn.q_proj.register_forward_pre_hook(
                hook("layer_input", f"L{l:02d}.layer_input")))
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(
                hook("o_input", f"L{l:02d}.o_input")))
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(
                hook("intermediate", f"L{l:02d}.intermediate")))
            # gate_proj's input is the MLP input (the output of
            # post_attention_layernorm); up_proj receives the same tensor.
            handles.append(layer.mlp.gate_proj.register_forward_pre_hook(
                hook("mlp_input", f"L{l:02d}.mlp_input")))
            handles.append(layer.register_forward_hook(flush(l)))
        body = getattr(self.model, "model", self.model)
        try:
            for i in range(0, ids.shape[0], batch_size):
                body(input_ids=ids[i:i + batch_size].to(device).long(), use_cache=False)
        finally:
            for h in handles:
                h.remove()

        return {key: (h / max(counts[key], 1)) for key, h in acc.items()}


# =============================================================================
# Block execution: SVD linear, pruned attention, compressor
# =============================================================================

class SVDLinear(nn.Module):
    """y = x B^T A^T + b, executing r(m+n) MACs instead of mn."""

    def __init__(self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        self.register_buffer("a", a.contiguous(), persistent=False)
        self.register_buffer("b", b.contiguous(), persistent=False)
        if bias is None:
            self.register_buffer("bias", None)
        else:
            self.register_buffer("bias", bias.contiguous(), persistent=False)
        self.out_features, self.in_features = a.shape[0], b.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.b), self.a, self.bias)


def query_to_kv_map(dims: contract.ModelDims, kept_q_heads: Sequence[int]) -> List[int]:
    """Original query-head identity -> original KV-head identity."""
    if dims.q_heads % dims.kv_heads != 0:
        raise ValueError("explicit mapping assumes evenly divisible query/KV heads")
    group = dims.q_heads // dims.kv_heads
    mapping = [int(h) // group for h in kept_q_heads]
    if any(m >= dims.kv_heads for m in mapping):
        raise ValueError("invalid query-to-KV mapping")
    if set(mapping) != set(range(dims.kv_heads)):
        raise ValueError("every KV head must retain at least one query head")
    return mapping


class _AttnShim:
    """Carries the attributes HF's attention interface reads."""

    def __init__(self, training: bool = False, is_causal: bool = True, layer_idx: int = 0):
        self.num_key_value_groups = 1
        self.training = training
        self.is_causal = is_causal
        self.layer_idx = layer_idx


def _causal_mask(q_len: int, kv_len: int, dtype, device):
    if q_len == 1:
        return None
    minval = torch.finfo(dtype).min
    allowed = torch.tril(torch.ones(q_len, kv_len, dtype=torch.bool, device=device),
                         diagonal=kv_len - q_len)
    return torch.where(allowed, torch.zeros((), dtype=dtype, device=device),
                       torch.tensor(minval, dtype=dtype, device=device))[None, None]


class SearchedAttention(nn.Module):
    """Dense/SVD delegate to stock HF; prune uses the explicit KV gather."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.mode = "dense"
        self._q_weight = None
        self._q_bias = None
        self._o_weight = None
        self._kv_map = None
        self._interface = None

    def __getattr__(self, name):
        # Expose config / layer_idx / head_dim / scaling and anything else the
        # surrounding HF code may read.  `base` lives in _modules (nn.Module).
        modules = object.__getattribute__(self, "_modules")
        if name == "base":
            if "base" in modules:
                return modules["base"]
            raise AttributeError(name)
        base = modules.get("base")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)

    @property
    def layer_idx(self) -> int:
        return self.base.layer_idx

    @property
    def head_dim(self) -> int:
        return self.base.head_dim

    @property
    def scaling(self) -> float:
        return self.base.scaling

    @property
    def sliding_window(self):
        return getattr(self.base, "sliding_window", None)

    def set_dense(self):
        self.mode = "dense"
        self._q_weight = self._q_bias = self._o_weight = self._kv_map = None

    def set_prune(self, q_weight: torch.Tensor, q_bias: torch.Tensor | None,
                  o_weight: torch.Tensor, kv_map: Sequence[int]):
        self.mode = "prune"
        self._q_weight = q_weight
        self._q_bias = q_bias
        self._o_weight = o_weight
        self._kv_map = torch.tensor(list(kv_map), dtype=torch.long, device=q_weight.device)

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_values=None, use_cache=None, position_embeddings=None, **kwargs):
        if self.mode != "prune":
            return self.base(hidden_states=hidden_states, attention_mask=attention_mask,
                             position_ids=position_ids, past_key_values=past_key_values,
                             use_cache=use_cache, position_embeddings=position_embeddings,
                             **kwargs)
        base = self.base
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, base.head_dim)
        query = F.linear(hidden_states, self._q_weight, self._q_bias).view(hidden_shape).transpose(1, 2)
        key = F.linear(hidden_states, base.k_proj.weight, base.k_proj.bias).view(hidden_shape).transpose(1, 2)
        value = F.linear(hidden_states, base.v_proj.weight, base.v_proj.bias).view(hidden_shape).transpose(1, 2)
        if position_embeddings is None:
            raise ValueError("SearchedAttention expects HF position_embeddings")
        cos, sin = position_embeddings
        query, key = _apply_rotary(query, key, cos, sin)
        if past_key_values is not None:
            key, value = past_key_values.update(key, value, base.layer_idx)
        key = key.index_select(1, self._kv_map)
        value = value.index_select(1, self._kv_map)
        if attention_mask is None:
            attention_mask = _causal_mask(query.shape[2], key.shape[2], query.dtype, query.device)
        if self._interface is None:
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
            self._interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                base.config._attn_implementation, _eager_attention)
        shim = _AttnShim(base.training, is_causal=getattr(base, "is_causal", True),
                         layer_idx=base.layer_idx)
        attn_output, attn_weights = self._interface(
            shim, query, key, value, attention_mask,
            dropout=0.0 if not base.training else base.attention_dropout,
            scaling=base.scaling, sliding_window=self.sliding_window, **kwargs)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        out = F.linear(attn_output, self._o_weight, None)
        return out, attn_weights


def _apply_rotary(q, k, cos, sin):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    return apply_rotary_pos_emb(q, k, cos, sin)


def _eager_attention(shim, q, k, v, mask, **kwargs):
    from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward
    return eager_attention_forward(shim, q, k, v, mask, **kwargs)


class Qwen2BlockCompressor:
    """Applies whole block candidates (attention or MLP) to the dense model.

    Original modules are retained and restored for the dense candidate, so the
    dense reference forward is the unmodified Hugging Face path.
    """

    def __init__(self, model: nn.Module, adapter: Qwen2Adapter):
        self.model = model
        self.adapter = adapter
        self.blocks = adapter.blocks
        self.index = {b.name: i for i, b in enumerate(self.blocks)}
        self._orig_mlp: Dict[int, dict] = {}
        self._orig_attn: Dict[int, nn.Module] = {}
        self._wrappers: Dict[int, SearchedAttention] = {}
        self.current: List[Tuple[str, int]] = [("dense", 0)] * len(self.blocks)
        for b in self.blocks:
            layer = model.model.layers[b.layer]
            if b.block_type == "mlp":
                self._orig_mlp[b.layer] = {"gate_proj": layer.mlp.gate_proj,
                                           "up_proj": layer.mlp.up_proj,
                                           "down_proj": layer.mlp.down_proj}
            else:
                self._orig_attn[b.layer] = layer.self_attn
                self._wrappers[b.layer] = SearchedAttention(layer.self_attn).to(
                    next(model.parameters()).device)
        self.set_dense()

    # -- module construction ----------------------------------------------
    def _linear(self, weight: torch.Tensor, bias: torch.Tensor | None) -> nn.Linear:
        out_f, in_f = weight.shape
        mod = nn.Linear(in_f, out_f, bias=bias is not None,
                        device=weight.device, dtype=weight.dtype)
        with torch.no_grad():
            mod.weight.copy_(weight)
            if bias is not None:
                mod.bias.copy_(bias)
        return mod

    def _set_mlp_prune(self, layer: int, payload: dict):
        mlp = self.model.model.layers[layer].mlp
        orig = self._orig_mlp[layer]["gate_proj"]
        dev, dt = orig.weight.device, orig.weight.dtype
        mlp.gate_proj = self._linear(payload["gate_weight"].to(dev, dt), None)
        mlp.up_proj = self._linear(payload["up_weight"].to(dev, dt), None)
        mlp.down_proj = self._linear(payload["down_weight"].to(dev, dt), None)

    def _set_mlp_svd(self, layer: int, payload: dict):
        mlp = self.model.model.layers[layer].mlp
        orig = self._orig_mlp[layer]["gate_proj"]
        dev, dt = orig.weight.device, orig.weight.dtype
        mlp.gate_proj = SVDLinear(payload["gate_proj.A"].to(dev, dt),
                                  payload["gate_proj.B"].to(dev, dt), None)
        mlp.up_proj = SVDLinear(payload["up_proj.A"].to(dev, dt),
                                payload["up_proj.B"].to(dev, dt), None)
        mlp.down_proj = SVDLinear(payload["down_proj.A"].to(dev, dt),
                                  payload["down_proj.B"].to(dev, dt), None)

    def _restore_mlp(self, layer: int):
        mlp = self.model.model.layers[layer].mlp
        for name, mod in self._orig_mlp[layer].items():
            setattr(mlp, name, mod)

    def _restore_attn(self, layer: int):
        layer_mod = self.model.model.layers[layer]
        layer_mod.self_attn = self._orig_attn[layer]
        base = self._orig_attn[layer]
        q, o = getattr(base, "_orig_q", None), getattr(base, "_orig_o", None)
        if q is not None:
            base.q_proj, base.o_proj = q, o
        wrapper = self._wrappers[layer]
        wrapper.set_dense()

    def _ensure_wrapper(self, layer: int) -> SearchedAttention:
        layer_mod = self.model.model.layers[layer]
        if not isinstance(layer_mod.self_attn, SearchedAttention):
            layer_mod.self_attn = self._wrappers[layer]
        return self._wrappers[layer]

    def _set_attention_prune(self, layer: int, payload: dict):
        wrapper = self._ensure_wrapper(layer)
        base = wrapper.base
        self._restore_attn_modules_if_svd(base)
        dev, dt = base.k_proj.weight.device, base.k_proj.weight.dtype
        wrapper.set_prune(payload["q_weight"].to(dev, dt),
                          None if payload.get("q_bias") is None else payload["q_bias"].to(dev, dt),
                          payload["o_weight"].to(dev, dt),
                          payload["query_to_kv"])

    def _restore_attn_modules_if_svd(self, base: nn.Module):
        if not hasattr(base, "_orig_q"):
            base._orig_q, base._orig_o = base.q_proj, base.o_proj

    def _set_attention_svd(self, layer: int, payload: dict):
        base = self._wrappers[layer].base
        self._restore_attn_modules_if_svd(base)
        orig_q = getattr(base, "_orig_q", base.q_proj)
        device, dtype = orig_q.weight.device, orig_q.weight.dtype
        qb = orig_q.bias
        base.q_proj = SVDLinear(payload["q_proj.A"].to(device, dtype),
                                payload["q_proj.B"].to(device, dtype),
                                None if qb is None else qb.detach().clone())
        base.o_proj = SVDLinear(payload["o_proj.A"].to(device, dtype),
                                payload["o_proj.B"].to(device, dtype), None)
        layer_mod = self.model.model.layers[layer]
        layer_mod.self_attn = base
        self._wrappers[layer].set_dense()

    # -- public API --------------------------------------------------------
    def set_dense(self):
        for b in self.blocks:
            layer = b.layer
            if b.block_type == "mlp":
                self._restore_mlp(layer)
            else:
                self._restore_attn(layer)
        self.current = [("dense", 0)] * len(self.blocks)

    def apply(self, entries: Sequence[BlockEntry], db):
        if len(entries) != len(self.blocks):
            raise ValueError("one entry per block is required")
        for i, e in enumerate(entries):
            if self.current[i] == e.key:
                continue
            b = self.blocks[i]
            if e.operator == "dense":
                if b.block_type == "mlp":
                    self._restore_mlp(b.layer)
                else:
                    self._restore_attn(b.layer)
            else:
                payload = db.payload(b.name, e.operator, e.rung)
                if b.block_type == "mlp":
                    (self._set_mlp_prune if e.operator == "prune" else self._set_mlp_svd)(b.layer, payload)
                else:
                    (self._set_attention_prune if e.operator == "prune"
                     else self._set_attention_svd)(b.layer, payload)
            self.current[i] = e.key


# =============================================================================
# Search fitness: KL(dense || compressed) on the fitness split
# =============================================================================

class KLFitness:
    """Mean per-token KL over fixed fitness sequences; dense log-probs cached.

    ``cache=False`` streams the dense reference in token chunks instead of
    storing it: at 65,536 tokens the float16 cache is 19.9 GB, which does not
    fit the machine, while one chunk of ``chunk_tokens`` tokens is a few GB.
    The trade is one extra dense forward per evaluation (the reference is
    recomputed for every candidate rather than reused).
    """

    def __init__(self, model: nn.Module, compressor: Qwen2BlockCompressor, db,
                 ids: torch.Tensor, batch_size: int = 4, cache_device: str | None = None,
                 cache_dtype: str = "float16", cache: bool = True,
                 chunk_tokens: int = 8192, dense_roundoff: float | None = None):
        self.model, self.compressor, self.db = model, compressor, db
        self.device = next(model.parameters()).device
        self.ids = ids.long()
        self.bs = batch_size
        self.n_tokens = int(self.ids.numel())
        self.n_calls = 0
        cache_device = cache_device or str(self.device)
        self.cache_dtype = getattr(torch, cache_dtype)
        self.dense_cache = bool(cache)
        self.cache_device = cache_device
        self.chunk_tokens = max(int(chunk_tokens), int(self.ids.shape[1]))
        self.timings = []
        self.last_timings = {}
        self.ref: List[torch.Tensor] = []
        if self.dense_cache:
            compressor.set_dense()
            with torch.no_grad():
                for b in self._batches():
                    lp = F.log_softmax(self.model(input_ids=b, use_cache=False).logits, dim=-1,
                                       dtype=torch.float32)
                    self.ref.append(lp.to(self.cache_dtype).to(cache_device))
            # V19: this is float round-off of the dense-vs-dense KL that should
            # be 0 — ~6.5e-6 here, against a paired bootstrap SE ~700x larger.
            # It is not a statistical "noise floor" and must not be quoted as one.
            self.dense_roundoff = self._kl()
        else:
            # Dense-vs-dense KL is 0 by construction; a streamed object cannot
            # measure it without two extra forwards, so the caller passes the
            # value from the cached object on the same model and token split.
            self.dense_roundoff = (float(dense_roundoff) if dense_roundoff is not None
                                   else float("nan"))

    def _batches_of(self, ids: torch.Tensor):
        for i in range(0, ids.shape[0], self.bs):
            yield ids[i:i + self.bs].to(self.device)

    def _batches(self):
        yield from self._batches_of(self.ids)

    @torch.no_grad()
    def _kl(self) -> float:
        total = 0.0
        for b, ref in zip(self._batches(), self.ref):
            # dtype= upcasts inside log_softmax; logits.float() materialises a
            # second full-size buffer and cost 3.4x the time at this vocab size
            lp = F.log_softmax(self.model(input_ids=b, use_cache=False).logits, dim=-1,
                               dtype=torch.float32)
            total += F.kl_div(lp, ref.to(self.device).float(), reduction="sum", log_target=True).item()
        kl = total / self.n_tokens
        return kl if math.isfinite(kl) else float("inf")

    @torch.no_grad()
    def _kl_stream(self, entries: Sequence[BlockEntry]) -> float:
        """Same estimator, dense reference rebuilt per chunk and discarded."""
        total = 0.0
        step = max(1, self.chunk_tokens // int(self.ids.shape[1]))
        for c0 in range(0, self.ids.shape[0], step):
            chunk = self.ids[c0:c0 + step]
            ref: List[torch.Tensor] = []
            self.compressor.set_dense()
            for b in self._batches_of(chunk):
                # keep the streamed reference on the cache device, like the full
                # cache: on an 8 GB card a 16,384-token GPU reference plus the
                # float32 logits of the compressed pass does not fit
                ref.append(F.log_softmax(self.model(input_ids=b, use_cache=False).logits,
                                         dim=-1, dtype=torch.float32)
                           .to(self.cache_dtype).to(self.cache_device))
            self.compressor.apply(entries, self.db)
            for b, r in zip(self._batches_of(chunk), ref):
                lp = F.log_softmax(self.model(input_ids=b, use_cache=False).logits, dim=-1,
                                   dtype=torch.float32)
                total += F.kl_div(lp, r.to(self.device).float(), reduction="sum",
                                  log_target=True).item()
            ref.clear()
            # hand the transient buffers back: under WDDM a reserved pool that
            # grows to the card limit makes the driver page, which costs 4-5x
            torch.cuda.empty_cache()
        kl = total / self.n_tokens
        return kl if math.isfinite(kl) else float("inf")

    def __call__(self, entries: Sequence[BlockEntry]) -> float:
        import time
        self.n_calls += 1
        t0 = time.perf_counter()
        if self.dense_cache:
            self.compressor.apply(entries, self.db)
            t1 = time.perf_counter()
            kl = self._kl()
            t2 = time.perf_counter()
            self.last_timings = {"apply_s": t1 - t0, "forward_kl_s": t2 - t1}
        else:
            kl = self._kl_stream(entries)
            self.last_timings = {"stream_s": time.perf_counter() - t0}
        self.timings.append(self.last_timings)
        return kl
