"""Architecture-independent database units and the adapter protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class BlockSpec:
    """One searchable block of one decoder layer.

    Attention block: q_proj + o_proj (k_proj/v_proj stay dense).
    MLP block: gate_proj + up_proj + down_proj (compressed jointly).
    """

    name: str
    block_type: str                       # "attention" | "mlp"
    matrices: tuple[str, ...]
    dense_macs: int                       # contract number, not measured
    layer: int = -1

    @property
    def allowed_ops(self) -> tuple[str, ...]:
        return ("prune", "svd")


@dataclass
class BlockEntry:
    """One precomputed block candidate."""

    block: str
    block_type: str
    operator: str                         # dense | prune | svd
    rung: int                             # index in the configured ladder (0 = dense)
    actual_macs: int                      # from the executable shapes
    base_macs: int
    params: dict[str, int] = field(default_factory=dict)
    proxy_error: float = 0.0              # diagnostic only, measured on diag
    proxy_error_block: float | None = None  # executed block-output error (audit H1)

    @property
    def block_reduction(self) -> float:
        return 1.0 - self.actual_macs / self.base_macs

    @property
    def key(self) -> tuple[str, int]:
        return (self.operator, self.rung)


class ModelAdapter(Protocol):
    """The interface the database and search rely on."""

    dims: object
    blocks: list[BlockSpec]

    def validate(self) -> str: ...
    def collect_covariances(self, ids, batch_size: int = 8, device: str | None = None) -> dict: ...
    def load_splits(self, tokenizer, cfg) -> dict: ...
