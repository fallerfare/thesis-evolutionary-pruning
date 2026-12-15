"""Run the architecture-only MAC feasibility study with Python's standard library.

Every geometry is described by the same tuple of dimensions that
:mod:`evohybrid.contract` uses, so the study can be regenerated for any
registered model (``--model qwen2.5-1.5b``).
"""
import argparse
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import reduce
from itertools import product
import json
from math import gcd
from pathlib import Path


@dataclass(frozen=True)
class Geometry:
    model_id: str
    layers: int
    hidden: int
    mlp: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int


GEOMETRIES = {
    "qwen2.5-0.5b": Geometry("Qwen/Qwen2.5-0.5B", 24, 896, 4864, 14, 2, 64, 151936),
    "qwen2.5-1.5b": Geometry("Qwen/Qwen2.5-1.5B", 28, 1536, 8960, 12, 2, 128, 151936),
}

# Filled by configure(); the module defaults are the Qwen2.5-0.5B study.
MODEL_ID = "Qwen/Qwen2.5-0.5B"
LAYERS = 24
HIDDEN = 896
MLP = 4864
HEADS = 14
KV_HEADS = 2
HEAD_DIM = 64
VOCAB = 151936
LM_HEAD = HIDDEN * VOCAB
ATTENTION = {
    "q": (HIDDEN, HEADS * HEAD_DIM),
    "k": (HIDDEN, KV_HEADS * HEAD_DIM),
    "v": (HIDDEN, KV_HEADS * HEAD_DIM),
    "o": (HEADS * HEAD_DIM, HIDDEN),
}
FEED_FORWARD = {"gate": (HIDDEN, MLP), "up": (HIDDEN, MLP), "down": (MLP, HIDDEN)}
DENSE = LAYERS * sum(i * o for i, o in (*ATTENTION.values(), *FEED_FORWARD.values()))
WHOLE = DENSE + LM_HEAD
# C69 (2026-12-13): the 40 % whole-model target was dropped from the experimental plan; the
# 30 % MLP retention floor (C62) and the seven-step ladder are the adopted configuration.
TARGETS = (10, 20, 30)
METHODS = {
    "OBS-only": ({"dense", "obs"}, {"dense", "obs"}),
    "SVD-only": ({"dense", "svd"}, {"dense", "svd"}),
    "Fixed rule": ({"dense", "svd"}, {"dense", "obs"}),
    "Evolutionary hybrid": ({"dense", "obs", "svd"},) * 2,
    "Random search": ({"dense", "obs", "svd"},) * 2,
}
UNIFORM = "Uniform allocation"


def configure(layers: int, hidden: int, mlp: int, heads: int, kv_heads: int,
              head_dim: int, vocab: int, model_id: str) -> None:
    """Set the geometry the module-level analysis works on."""
    global MODEL_ID, LAYERS, HIDDEN, MLP, HEADS, KV_HEADS, HEAD_DIM, VOCAB
    global LM_HEAD, ATTENTION, FEED_FORWARD, DENSE, WHOLE
    MODEL_ID, LAYERS, HIDDEN, MLP = model_id, layers, hidden, mlp
    HEADS, KV_HEADS, HEAD_DIM, VOCAB = heads, kv_heads, head_dim, vocab
    LM_HEAD = HIDDEN * VOCAB
    ATTENTION = {
        "q": (HIDDEN, HEADS * HEAD_DIM),
        "k": (HIDDEN, KV_HEADS * HEAD_DIM),
        "v": (HIDDEN, KV_HEADS * HEAD_DIM),
        "o": (HEADS * HEAD_DIM, HIDDEN),
    }
    FEED_FORWARD = {"gate": (HIDDEN, MLP), "up": (HIDDEN, MLP), "down": (MLP, HIDDEN)}
    DENSE = LAYERS * sum(i * o for i, o in (*ATTENTION.values(), *FEED_FORWARD.values()))
    WHOLE = DENSE + LM_HEAD


def percentage(saved, baseline=None):
    return 100 * saved / (WHOLE if baseline is None else baseline)


@dataclass(frozen=True)
class Candidate:
    operator: str
    rung: int
    projections: dict
    macs: int
    saved: int
    block_reduction_pct: float
    whole_reduction_pct: float
    structurally_valid: bool


def ladder(shapes, step, cap):
    attention = shapes is ATTENTION
    dense = sum(i * o for i, o in shapes.values())
    unit_count = HEADS if attention else MLP
    eligible = {"q", "o"} if attention else shapes.keys()
    eligible_macs = sum(i * o for name, (i, o) in shapes.items() if name in eligible)
    candidates = []
    for rung, removed in enumerate(range(0, min(unit_count - 1, unit_count * cap // 100) + 1, step)):
        operators = ("dense",) if rung == 0 else ("obs", "svd")
        for operator in operators:
            projections = {}
            macs = 0
            for name, (inputs, outputs) in shapes.items():
                rank = None
                if operator == "obs" and name in eligible:
                    remaining = (unit_count - removed) * (HEAD_DIM if attention else 1)
                    if name in {"o", "down"}:
                        inputs = remaining
                    else:
                        outputs = remaining
                if operator == "svd" and name in eligible:
                    reduction = Fraction(removed, unit_count)
                    rank = int((1 - reduction) * inputs * outputs / (inputs + outputs))
                    if not 0 < rank < min(inputs, outputs):
                        raise ValueError(f"Invalid rank {rank} for {name}")
                projections[name] = {"inputs": inputs, "outputs": outputs, "rank": rank}
                macs += inputs * outputs if rank is None else rank * (inputs + outputs)
            saved = dense - macs
            if operator != "dense" and saved < Fraction(removed * eligible_macs, unit_count):
                raise ValueError("Candidate exceeds its OBS-aligned MAC budget")
            candidates.append(Candidate(operator, rung, projections, macs, saved,
                                        percentage(saved, dense), percentage(saved), True))
    return candidates


def allocation_summary(saved, attention, mlp):
    return {
        "actual_macs": WHOLE - saved,
        "saved_macs": saved,
        "whole_reduction_pct": percentage(saved),
        "searched_reduction_pct": percentage(saved, DENSE),
        "allocation": {
            kind: [{"layers": [i for i, entry in enumerate(entries) if (entry.operator, entry.rung) == (op, rung)],
                    "operator": op, "rung": rung}
                   for op, rung in dict.fromkeys((c.operator, c.rung) for c in entries)]
            for kind, entries in (("attention", attention), ("mlp", mlp))
        },
    }


def analyze(attention, mlp):
    # Bit k encodes exactly k * quantum saved MACs. Each shift adds one block.
    quantum = reduce(gcd, (c.saved for c in attention + mlp))
    tables = {}
    choices_by_method = {}
    for method, (attn_ops, mlp_ops) in METHODS.items():
        choices = [[c for c in attention if c.operator in attn_ops]] * LAYERS
        choices += [[c for c in mlp if c.operator in mlp_ops]] * LAYERS
        if method == "Random search":
            tables[method] = tables["Evolutionary hybrid"]
            choices_by_method[method] = choices_by_method["Evolutionary hybrid"]
            continue
        prefixes = [1]
        for choices_at_block in choices:
            bits = 0
            for shift in {c.saved // quantum for c in choices_at_block}:
                bits |= prefixes[-1] << shift
            prefixes.append(bits)
        tables[method] = prefixes
        choices_by_method[method] = choices

    uniform = {}
    for a, m in product(attention, mlp):
        if a.rung == m.rung:
            uniform.setdefault(LAYERS * (a.saved + m.saved) // quantum, (a, m))
    uniform_bits = 0
    for units in uniform:
        uniform_bits |= 1 << units

    def witness(method, units):
        if method == UNIFORM:
            a, m = uniform[units]
            return allocation_summary(units * quantum, [a] * LAYERS, [m] * LAYERS)
        remaining = units
        entries = []
        for choices, prefix in zip(reversed(choices_by_method[method]), reversed(tables[method][:-1])):
            for candidate in choices:
                previous = remaining - candidate.saved // quantum
                if previous >= 0 and (prefix >> previous) & 1:
                    entries.append(candidate)
                    remaining = previous
                    break
            else:
                raise ValueError("Reachable operating point has no allocation")
        entries.reverse()
        if remaining or sum(c.saved for c in entries) != units * quantum:
            raise ValueError("Allocation does not match the operating point")
        return allocation_summary(units * quantum, entries[:LAYERS], entries[LAYERS:])

    spaces = {method: prefixes[-1] for method, prefixes in tables.items()}
    spaces[UNIFORM] = uniform_bits
    common_search = reduce(int.__and__, (spaces[method] for method in METHODS))
    common_all = common_search & uniform_bits

    def nearest(bits, required):
        eligible = bits >> required
        return required + (eligible & -eligible).bit_length() - 1 if eligible else None

    def operating_point(bits, methods_to_match, target, required):
        units = nearest(bits, required)
        if units is None:
            return None
        return {
            "saved_macs": units * quantum,
            "whole_reduction_pct": percentage(units * quantum),
            "overshoot_pp": percentage(units * quantum) - target,
            "allocations": {method: witness(method, units) for method in methods_to_match},
        }

    budgets = {}
    for target in TARGETS:
        required = (WHOLE * target + 100 * quantum - 1) // (100 * quantum)
        budgets[target] = {
            "max_allowed_macs": WHOLE * (100 - target) // 100,
            "nearest_by_method": {
                method: operating_point(bits, [method], target, required) for method, bits in spaces.items()
            },
            "exact_common_search": operating_point(common_search, METHODS, target, required),
            "exact_common_all": operating_point(common_all, spaces, target, required),
        }
    return {
        "mac_quantum": quantum,
        "max_reduction_pct": {method: percentage((bits.bit_length() - 1) * quantum)
                              for method, bits in spaces.items()},
        "budgets": budgets,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("tests/feasibility-results.json"))
    parser.add_argument("--model", default="qwen2.5-0.5b", choices=sorted(GEOMETRIES),
                        help="geometry to analyse")
    parser.add_argument("--cap", type=int, default=90, choices=range(11, 100), metavar="11–99",
                        help="maximum nominal removal percentage of eligible dimensions")
    args = parser.parse_args()
    g = GEOMETRIES[args.model]
    configure(layers=g.layers, hidden=g.hidden, mlp=g.mlp, heads=g.heads,
              kv_heads=g.kv_heads, head_dim=g.head_dim, vocab=g.vocab,
              model_id=g.model_id)
    attention = ladder(ATTENTION, 1, args.cap)
    results = {}
    for step in (512, 256, 128, 32):
        mlp = ladder(FEED_FORWARD, step, args.cap)
        results[step] = {"mlp_ladder": [asdict(c) for c in mlp], **analyze(attention, mlp)}

    report = {
        "model": MODEL_ID,
        "config_source": f"https://huggingface.co/{MODEL_ID}/raw/main/config.json",
        "layers": LAYERS,
        "query_heads": HEADS,
        "kv_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "lm_head_macs": LM_HEAD,
        "dense_searched_macs": DENSE,
        "dense_whole_macs": WHOLE,
        "nominal_cap_pct": args.cap,
        "gqa_assumption": "Compact query heads retain their original KV-group mapping via explicit indexing.",
        "uniform_definition": f"Same rung index across all {2 * LAYERS} blocks, same operator within each block type.",
        "random_definition": "Same feasible allocation space as evolutionary hybrid.",
        "block_ids": {"attention": list(range(LAYERS)), "mlp": list(range(LAYERS))},
        "attention_ladder": [asdict(c) for c in attention],
        "mlp_step_scenarios": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Dense MACs/token: {WHOLE:,} (LM head: {LM_HEAD:,})")
    for step, scenario in results.items():
        print(f"MLP step {step} channels")
        print("  Target | OBS | SVD | Fixed | Hybrid | Random | Uniform | Common search | Common all")
        for target, budget in scenario["budgets"].items():
            points = [*budget["nearest_by_method"].values(),
                      budget["exact_common_search"], budget["exact_common_all"]]
            values = " | ".join(f"{p['whole_reduction_pct']:.6f}%" if p else "unreachable" for p in points)
            print(f"  {target}%: {values}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
