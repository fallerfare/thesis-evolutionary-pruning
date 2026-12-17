"""Audit probe: the (1+lambda) evolutionary search and its basis.

Run from the repository root with the project interpreter, no model and no GPU:

    PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_search_audit.py

It reads the built Qwen2.5-0.5B database (``outputs/databases/qwen05_probe_v4``)
and the stored result JSONs, so every number is a property of the current ladder
and the current code rather than of a synthetic stand-in.  The only synthetic
input is the block-error surrogate used to demonstrate the *start-pairing* issue
in section F; it is labelled there and is never used as a fitness result.

Sections
  A  database / budget geometry actually loaded
  B  level-swap MAC exactness and rejection rate, by operator assignment
  C  cross-type acceptance and direction, by parent position in the band
  D  what the "random search" arm samples (mutation shell vs uniform allocations)
  E  stored 200-generation runs: initial-parent share, plateaus, fidelity
  F  production dispatch: static vs searching fitness fidelity, fixed-operator
     start, start pairing across arms, search_hash vs runtime override
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
ROOT = _HERE.parent
while not (ROOT / "pyproject.toml").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from evohybrid import algorithm, contract  # noqa: E402
from evohybrid.adapters.base import BlockEntry  # noqa: E402
from evohybrid.config import load_config  # noqa: E402
from evohybrid.database import HybridDatabase  # noqa: E402

OUT = _HERE.parent / "out" / "probe_search_audit.json"
DB = ROOT / "outputs" / "databases" / "qwen05_probe_v4"
CFG = ROOT / "configs" / "qwen05_probe.json"
TARGETS = (0.10, 0.20, 0.30)
DRAWS = 1000
SAMPLER_DRAWS = 600


def _dec(x):
    return None if x is None else float(f"{x:.10g}")


def _hist(values, k=6):
    c = collections.Counter(int(v) for v in values)
    return [{"value": v, "n": n} for v, n in c.most_common(k)]


def level_swap_section(db, out):
    """B: is a within-type level swap exactly budget-neutral?"""
    rows = []
    for target in TARGETS:
        p = algorithm.SearchProblem(db.blocks, db, target, 0.005,
                                    init_mode="random", init_restarts=3)
        init = p.start_chromosome(np.random.default_rng([0, 0x1F17]))[0]
        for label in ("mixed", "prune", "svd"):
            ch = init.copy()
            if label != "mixed":
                code = algorithm.OP_CODES[label]
                for i in range(p.N):
                    if ch.rungs[i] > 0:
                        ch.ops[i] = code
            rng = np.random.default_rng(11)
            deltas = []
            rejected = 0
            for _ in range(DRAWS):
                child = p._level_swap(ch, rng)
                if child is None:
                    rejected += 1
                    continue
                deltas.append(p.cost(child) - p.cost(ch))
            zero = sum(1 for d in deltas if d == 0)
            rows.append({
                "target": target,
                "operators": label,
                "parent_feasible": bool(p.feasible(ch)),
                "parent_offset_from_ceiling_macs": int(p.cost(ch) - p.budget_hi),
                "draws": DRAWS,
                "rejected": rejected,
                "accepted": len(deltas),
                "exact_zero": zero,
                "nonzero": len(deltas) - zero,
                "max_abs_delta_macs": int(max((abs(d) for d in deltas), default=0)),
                "max_abs_delta_pp": _dec(max((abs(d) for d in deltas), default=0) / db.dims.whole_model * 100),
                "top_deltas": _hist(deltas, 8),
            })
    out["level_swap"] = rows


def cross_type_section(db, out):
    """C: does a cross-type move move the split, and in which direction?"""
    rows = []
    for target in TARGETS:
        p = algorithm.SearchProblem(db.blocks, db, target, 0.005,
                                    init_mode="random", init_restarts=3)
        init = p.start_chromosome(np.random.default_rng([0, 0x1F17]))[0]
        ceiling = p.uniform_allocation()
        parents = [("random_start", init), ("uniform_allocation", ceiling)]
        for label, parent in parents:
            rng = np.random.default_rng(17)
            accepted = 0
            share_shift = []
            sign_pairs = collections.Counter()
            for _ in range(DRAWS):
                child = p._cross_type_swap(parent, rng)
                if child is None:
                    continue
                accepted += 1
                before = p.type_macs(parent)
                after = p.type_macs(child)
                pairs = tuple(
                    "0" if after[t] == before[t] else ("+" if after[t] > before[t] else "-")
                    for t in ("attention", "mlp"))
                sign_pairs["".join(pairs)] += 1
                share_shift.append(p.per_type(child)["attention"]["share"]
                                   - p.per_type(parent)["attention"]["share"])
            rows.append({
                "target": target,
                "parent": label,
                "parent_offset_from_ceiling_macs": int(p.cost(parent) - p.budget_hi),
                "draws": DRAWS,
                "accepted": accepted,
                "rejected": DRAWS - accepted,
                "sign_pairs_attention_mlp": dict(sign_pairs),
                "share_shift_min": _dec(min(share_shift) if share_shift else None),
                "share_shift_max": _dec(max(share_shift) if share_shift else None),
                "share_shift_mean": _dec(statistics.fmean(share_shift) if share_shift else None),
            })
    out["cross_type"] = rows


def sampler_section(db, out):
    """D: the random arm samples mutate(start), not random feasible allocations."""
    p = algorithm.SearchProblem(db.blocks, db, 0.20, 0.005,
                                init_mode="random", init_restarts=3,
                                p_op_switch=0.3, p_cross_type=0.3)
    base = p.start_chromosome(np.random.default_rng([0, 0x1F17]))[0]

    def measure_with_distinct(fn, seed):
        rng = np.random.default_rng(seed)
        seen = set()
        same = 0
        dist = []
        coverage = [set() for _ in range(p.N)]
        for _ in range(SAMPLER_DRAWS):
            ch = fn(rng)
            key = ch.key()
            if key == base.key():
                same += 1
            seen.add(key)
            dist.append(int(np.abs(ch.rungs.astype(np.int64) - base.rungs.astype(np.int64)).sum()))
            for i in range(p.N):
                coverage[i].add(int(ch.rungs[i]))
        return {
            "draws": SAMPLER_DRAWS,
            "identical_to_start": same,
            "distinct_allocations": len(seen),
            "l1_rung_distance_min": int(min(dist)),
            "l1_rung_distance_mean": _dec(statistics.fmean(dist)),
            "l1_rung_distance_p95": int(np.percentile(dist, 95)),
            "l1_rung_distance_max": int(max(dist)),
            "per_block_rung_coverage_mean": _dec(statistics.fmean(len(s) for s in coverage)),
            "per_block_rung_coverage_min": min(len(s) for s in coverage),
            "per_block_rung_coverage_max": max(len(s) for s in coverage),
        }

    out["sampler"] = {
        "base_offset_from_ceiling_macs": int(p.cost(base) - p.budget_hi),
        "max_rung_per_block": [int(x) for x in p._max_rung],
        "mutation_shell": measure_with_distinct(lambda rng: p.mutate(base, rng)[0], 0),
        "uniform_repaired": measure_with_distinct(lambda rng: p.random_allocation(rng), 1),
        "structural_note": ("one child is start plus 1-3 same-type level swaps, at most one "
                            "cross-type move and at most one operator switch; the rung-vector "
                            "L1 distance is therefore bounded by about 8 plus repair moves"),
    }


def band_position_section(db, out):
    """C2: where random starts land in the band, and which split directions fit."""
    # one cross-type move moves cost by one MLP rung minus one attention rung
    step = 1_290_240 - 114_688
    rows = []
    for target in TARGETS:
        p = algorithm.SearchProblem(db.blocks, db, target, 0.005,
                                    init_mode="random", init_restarts=3)
        width = p.budget_hi - p.budget_lo
        rng = np.random.default_rng([0, 0x1F17])
        offsets = []
        both = up_only = down_only = neither = 0
        for _ in range(200):
            ch = p.random_allocation(rng)
            off = p.cost(ch) - p.budget_hi          # <= 0
            room_up = -off                          # room to increase cost
            room_down = width + off                 # room to decrease cost
            offsets.append(int(off))
            can_up, can_down = room_up >= step, room_down >= step
            if can_up and can_down:
                both += 1
            elif can_up:
                up_only += 1
            elif can_down:
                down_only += 1
            else:
                neither += 1
        rows.append({
            "target": target,
            "band_width_macs": int(width),
            "cross_type_step_macs": int(step),
            "draws": len(offsets),
            "offset_min": min(offsets),
            "offset_mean": _dec(statistics.fmean(offsets)),
            "offset_max": max(offsets),
            "both_directions": both,
            "cost_increase_only": up_only,
            "cost_decrease_only": down_only,
            "neither_direction": neither,
            "both_directions_fraction": _dec(both / len(offsets)),
        })
    out["band_position"] = rows


def split_control_section(db, out):
    """C3: positive control — can the mutation move the split both ways over generations?

    The objective is synthetic (±attention share), so this is a reachability control on
    the mutation graph, not a KL result.  If the minimiser and maximiser both move far
    from the start, the one-way *first* move in section C is not a frozen split.
    """
    import bisect

    def sum_set(per_block):
        sums = {0}
        for vals in per_block:
            sums = {s + v for s in sums for v in vals}
        return sorted(sums)

    rows = []
    for target in TARGETS:
        p = algorithm.SearchProblem(db.blocks, db, target, 0.005,
                                    init_mode="random", init_restarts=3,
                                    p_op_switch=0.0, p_cross_type=1.0)
        init = p.start_chromosome(np.random.default_rng([0, 0x1F17]))[0]
        s0 = p.per_type(init)["attention"]["share"]

        per_type = {}
        for bt in ("attention", "mlp"):
            per_type[bt] = sum_set([
                sorted({int(p.entry(i, op, r).actual_macs)
                        for op in p.allowed[i] for r in range(p._max_rung[i] + 1)})
                for i, b in enumerate(p.blocks) if b.block_type == bt])
        lo_blocks = p.budget_lo - p.dims.lm_head
        hi_blocks = p.budget_hi - p.dims.lm_head
        shares = []
        for a in per_type["attention"]:
            j = bisect.bisect_left(per_type["mlp"], lo_blocks - a)
            if j >= len(per_type["mlp"]) or per_type["mlp"][j] > hi_blocks - a:
                continue
            k = bisect.bisect_right(per_type["mlp"], hi_blocks - a) - 1
            for m in (per_type["mlp"][j], per_type["mlp"][k]):
                shares.append(a / (a + m))
        global_min, global_max = min(shares), max(shares)

        for label, sign in (("maximise_share", -1.0), ("minimise_share", 1.0)):
            def fit(entries, sign=sign):
                return sign * p.per_type(p.chromosome_from_entries(entries))["attention"]["share"]
            res = algorithm.evolve(p, fit, generations=80, lam=16, seed=0, initial=init)
            final = p.per_type(res.best)["attention"]["share"]
            rows.append({
                "target": target,
                "objective": label,
                "start_share": _dec(s0),
                "final_share": _dec(final),
                "global_min_share": _dec(global_min),
                "global_max_share": _dec(global_max),
                "start_offset_from_ceiling_macs": int(p.cost(init) - p.budget_hi),
                "final_offset_from_ceiling_macs": int(p.cost(res.best) - p.budget_hi),
                "generations": res.generations_run,
                "mutation_counts": res.mutation_counts,
                "note": "synthetic objective (±share); reachability control, not a KL result",
            })
    out["split_control"] = rows


def stored_runs_section(out):
    """E: what the completed runs say about initialisation and stopping."""
    files = [
        "hybrid_t010_s0.json",
        "hybrid_t030_s0.json",
        "f61_flat8k_t020_s0.json",
        "f61_staged_t020_s0.json",
        "f61_staged_retimed_t020_s0.json",
        "hybrid15_t020_s0.json",
    ]
    rows = []
    for name in files:
        path = ROOT / "outputs" / "results" / name
        d = json.loads(path.read_text(encoding="utf-8"))
        hist = [float(x) for x in d.get("history") or []]
        if not hist:
            continue
        best = float(d["best"]["fitness"])
        h0 = hist[0]
        plateau = cur = 0
        for a, b in zip(hist, hist[1:]):
            if b >= a - 1e-12:
                cur += 1
                plateau = max(plateau, cur)
            else:
                cur = 0
        def gain(i, j):
            if len(hist) <= j or hist[i] == 0:
                return None
            return _dec((hist[i] - hist[j]) / hist[i])
        rows.append({
            "file": name,
            "status": d.get("status"),
            "mode": d.get("mode"),
            "build_hash": (d.get("build_hash") or "")[:8],
            "search_hash": (d.get("search_hash") or "")[:8],
            "generations_run": d.get("generations_run"),
            "history_len": len(hist),
            "init_fitness": d.get("init_fitness"),
            "init_fitness_screen": d.get("init_fitness_screen"),
            "history_0": _dec(h0),
            "best_fitness": _dec(best),
            # the search removes most of the starting KL; the start still fixes
            # this fraction of the number that is reported as the arm's score
            "search_gain_fraction": _dec((h0 - best) / h0),
            "final_fraction_inherited_from_start": _dec(best / h0),
            "max_non_improving_streak": plateau,
            "monotone_non_increasing": all(b <= a + 1e-12 for a, b in zip(hist, hist[1:])),
            "gain_25_to_50": gain(25, 50),
            "gain_last_50": gain(len(hist) - 51, len(hist) - 1),
            "allocation_repairs": d.get("allocation_repairs"),
            "mutation_counts": d.get("mutation_counts"),
            "finalist_fitness_by_stage": d.get("finalist_fitness_by_stage"),
            "n_evals_per_stage": d.get("n_evals_per_stage"),
        })
    out["stored_runs"] = rows


def dispatch_section(db, cfg, out):
    """F: production dispatch facts, demonstrated with tagged stub fidelities."""
    calls = []

    def tagged(tag, value):
        def fn(entries):
            calls.append(tag)
            return float(value)
        return fn

    flat = tagged("flat_8k", 100.0)
    stages = [tagged("screen_8k", 10.0), tagged("mid_32k", 20.0), tagged("final_64k", 30.0)]

    calls.clear()
    _, res_static, meta_static = algorithm.run(
        cfg, db, 0.20, "uniform_prune", 0, fitness=flat, stage_fns=stages,
        generations=1, lam=4)
    static_row = {
        "strategy": "uniform_prune",
        "meta_staged": bool(meta_static.get("staged")),
        "best_fitness": _dec(res_static.best_fitness),
        "fitness_tag_that_produced_it": sorted(set(calls)),
    }

    calls.clear()
    _, res_hybrid, meta_hybrid = algorithm.run(
        cfg, db, 0.20, "hybrid", 0, fitness=flat, stage_fns=stages,
        generations=1, lam=4)
    hybrid_row = {
        "strategy": "hybrid",
        "meta_staged": bool(meta_hybrid.get("staged")),
        "best_fitness": _dec(res_hybrid.best_fitness),
        "fitness_tags_used": dict(collections.Counter(calls)),
        "init_fitness": meta_hybrid.get("init_fitness"),
        "init_fitness_tag": "flat_8k (start_chromosome receives the flat fitness)",
        "history_0_tag": "final_64k (evolve_staged measures the parent at the last stage)",
    }

    _, _, meta_fixed = algorithm.run(
        cfg, db, 0.20, "fixed_operator", 0, fitness=flat, stage_fns=stages,
        generations=1, lam=4)
    fixed_row = {
        "strategy": "fixed_operator",
        "init_mode": meta_fixed.get("init"),
        "init_restarts": meta_fixed.get("init_restarts"),
        "init_attention_share": _dec(meta_fixed["init_per_type"]["attention"]["share"]),
        "initial_allocation_is_uniform": True,
    }

    # start pairing across arms: one draw, and the best-of-3 the production path uses
    problems = {arm: algorithm.build_problem(cfg, db, 0.20, arm)
                for arm in ("hybrid", "prune", "svd", "random")}
    surrogate = lambda entries: float(sum(e.block_error or 0.0 for e in entries))  # probe only

    single = {}
    for arm, p in problems.items():
        ch, _ = p.start_chromosome(np.random.default_rng([0, 0x1F17]))
        single[arm] = ch
    paired_single = {
        arm: {
            "same_rungs_as_hybrid": bool(np.array_equal(ch.rungs, single["hybrid"].rungs)),
            "rung_l1_to_hybrid": int(np.abs(ch.rungs - single["hybrid"].rungs).sum()),
            "cost_offset_from_ceiling_macs": int(p.cost(ch) - p.budget_hi),
        }
        for arm, (ch, p) in ((a, (single[a], problems[a])) for a in problems)
    }

    three = {}
    for arm, p in problems.items():
        ch, meta = p.start_chromosome(np.random.default_rng([0, 0x1F17]), surrogate)
        three[arm] = {
            "init_restarts": meta["init_restarts"],
            "rung_l1_to_hybrid": int(np.abs(ch.rungs - single["hybrid"].rungs).sum()),
            "start_surrogate": _dec(surrogate(p.entries(ch))),
        }

    # search_hash vs a runtime override
    _, _, meta_override = algorithm.run(
        cfg, db, 0.20, "hybrid", 0, fitness=flat, stage_fns=stages,
        generations=1, lam=4, p_op_switch=0.9)
    hash_row = {
        "config_search_hash": cfg.search_hash[:12],
        "override_run_search_hash": (meta_override.get("search_hash") or "")[:12],
        "same_hash": meta_override.get("search_hash") == cfg.search_hash,
        "effective_p_op_switch": meta_override.get("p_op_switch"),
        "config_p_op_switch": cfg.search["p_op_switch"],
    }

    out["dispatch"] = {"static": static_row, "hybrid": hybrid_row,
                       "fixed_operator": fixed_row,
                       "start_pairing_single_draw": paired_single,
                       "start_pairing_three_restarts_surrogate": three,
                       "search_hash_override": hash_row}


def main():
    out = {"probe": "search audit", "date": "2026-12-17"}
    db = HybridDatabase(DB)
    cfg = load_config(CFG)
    out["database"] = {
        "path": str(DB.relative_to(ROOT)),
        "build_hash": db.build_hash,
        "config_build_hash": cfg.build_hash,
        "hash_match": db.build_hash == cfg.build_hash,
        "dims": db.dims.as_dict(),
        "blocks": len(db.blocks),
        "targets": {
            str(t): {
                "band": list(contract.budget_band(t, 0.005, db.dims)),
                "band_width_macs": contract.budget_band(t, 0.005, db.dims)[1]
                - contract.budget_band(t, 0.005, db.dims)[0],
                "band_width_pp": _dec(0.005 * 100),
            } for t in TARGETS
        },
    }
    level_swap_section(db, out)
    cross_type_section(db, out)
    sampler_section(db, out)
    band_position_section(db, out)
    split_control_section(db, out)
    stored_runs_section(out)
    dispatch_section(db, cfg, out)
    out["code"] = {
        "algorithm_sha256": __import__("hashlib").sha256(
            (ROOT / "src" / "evohybrid" / "algorithm.py").read_bytes()).hexdigest()[:16],
    }
    import subprocess
    try:
        out["code"]["git_commit"] = subprocess.run(
            ("git", "rev-parse", "HEAD"), cwd=str(ROOT), capture_output=True, text=True,
            timeout=10).stdout.strip()
    except Exception:
        pass
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("database", "level_swap", "cross_type",
                                         "sampler", "band_position", "split_control",
                                         "dispatch", "code")}, indent=2)[:12000])
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    print("stored runs:", json.dumps(out["stored_runs"], indent=2))


if __name__ == "__main__":
    main()
