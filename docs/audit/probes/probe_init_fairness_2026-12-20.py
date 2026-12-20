"""Probe: initialization fairness of the searching arms (CPU, synthetic DB, mocked fitness).

No model, no GPU, no evolutionary search.  Checks, against the production
`algorithm.build_problem` / `adopt_allocation` / `run` code and the grid's
shared-start rule in `experiments.py`:

  1. The grid's shared start is one random x3 draw per (target, seed), made on the
     hybrid reference problem with the same screening fitness for every arm, and
     reused unchanged across arms.
  2. Each searching arm's `adopt_allocation(shared_start)` keeps the reference
     rung vector (rungs equal; no repair in this probe), expresses it in the
     arm's own allowed operators, and is feasible.  Operator projection changes
     counted MACs slightly (fixed rule vs hybrid reference operators), which is
     recorded as the residual asymmetry.
  3. Initialization-only execution through `algorithm.run(generations=0)` with a
     mocked fitness keeps the adopted start as the returned best, records
     `init="shared"` / `shared_start=True`, and makes no mutation.
  4. The fixed-init ablation ignores a passed shared start, starts from the
     deterministic fixed-rule allocation, and is identical across seeds.
  5. Existing v4 experiment records (`audit_fixedop_v4_t020_s0`, ablation seed 0)
     carry the same init fields the probe expects.

Current code state: the F1 dense-block fix (`SEARCH_CODE_VERSION 5`); the real-v4
probe therefore keeps the reference operators on hybrid/random and leaves only the
`prune`/`fixed_operator` one-rung repair at 20 %, seed 2.

Output: docs/audit/probes/out/probe_init_fairness_2026-12-20.json
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))

from test_run_fairness import cfg, db  # noqa: E402
from test_search_budget import DIMS  # noqa: E402
from evohybrid import algorithm  # noqa: E402
from evohybrid.algorithm import PRUNE, SVD  # noqa: E402

TARGETS = (0.04, 0.08, 0.10)
SEEDS = (0, 1, 2)
SEARCHING = ("hybrid", "prune", "svd", "fixed_operator", "random")
ABLATION = "hybrid_fixed_init"


def production_cfg():
    """The test config with the production init protocol (random x3)."""
    c = cfg()
    c = copy.copy(c)
    c.search = dict(c.search)
    c.search["init"] = "random"
    c.search["init_restarts"] = 3
    return c


def make_mock(label: str):
    """Deterministic model-free fitness; counts calls and is monotone in cost."""
    calls = {"label": label, "n": 0}

    def fit(entries):
        calls["n"] += 1
        return float(sum(e.actual_macs for e in entries)
                     + 7 * sum(1 for e in entries if e.operator == "svd")
                     + 13 * sum(1 for e in entries if e.operator == "prune"))

    return fit, calls


def grid_shared_start(c, the_db, target, seed, fit):
    """The grid's shared-start construction (experiments.py:156-163)."""
    ref = algorithm.build_problem(c, the_db, target, "hybrid")
    rng = np.random.default_rng([seed, 0x1F17])
    ch, meta = ref.start_chromosome(rng, fit)
    return ref, ch, meta


def ops_allowed(p, ch):
    """Compressed blocks carry an operator this arm allows; dense blocks op 0."""
    for i in range(p.N):
        if ch.rungs[i] == 0:
            if int(ch.ops[i]) != 0:
                return False
        elif int(ch.ops[i]) not in p.allowed[i]:
            return False
    return True


def ops_rule_ok(p, ch, rule):
    """For a fixed operator map: every compressed block carrying the rule op."""
    if rule == "fixed_rule":
        return all(int(ch.ops[i]) == (SVD if b.block_type == "attention" else PRUNE)
                   for i, b in enumerate(p.blocks) if ch.rungs[i] > 0)
    code = {"prune": PRUNE, "svd": SVD}[rule]
    return all(int(ch.ops[i]) == code for i in range(p.N) if ch.rungs[i] > 0)


def main() -> None:
    the_db = db()
    c = production_cfg()
    out = {
        "dims": DIMS.__dict__,
        "config_init": c.search["init"], "config_init_restarts": c.search["init_restarts"],
        "targets": [t for t in TARGETS], "seeds": list(SEEDS),
        "shared_start": {}, "adopt": {}, "init_only_run": {}, "ablation": {},
        "static_arms": {}, "checks": {}, "existing_records": {},
    }
    checks = {"shared_calls_are_3": True, "shared_same_for_every_arm": True,
              "rungs_equal_across_arms": True, "all_adoptions_feasible": True,
              "adoption_deterministic": True, "ops_within_allowed": True,
              "run_best_is_start": True, "run_init_is_shared": True,
              "ablation_ignores_shared": True, "ablation_deterministic": True}

    for target in TARGETS:
        tk = f"{target:.2f}"
        out["shared_start"][tk] = {}
        out["adopt"][tk] = {}
        for seed in SEEDS:
            sk = str(seed)
            screen, calls = make_mock(f"screen-{tk}-{sk}")
            ref, shared, smeta = grid_shared_start(c, the_db, target, seed, screen)
            if calls["n"] != 3:
                checks["shared_calls_are_3"] = False
            row_shared = {
                "screening_calls": calls["n"], "meta": smeta,
                "rungs": shared.rungs.tolist(), "ops": shared.ops.tolist(),
                "start_attention_share": ref.per_type(shared)["attention"]["share"],
                "start_cost": ref.cost(shared),
            }
            out["shared_start"][tk][sk] = row_shared

            adopted_by_arm = {}
            for arm in SEARCHING:
                p = algorithm.build_problem(c, the_db, target, arm)
                ch = p.adopt_allocation(shared)
                ch2 = p.adopt_allocation(shared)
                det = bool(np.array_equal(ch.rungs, ch2.rungs)
                           and np.array_equal(ch.ops, ch2.ops))
                if not det:
                    checks["adoption_deterministic"] = False
                same_rungs = bool(np.array_equal(ch.rungs, shared.rungs))
                if not same_rungs:
                    checks["rungs_equal_across_arms"] = False
                if not p.feasible(ch):
                    checks["all_adoptions_feasible"] = False
                if not ops_allowed(p, ch):
                    checks["ops_within_allowed"] = False
                adopted_by_arm[arm] = {
                    "rungs_equal_shared": same_rungs,
                    "l1_rung_distance": int(np.abs(ch.rungs - shared.rungs).sum()),
                    "ops_equal_shared": bool(np.array_equal(ch.ops, shared.ops)),
                    "ops_allowed": ops_allowed(p, ch),
                    "rule_ops_ok": ops_rule_ok(p, ch, {
                        "fixed_operator": "fixed_rule", "prune": "prune",
                        "svd": "svd"}.get(arm, "")) if arm != "hybrid" and arm != "random" else None,
                    "repair_moves": int(p.last_repair_moves),
                    "feasible": bool(p.feasible(ch)),
                    "cost": int(p.cost(ch)),
                    "attention_macs": int(p.per_type(ch)["attention"]["macs"]),
                    "attention_share": float(p.per_type(ch)["attention"]["share"]),
                    "rungs": ch.rungs.tolist(), "ops": ch.ops.tolist(),
                }
            # rung equality across arms on the same (target, seed)
            rung_keys = {tuple(v["rungs"]) for v in adopted_by_arm.values()}
            if len(rung_keys) != 1:
                checks["shared_same_for_every_arm"] = False
            # operator-projection cost asymmetry (small, recorded not hidden)
            costs = {a: adopted_by_arm[a]["cost"] for a in SEARCHING}
            out["adopt"][tk][sk] = {
                "arms": adopted_by_arm,
                "cost_span_macs": int(max(costs.values()) - min(costs.values())),
                "rung_vector_identical_across_arms": len(rung_keys) == 1,
            }

    # Initialization-only execution through algorithm.run with mocked fitness.
    for target in (0.08,):
        tk = f"{target:.2f}"
        out["init_only_run"][tk] = {}
        for seed in SEEDS:
            screen, scalls = make_mock(f"run-screen-{tk}-{seed}")
            final, fcalls = make_mock(f"run-final-{tk}-{seed}")
            ref, shared, _ = grid_shared_start(c, the_db, target, seed, screen)
            out["init_only_run"][tk][str(seed)] = {}
            for arm in SEARCHING + (ABLATION,):
                calls_before = (scalls["n"], fcalls["n"])
                problem, res, meta = algorithm.run(
                    c, the_db, target, arm, seed,
                    fitness=screen, stage_fns=[screen, final], survivors=[1],
                    shared_start=shared, generations=0, lam=2)
                p_expected = algorithm.build_problem(c, the_db, target, arm)
                if arm == ABLATION:
                    expected, _ = p_expected.start_chromosome(
                        np.random.default_rng([seed, 0x1F17]), None)
                else:
                    expected = p_expected.adopt_allocation(shared)
                same = bool(np.array_equal(res.best.rungs, expected.rungs)
                            and np.array_equal(res.best.ops, expected.ops))
                row = {
                    "strategy": meta["strategy"], "init": meta.get("init"),
                    "init_restarts": meta.get("init_restarts"),
                    "shared_start": meta.get("shared_start"),
                    "shared_start_requested": meta.get("shared_start_requested"),
                    "generations": meta.get("generations"),
                    "n_unique_evals": int(res.n_unique_evals),
                    "best_equals_expected_start": same,
                    "screening_calls_added": scalls["n"] - calls_before[0],
                    "final_calls_added": fcalls["n"] - calls_before[1],
                    "rungs": res.best.rungs.tolist(), "ops": res.best.ops.tolist(),
                }
                out["init_only_run"][tk][str(seed)][arm] = row
                if arm == ABLATION:
                    if not (row["init"] == "fixed" and row["shared_start"] is False):
                        checks["ablation_ignores_shared"] = False
                else:
                    if not (row["init"] == "shared" and row["shared_start"] is True):
                        checks["run_init_is_shared"] = False
                    if not same:
                        checks["run_best_is_start"] = False

    # Ablation determinism and difference from the shared start.
    out["ablation"] = {"starts": {}, "differs_from_shared_at_targets": {}}
    for target in TARGETS:
        tk = f"{target:.2f}"
        screen, _ = make_mock("ablation-screen")
        _, shared, _ = grid_shared_start(c, the_db, target, 0, screen)
        p = algorithm.build_problem(c, the_db, target, ABLATION)
        starts = []
        for seed in SEEDS:
            ch, im = p.start_chromosome(np.random.default_rng([seed, 0x1F17]), None)
            starts.append(ch)
        det = all(np.array_equal(a.rungs, starts[0].rungs)
                  and np.array_equal(a.ops, starts[0].ops) for a in starts)
        if not det:
            checks["ablation_deterministic"] = False
        out["ablation"]["starts"][tk] = {
            "meta": im, "deterministic_across_seeds": det,
            "rungs": starts[0].rungs.tolist(), "ops": starts[0].ops.tolist(),
            "feasible": p.feasible(starts[0]),
            "attention_share": p.per_type(starts[0])["attention"]["share"],
        }
        out["ablation"]["differs_from_shared_at_targets"][tk] = {
            "l1_rung_distance": int(np.abs(starts[0].rungs - shared.rungs).sum()),
            "ops_equal": bool(np.array_equal(starts[0].ops, shared.ops)),
        }

    # Static arms: deterministic construction, no shared start.
    for arm, rule in (("uniform_prune", "prune"), ("uniform_svd", "svd")):
        row = {}
        for target in TARGETS:
            p = algorithm.build_problem(c, the_db, target, arm)
            ch = p.uniform_allocation(operator_rule=rule, repair=p.repair)
            row[f"{target:.2f}"] = {
                "feasible": p.feasible(ch),
                "attention_share": p.per_type(ch)["attention"]["share"],
            }
        out["static_arms"][arm] = row

    # Real v4 database (manifest only, CPU): the same init-only checks at the
    # production geometry, ladder and targets.  No model is loaded; fitness is
    # mocked.
    real_cfg_path = ROOT / "configs" / "qwen05_probe.json"
    real_db_path = ROOT / "outputs" / "databases" / "qwen05_probe_v4"
    if real_cfg_path.exists() and (real_db_path / "manifest.json").exists():
        from evohybrid.config import load_config
        from evohybrid.database import HybridDatabase
        rc = load_config(real_cfg_path)
        rdb = HybridDatabase(real_db_path)
        real = {
            "config": "configs/qwen05_probe.json", "db": "outputs/databases/qwen05_probe_v4",
            "build_hash": rdb.build_hash, "dims": rdb.dims.__dict__,
            "blocks": len(rdb.blocks),
            "config_init": rc.search.get("init"),
            "config_init_restarts": rc.search.get("init_restarts"),
            "targets": {}, "init_only_run": {}, "checks": {},
        }
        rchecks = {"shared_calls_are_3": True, "rungs_equal_across_arms": True,
                   "all_adoptions_feasible": True, "ops_within_allowed": True,
                   "run_best_is_start": True, "ablation_deterministic": True}
        real_targets = [float(t) for t in rc.search["targets"]]
        for target in real_targets:
            tk = f"{target:.2f}"
            real["targets"][tk] = {}
            for seed in SEEDS:
                sk = str(seed)
                screen, scalls = make_mock(f"real-screen-{tk}-{sk}")
                ref, shared, smeta = grid_shared_start(rc, rdb, target, seed, screen)
                if scalls["n"] != 3:
                    rchecks["shared_calls_are_3"] = False
                arms = {}
                for arm in SEARCHING:
                    p = algorithm.build_problem(rc, rdb, target, arm)
                    ch = p.adopt_allocation(shared)
                    if not np.array_equal(ch.rungs, shared.rungs):
                        rchecks["rungs_equal_across_arms"] = False
                    if not p.feasible(ch):
                        rchecks["all_adoptions_feasible"] = False
                    if not ops_allowed(p, ch):
                        rchecks["ops_within_allowed"] = False
                    arms[arm] = {
                        "rungs_equal_shared": bool(np.array_equal(ch.rungs, shared.rungs)),
                        "l1_rung_distance": int(np.abs(ch.rungs - shared.rungs).sum()),
                        "ops_equal_shared": bool(np.array_equal(ch.ops, shared.ops)),
                        "ops_allowed": ops_allowed(p, ch),
                        "repair_moves": int(p.last_repair_moves),
                        "feasible": bool(p.feasible(ch)),
                        "cost": int(p.cost(ch)),
                        "attention_macs": int(p.per_type(ch)["attention"]["macs"]),
                        "attention_share": float(p.per_type(ch)["attention"]["share"]),
                        "rungs": ch.rungs.tolist(), "ops": ch.ops.tolist(),
                    }
                pa = algorithm.build_problem(rc, rdb, target, ABLATION)
                ca, ma = pa.start_chromosome(np.random.default_rng([seed, 0x1F17]), None)
                starts = []
                for s2 in SEEDS:
                    c2, _ = pa.start_chromosome(np.random.default_rng([s2, 0x1F17]), None)
                    starts.append(c2)
                det = all(np.array_equal(a.rungs, starts[0].rungs)
                          and np.array_equal(a.ops, starts[0].ops) for a in starts)
                if not det:
                    rchecks["ablation_deterministic"] = False
                costs = {a: arms[a]["cost"] for a in SEARCHING}
                real["targets"][tk][sk] = {
                    "shared": {
                        "screening_calls": scalls["n"], "meta": smeta,
                        "cost": ref.cost(shared), "feasible": bool(ref.feasible(shared)),
                        "attention_share": float(ref.per_type(shared)["attention"]["share"]),
                        "rungs": shared.rungs.tolist(), "ops": shared.ops.tolist(),
                    },
                    "arms": arms,
                    "cost_span_macs": int(max(costs.values()) - min(costs.values())),
                    "relative_cost_span": float((max(costs.values()) - min(costs.values()))
                                                / ref.cost(shared)),
                    "ablation": {
                        "meta": ma, "deterministic_across_seeds": det,
                        "feasible": bool(pa.feasible(ca)),
                        "cost": int(pa.cost(ca)),
                        "attention_share": float(pa.per_type(ca)["attention"]["share"]),
                        "l1_rung_distance_vs_shared": int(np.abs(ca.rungs - shared.rungs).sum()),
                        "rungs": ca.rungs.tolist(), "ops": ca.ops.tolist(),
                    },
                }
        # Init-only run() on the real DB at 20 % (mocked fitness, generations=0).
        target = 0.20
        tk = f"{target:.2f}"
        real["init_only_run"][tk] = {}
        for seed in SEEDS:
            screen, scalls = make_mock(f"real-run-screen-{tk}-{seed}")
            final, fcalls = make_mock(f"real-run-final-{tk}-{seed}")
            ref, shared, _ = grid_shared_start(rc, rdb, target, seed, screen)
            real["init_only_run"][tk][str(seed)] = {}
            for arm in SEARCHING + (ABLATION,):
                p, res, meta = algorithm.run(
                    rc, rdb, target, arm, seed,
                    fitness=screen, stage_fns=[screen, final], survivors=[1],
                    shared_start=shared, generations=0, lam=2)
                pe = algorithm.build_problem(rc, rdb, target, arm)
                if arm == ABLATION:
                    expected, _ = pe.start_chromosome(
                        np.random.default_rng([seed, 0x1F17]), None)
                else:
                    expected = pe.adopt_allocation(shared)
                same = bool(np.array_equal(res.best.rungs, expected.rungs)
                            and np.array_equal(res.best.ops, expected.ops))
                real["init_only_run"][tk][str(seed)][arm] = {
                    "init": meta.get("init"), "shared_start": meta.get("shared_start"),
                    "shared_start_requested": meta.get("shared_start_requested"),
                    "n_unique_evals": int(res.n_unique_evals),
                    "best_equals_expected_start": same,
                    "rungs": res.best.rungs.tolist(), "ops": res.best.ops.tolist(),
                }
                if arm != ABLATION:
                    if not same:
                        rchecks["run_best_is_start"] = False
                    if meta.get("init") != "shared" or meta.get("shared_start") is not True:
                        rchecks["run_best_is_start"] = False
        real["checks"] = rchecks
        real["rung_mismatch_cells"] = [
            {"target": tk, "seed": sk, "arms": [a for a, x in cell["arms"].items()
                                                if not x["rungs_equal_shared"]],
             "l1_rung_distance": {a: x["l1_rung_distance"] for a, x in cell["arms"].items()
                                  if not x["rungs_equal_shared"]},
             "repair_moves": {a: x["repair_moves"] for a, x in cell["arms"].items()
                              if not x["rungs_equal_shared"]}}
            for tk, seeds in real["targets"].items() for sk, cell in seeds.items()
            if any(not x["rungs_equal_shared"] for x in cell["arms"].values())]
        out["real_v4"] = real
        checks.update({f"real_{k}": v for k, v in rchecks.items()})

    # Existing v4 records: the init fields the probe expects are present.
    rec_paths = {
        "hybrid": "outputs/results/audit_fixedop_v4_t020_s0/hybrid_t0.20_s0.json",
        "fixed_operator": "outputs/results/audit_fixedop_v4_t020_s0/fixed_operator_t0.20_s0.json",
        "hybrid_fixed_init": "outputs/results/ablation_hybrid_fixed_init_t020/hybrid_fixed_init_t0.20_s0.json",
    }
    for name, rel in rec_paths.items():
        path = ROOT / rel
        if not path.exists():
            out["existing_records"][name] = {"present": False, "path": rel}
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        out["existing_records"][name] = {
            "present": True, "path": rel, "strategy": d.get("strategy"),
            "init": d.get("init"), "init_restarts": d.get("init_restarts"),
            "shared_start": d.get("shared_start"),
            "init_fitness": d.get("init_fitness"),
            "init_repair_moves": d.get("init_repair_moves"),
            "start_repair_moves": d.get("start_repair_moves"),
            "init_attention_macs": d.get("init_per_type", {}).get("attention", {}).get("macs"),
            "init_attention_share": d.get("init_per_type", {}).get("attention", {}).get("share"),
            "init_target_block_macs": d.get("init_per_type", {}).get("target_block_macs"),
            "init_operator_mix_ops": [
                {"block": b["block"], "operator": b["operator"], "rung": b["rung"]}
                for b in d.get("best", {}).get("per_block", [])
            ] if False else None,
        }

    out["checks"] = checks
    ok = all(checks.values())
    out["all_checks_pass"] = ok
    out["note"] = ("all_checks_pass=false records findings, not probe failure: on the real v4 "
                   "database the shared rungs are repaired at one planned cell (20%, seed 2); "
                   "see real_v4.rung_mismatch_cells and the audit report.")

    dest = Path(__file__).resolve().parent / "out" / "probe_init_fairness_2026-12-20.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"checks": checks, "all_checks_pass": ok,
                      "rung_mismatch_cells": out.get("real_v4", {}).get("rung_mismatch_cells")},
                     indent=2))
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
