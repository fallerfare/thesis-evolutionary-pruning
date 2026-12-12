# 08 · Evolutionary search

Implementation: `src/evohybrid/algorithm.py` (`SearchProblem`, `mutate`, `evolve`, `evolve_staged`),
`src/evohybrid/experiments.py` (grid), `src/evohybrid/staged_run.py` (experiment 6.1).
**E11 landed 2026-12-12:** the mutation set moves counted MACs between attention and MLP, and every result
JSON now records the split as a searched quantity (`per_type`, `init_per_type`, `attention_share_shift`,
`mutation_counts`). Evidence: `docs/audit/probes/probe_20_cross_type_split.py` on `build_hash 5f62dc21…`.

| ID | Decision | Current (as built) | Proposed (freeze candidate) | Class | Basis | Status | If this changes |
|---|---|---|---|---|---|---|---|
| E01 | Strategy | Elitist (1+λ): parent survives, best of λ offspring replaces it | Keep | **LIT-A** | EvoPress §3, Algorithm 1 (the same λ=16-style search DarwinLM uses). Note the limit: EvoPress Theorem 3.1's convergence guarantee is proven for **linear** fitness and uniform level steps; our fitness is KL and our ladder is block-type-specific, so the theorem does **not** transfer and must not be invoked | Decided | Replacing the strategy would remove the thesis' only published algorithmic anchor |
| E02 | Chromosome | One `(operator, rung)` gene per searchable block (48 genes) | Keep | **LIT-B** | DarwinLM's per-module level chromosome plus our operator bit | Decided | — |
| E03 | Level-switch mutation | Raise one block's rung, lower another's; sampler draws a block type first, then within it | Keep; the within-type restriction is lifted by the *separate* cross-type mutation (E11), not by widening this one | **LIT-A** | EvoPress §3: "a second unit is sampled until one with a matching level step size is found … ensures the compression constraint is preserved" (verified in the local PDF). DarwinLM uses the same construction ("increasing and decreasing an equal number of levels") | Decided | — |
| E04 | Operator-switch mutation | At a fixed rung, flip prune↔SVD, gated by `pairing_ok` for that rung | Keep | **OWN** | No published search treats operator identity as a gene. This is the thesis's mechanical core and must be described as new (search-variable), not as a new operator | Decided | The research question itself |
| E05 | Feasibility handling | Every accepted child satisfies `B_lo ≤ cost ≤ B_hi`; rejected draws are retried, then the mutation is skipped | Keep | **OWN-E** | 10,000-mutation fuzz test; `algorithm.feasible` | Decided | — |
| E06 | Generations | 200 configured; `patience: 40` early stop | Keep 200, and **publish a convergence curve per arm**; if the curve plateaus before 200, say where | **OWN (inherited practice) → Needs experiment** | λ=16/200 are inherited from DarwinLM/EvoPress practice with no convergence analysis for this setting. The 20-generation probe still showed large gains available (`HANDOFF`) | **Needs experiment** | Grid cost (the single biggest lever: 0.9 h vs 3.4 h per run depending on schedule) |
| E07 | Population / offspring λ | 16 | Keep 16 | **LIT-A (practice) → Needs experiment** | EvoPress and DarwinLM both use λ=16; EvoPress notes the choice interacts with fitness noise (a noisier metric needs more tokens or fewer candidates) | **Needs experiment** | Search cost and selection noise |
| E08 | Stopping criterion | `patience=40` generations without improvement, capped at 200 | Keep as a **cost** guard, and report it as such — not as a convergence proof | **OWN** | Nothing establishes that 40 stagnant generations means convergence here. A plateau in KL under a fixed fitness sample is partly a plateau in the *metric*, not the search (probe 18: 8 K fitness resolves a one-rung move 80 % of the time) | Open | What "200 generations" means in the write-up |
| E09 | Seeds | 3 (`seeds: [0,1,2]`); static arms run 1 seed | Keep 3 for searching arms; state the static-arm exception explicitly | **Proposed** | `experiments.py:75` (`arm_seeds = seeds[:1] if arm in STATIC`); the grid is 42 runs, not 55 (`sampling audit` §1.1 S6) | Proposed | Reported spread; the "≥3 seeds" claim |
| E10 | Initial parent | `init ∈ {uniform, proxy, fixed, random}`, `init_restarts: 3`; configs now set **random, 3 restarts**, keeping the lowest-fitness draw | Keep random ×3 restarts; declare it in Ch. 3 | **OWN-E** | Measured on the rebuilt database: `random x3 → 0.62568` starting KL at 10 % (2-generation wiring check). The old proxy start was 2.865 and a fixed-rule start 0.567, i.e. **initialisation dominated the result** (`methodology_audit` §H3, §K.1). Random starts are also what EvoPress samples | **Adviser-gated** (changes `search_hash`) | Every arm's starting point and the meaning of "hybrid beats fixed rule" |
| E11 | **Cross-type budget movement** | **Implemented 2026-12-12.** `_cross_type_swap`: one rung up in one block type and one rung down in the other, then the existing `_repair` absorbs the leftover MACs; the child is accepted only if the raised type's MAC total actually changed. Attempted at `search.p_cross_type` = 0.3 per child and counted in `mutation_counts`, so a run reports whether it happened | Keep, and report the attention/MLP split as a *searched* quantity: `per_type` (macs, share, reduction, dense share), `init_per_type`, `attention_share_shift`, `per_type_changed` in every result JSON | **OWN** | `probe_20_cross_type_split` on `build_hash 5f62dc21…`, 20 % target: the reachable attention share of target-block MACs is **4.25 %–17.17 %** (dense 12.31 %); one cross-type move is 1.29M (MLP rung) or 114.7k (attention rung) MACs against a 2.47M band, so the repair has room (175 of 400 single draws accepted from the random ×3 start). 24 generations on a database surrogate moved attention **−344,064 MACs** (three heads' worth) with `p_cross_type 0.3`, while `p_cross_type 0` left the attention total **exactly** constant | **Decided (implemented)** | This is what licenses "jointly allocates across attention and MLP" (R10). `search_hash` changed (new key `p_cross_type`), so runs before 2026-12-12 are not comparable on the split and the F3 pair (both pre-change) must be described with that date |
| E12 | Mutation intensity | Poisson(2) level swaps per child, clipped to 1–3; one cross-type attempt at `p_cross_type` = 0.3; operator switch at `p_op_switch` = 0.3; both probabilities are config keys and appear in `mutation_counts` | Keep, and report it (the probabilities live only in the config today) | **OWN** | Nothing tunes it; EvoPress's level-switch mutation applies one swap per child. Ours applies 1–3 plus a cross-type and an operator attempt, which is a different exploration/exploitation balance and is unvalidated | Proposed (declare in Ch. 3) | Trajectory and convergence, not correctness |
| E13 | Operator rule for uniform/prior arms | `search.uniform_operator_rule ∈ {proxy, fixed_rule}`; default `proxy` | Default to `fixed_rule`, or report both, and make the uniform arm operator-neutral (B03) | **OWN-E** | Truthful 20-generation probe at 20 %: proxy prior starts all-SVD (KL 2.865) and reaches 1.327; a fixed-rule start begins at 0.567 and reaches 0.493. Keeping `proxy` as the default makes the hybrid arm start at its own worst point (`HANDOFF` §Open 3) | Proposed (hash-visible) | The direction of the headline comparison |
| E14 | Multi-fidelity selection | Implemented as `evolve_staged(problem, stages, survivors)`; not yet the production path | Adopt **16 @ 8,192 → 4 @ 32,768 → 1 @ 65,536** with a disjoint finalist block | **LIT-A (schedule) + OWN-E (sizes)** | EvoPress Table 8 (8 @ 2,048 → 2 @ 16,384 → 1 @ 65,536) and DarwinLM's [1024, 2048, 4096, 8192] both escalate tokens as the population shrinks. Measured here: sign accuracy for a one-rung move 0.80 / 0.93 / 1.00 at 8 K / 32 K / 64 K, at 3.2× less cost than a flat 64 K | **Needs experiment** (6.1, running) | Search cost (≈3.4 h vs 0.9 h/run) and possibly the final allocation |
| E15 | Band repair | `_repair`: fewest single-block rung moves toward the band, preserving each block's operator; `allocation_repair: true` | Keep, but **only for entering the band** — not as a substitute for realised-MAC equalisation (B08) | **OWN-E** | A strictly uniform ρ cannot hit a 0.5 pp band: one rung on every block of a type moves the model by 0.42 pp (MLP) / 0.56 pp (attention). The repair is therefore necessary and is also what makes the "uniform" arm non-uniform (H4) (`HANDOFF` §Open 2) | Decided | The static arms' interpretation |
| E16 | Elitism tie rule | `kid_fitness <= parent_fitness` accepts equal-fitness children | Use strict `<` with the existing 1e-12 margin | **OWN** | Tie drift on plateaus: with `<=`, a child equal within noise replaces the parent, so the walk diffuses along a plateau. Cosmetic in results, visible in convergence curves (`methodology_audit` §L3) | Proposed (trivial) | Trajectory only |
| E17 | Fitness caching | Dense reference log-probs cached (fp16, CPU) for 8 K fitness; streamed in chunks for 32 K/64 K stages | Keep; stream the finalist stage rather than caching 19.9 GB | **ENG** | `sampling audit` §5: cache 2.49 GB at 8 K, 9.96 GB at 32 K, 19.91 GB at 64 K (fp16, CPU) — the 64 K stage must stream on a 32 GB machine | Decided | Whether staging is affordable at all |
| E18 | Determinism | `default_rng(seed)`, initial chromosome drawn once and reused across arms in experiment 6.1; all RNG streams explicit | Keep; every reported run must be reproducible from `(seed, config, db hash)` | **OWN-E** | `staged_run.py` asserts block separation and reuses the initial chromosome; `probe_10_build_reproducibility` shows two builds byte-identical | Decided | Reproducibility claim |

## The honest description of the search, in one paragraph

> "A (1+λ) evolutionary search over one `(operator, level)` gene per attention and MLP block. Children are
> produced by three mutations: a level switch inside one block type (budget-neutral by construction), a
> cross-type move that raises one block type one rung and lowers the other, with the band repair absorbing
> the remainder, and a same-rung operator flip. The best child replaces the parent if it is no worse on a KL
> objective against the dense model, and every accepted allocation lies inside a two-sided counted-MAC band.
> Search is training-free: no gradient, no fine-tuning, and the fitness sample is disjoint from the
> calibration and test data. λ = 16, 200 generations, 3 seeds; the operator bit is the gene no published
> search exposes, and the split between the two block types is reported as a searched quantity rather than
> fixed by a hand rule."

What each sentence is licensed by:

- **"budget-neutral level switch"** — E03/E05: the swap is inside one block type, and a rejected draw is
  retried (10,000-mutation fuzz test, `test_budget_band_fuzz_10k_mutations`).
- **"cross-type move"** — E11. Tested by `test_search_can_move_budget_between_types` (a run whose attention
  total falls only if the mutation exists) and measured on the current database by
  `probe_20_cross_type_split`: attention's share of target-block MACs can reach 4.25 %–17.17 % at 20 %,
  against a dense 12.31 %.
- **"the attention/MLP split is searched"** — the same probe, plus `per_type` / `init_per_type` /
  `attention_share_shift` in every result JSON. Report it as a result column, not as prose: a panel checks
  it in one file.
- **still forbidden:** "budget-neutral across all 48 blocks" (it is not; the repair moves one block at a
  time and the per-type totals are what the cross-type move changes), and any claim that the search
  *finds* the best split — nothing yet compares the split it reaches against a re-run from a different
  start.

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-10 | C2 registered as critical; E10 changed to random ×3 (in code, adviser-gated) | `methodology_audit` §C2, §H3 |
| 2026-12-12 | E14 implemented (`evolve_staged`), experiment 6.1 running; E16/E8 re-scoped | `validation_experiments_audit` §6.1 |
| 2026-12-12 | **E11 closed**: `_cross_type_swap` + `_repair` + split reporting landed; `search.p_cross_type` added; 5 tests added; `search_hash` changed | `probe_20_cross_type_split` on `5f62dc21…`; `pytest tests/test_search_budget.py` |
