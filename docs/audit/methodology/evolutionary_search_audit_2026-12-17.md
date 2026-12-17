# Evolutionary search and its basis — audit (2026-12-17)

**State of this document.** Written against commit `faadcda` (2026-12-16 23:54 +08:00), the
`qwen05_probe_v4` database (`build_hash 1c7c0d02…`, 48 blocks, 0.5B geometry) and the result files in
`outputs/results/`. It audits the search in `src/evohybrid/algorithm.py` and `experiments.py` and the
claims in `docs/vault/decisions/decision_matrix/08_SEARCH.md`, `11_BASELINES_AND_STATISTICS.md` and
the contract's E10 paragraph. No code, config or register row was changed. The probe is archived at
`docs/audit/probes/probe_search_audit.py`; its output is `probes/out/probe_search_audit.json`
(summary also in `probe_search_audit.txt`). Every number below is either from that run or from a
stored artefact named beside it. Tags: **[code]** `path:line`, **[measured]** this probe or a
reproduced stored run, **[artefact]** a stored result/JSON, **[paper]** a verified source,
**[deduced]** arithmetic from the above, **[unverified]** needs a run.

**Scope.** Search mechanics, the fairness of the comparison it licenses, and the evidence behind the
E-rows. Operator mathematics (OBS/SVD identities, attention forward path) is the sibling
`paper-implementation-fidelity-audit` pass and was not re-run; the 25 tests in
`tests/test_search_budget.py`, `tests/test_staged_search.py` and `tests/test_housekeeping.py` pass at
this commit **[measured]**, so the audit does not re-allege an operator bug.

---

## 1. Executive verdict

**The search is implemented as described; the comparison it licenses is narrower than the register
says.** The three mutations and the (1+λ) accept rule do what the code comments say they do. The
defects are in what the search's output can be claimed to show: which direction the split can move,
which fidelity an arm's score is measured at, what the "random" arm actually samples, and whether
the arms start from comparable points.

| Dimension | Score | Basis |
|---|---|---|
| Search mechanics (mutation set, feasibility, elitism, determinism) | **A−** | All three mutations present; every child in band; strict `<` at `algorithm.py:627,726`; 25 tests pass |
| Search-space expressiveness / split reachability | **C+** | The mutation reaches the global split minimum to ≤0.02 pp and 82–84 % of the global maximum over 80 generations, but the first move is one-way at 10/20 % and the endpoint shift is not identifiable as a KL preference (S1) |
| Comparison fairness | **C** | Static arms scored at 8 K, searching arms at 64 K (S2); random arm samples a mutation shell and reports the 8 K winner (S3, S9); arms are not paired on their start (S4) |
| Basis / provenance | **C+** | E01/E03/E14 survive; E07's parenthetical and B06's citation do not (S3, M4); E10's three numbers are from two builds and two budgets (S5) |
| Power | **C** | Four completed 200-generation runs, all seed 0; the reported final is 5–29 % of the start, i.e. the start sets the scale the search removes 71–95 % of; patience was one generation from firing at 10 % (S7) |
| Reporting | **B−** | `init_fitness` and `history[0]` are different fidelities in one JSON (S8); `mutation_counts` counts candidates, not accepted children (M3) |
| Feasibility | **B** | Staged search 3.12 h/run at 5.2 GB; the 9.30 GB test-stage peak is known and fixed to 5.82 GB (F5, not this audit) |
| Defence readiness | **C** | S1, S2, S3 and S5 each change a sentence the chapter or contract currently carries |

**Five most serious weaknesses, ranked**

1. **S1 — the first split move is forced, and the endpoint shift is not identifiable as a KL
   preference.** At 20 %, the production random start lands 2.41 M MACs below the ceiling; the band
   is 2.47 M MACs and one cross-type step is 1.18 M. In 1,000 first-move draws from that start,
   **no** child transferred budget from MLP to attention (`+-`); 878 were accepted and all were `-+`
   or `++` **[measured]**. An 80-generation positive control with a synthetic ±attention-share
   objective shows the mutation *can* move the split both ways over a run: it reaches the global
   minimum to 0.02 pp or better (3.57 / 4.27 / 5.27 % against 3.57 / 4.25 / 5.27 %) and 82–84 % of
   the global maximum (12.00 / 14.43 / 17.46 % against 14.39 / 17.13 / 21.17 %) **[measured]**. The
   reported 20 % endpoint (`attention_share_shift −0.0071`) is therefore consistent with the forced
   first move but is not evidence that a lower attention share scored better; without a per-generation
   split trace the two explanations cannot be separated. The register's "reachable 4.25 %–17.17 %" is
   an enumeration of the allocation *space* (probe 20 §1), not of a trajectory.
2. **S2 — the arm table mixes two fidelities.** `experiments.py:152` passes the staged fitness only to
   searching arms; `algorithm.run:1063-1073` scores the three static arms on the flat 8 K fitness,
   while the hybrid/prune/svd/random arms report the 64 K finalist value. `experiments.py:229` puts
   both in one `fitness_mean`. A fixed allocation moved 0.3837 → 0.3803 nats from the 8 K screen
   block to the 64 K finalist block in the flat run **[artefact]**, 1.5–2.8× the 0.05 pp matching
   margin's measured KL price.
3. **S3 — the "random search" arm is not a random-allocation sampler.** `random_search` mutates the
   initial chromosome and never moves off it (`algorithm.py:765,781`; staged twin at `:827,835`).
   Over 600 draws the sampled allocations are 4.5 rung-steps from the start on average (max 9),
   against 152.4 (max 196) for the uniform-repaired sampler; each block visits 3.7 of its 8–13 rungs
   against 10.5 **[measured]**. B06 cites EvoPress's uniform initialisation, but the construction it
   describes is a one-step local walk. Its reported 64 K fitness is also the **8 K winner**, not the
   64 K best of its sample, so the row is selected at the wrong fidelity as well (S9).
4. **S4 — the grid does not pair arms on the initial allocation, and the start matters.** In a
   single draw at the same (target, seed) the prune and SVD starts differ from the hybrid's by 141
   and 137 rung-steps (L1) **[measured]**; only hybrid and random happen to share a draw, and the
   3-restart selection re-diverges them (167 L1 on the probe surrogate). The search removes 71–95 %
   of the starting KL, so the reported final is only 5–29 % of the start. **How large that
   confound is at a fixed target is unmeasured**: the only quoted start gap (0.567 vs 0.626) is a
   20 %-vs-10 % comparison, so it cannot size it (which is itself S5). Pairing is the cheap fix; the
   grid cannot separate an operator effect from start luck until it is done **[unverified]**.
5. **S5 — E10's justification pairs numbers from two builds and two budgets.** The contract
   (`CONTRACT.md:770-773`) and the adviser pack (`ADVISER_PACK.md:120-121`) say "at the 10 % budget
   … 2.865 … 0.626 … 0.567". 2.865 and 0.567 are 20 % results on `build_hash 9a4d0c9e`; 0.626 is a
   10 % result on `5f62dc21` **[artefact]**. The contract sentence attributes all three to "the 10 %
   budget"; in fact the only same-build, same-target pair is 2.865 vs 0.567 (both pre-C1, 20 %), and
   the random-start number is from a different target and a different database.

---

## 2. What was checked, and what was not

**Checked here**

- the three mutations' actual effect on the budget and on the per-type split, on the current ladder;
- the random and staged comparators' dispatch and evaluation fidelity, with tagged stub fitnesses;
- the stored 200-generation runs: start-to-final share, plateaus, fidelity fields, status;
- the E01–E18 and B05/B06 rows against the current code;
- the E01/E03/E07/E14/B06 literature rows against the local PDFs.

**Not checked here**

- OBS/SVD identities and the attention forward path (sibling audit; tests pass);
- per-window fitness resolution and the bootstrap (probes 15/18 and the statistics audit);
- realised-MAC matching between arms (`matching.py`; the F7/B08 audit);
- test-set quality (no model run in this audit; the only numbers are stored ones).

The audit is therefore about whether the search's output *licenses the sentences* the register and
contract write, not about whether the operators are mathematically correct.

---

## 3. Decision ledger — E01–E18, B05, B06

| ID | Claim (short) | As built, verified | Verdict |
|---|---|---|---|
| E01 | Elitist (1+λ); parent survives, best child replaces it | `evolve` at `algorithm.py:589-644`; accept `< parent − 1e-12` at `:627`; staged same at `:726` | **Implemented.** EvoPress Thm 3.1 does not transfer (linear fitness); the row says so |
| E02 | One `(operator, rung)` gene per block (48) | `Chromosome` at `:51-60`; `N=48` on this DB | **Implemented** |
| E03 | Level switch raises one block, lowers another, within type | `_level_swap` `:402-420`; type chosen at `:403` | **Implemented**, but "budget-neutral by construction" is rung-neutral, not MAC-exact (M1) |
| E04 | Same-rung operator flip, gated by `pairing_ok` | `_op_swap` `:462-479`; gate at `:472-474` | **Implemented** |
| E05 | Every accepted child in band; rejected draws retried, then skipped | `feasible` `:155-157`; 40 retries per mutation `:486-505`; 10 k fuzz test passes | **Implemented** |
| E06 | 200 configured; patience 40; cap binds | `configs/qwen05_probe.json`; `evolve` loop `:615`; evidence row lists five runs | **Implemented; evidence row wrong** (S6) |
| E07 | λ = 16, inherited | `cfg.search["lambda"]=16`; 16 children per generation `:617` | **Implemented.** E07's "16 parents / 64 offspring" misreads Algorithm 1: one parent, λ offspring (M4) |
| E08 | `patience=40` is a cost guard, never fires | `:638-639`; stored histories | **Implemented**, but 39 at 10 % (S7) |
| E09 | 3 seeds searching, 1 static | `experiments.py:133`; `seeds: [0,1,2]` | **Implemented**; status remains Proposed |
| E10 | Random ×3 initial parent | `run:1080-1081`; `start_chromosome:548-567` | **Implemented for four arms; not for `fixed_operator`** (S4); evidence mixes builds/targets (S5) |
| E11 | Cross-type move; split reported as searched | `_cross_type_swap:422-460`; `per_type/init_per_type/shift` in every record | **Implemented; the first reachable direction is one-way at 10/20 %** (S1) |
| E12 | Poisson(2) level swaps clipped 1–3; p_cross 0.3; p_op 0.3 | `:484`; `:492`; `:499`; retimed run 6,216/981/956 over 3,200 children | **Implemented.** Counters are candidates, not accepted children (M3) |
| E13 | Operator rule named per static arm; repair preserves it | `OPERATOR_RULES` `:39`; `_operator_for:211-248`; `_repair(ch, rule, fixed)` `:276` | **Implemented** |
| E14 | Staged dispatch in the grid; 16@8K → 4@32K → 1@64K | `run:1087-1109`; `stages.py:DEFAULT_SCHEDULE/DEFAULT_SURVIVORS`; `experiments.py:152` | **Implemented for searching arms; static arms excluded from the schedule** (S2) |
| E15 | Repair is a feasibility device only; cost-nearest single moves | `_repair:276-338`; uses only `cost`, never `block_error` | **Implemented** |
| E16 | Strict `<` with 1e-12 | `:627`, `:726`; stored histories non-increasing | **Implemented** |
| E17 | 8 K cached, 32/64 K streamed | `KLFitness(cache=…)`; `stages.make_stage_fns` | **Implemented** (not re-timed here) |
| E18 | `default_rng(seed)`; reproducible from (seed, config, db hash) | `:593`, `:671`; init seed `[seed,0x1F17]` `:1080` | **Implemented**, but `search_hash` covers only the config dict (M2); runtime overrides escape it |
| B05 | Fixed-operator search arm exists | `build_problem:1007-1009`; not in the default arm list | **Implemented**, but starts from the uniform allocation, not random ×3 (S4) |
| B06 | Random feasible allocation, mutations of that start | `random_search`/`random_search_staged` | **Implemented as a local walk, not as uniform sampling** (S3) |

The one positive surprise: the production `run` path does dispatch to `evolve_staged` when stage
fitness objects are supplied **[code `:1087`]**, so the earlier "adopted but not wired" defect is
closed. The current defect is one level down: which arms are given those objects.

---

## 4. Issue register (ranked by consequence)

| ID | Sev. | Issue | Evidence | Why it matters | Required action | Verification |
|---|---|---|---|---|---|---|
| **S1** | **High** | The first cross-type move is one-way for 91–93 % of random starts at 10/20 % (and for the seed-0 start tested), and the endpoint split cannot be read as a KL preference; the mutation can move the split both ways over a run | Band 2,469,807 MACs; one step 1,175,552 MACs (2.10 steps); 1,000 first-move draws from the random start: no `+-` at 10 % (631 accepted) or 20 % (878 accepted); at 30 % the seed-0 start accepts both, though 94 % of starts have headroom only for the cost-decreasing move; 80-generation synthetic ±share control reaches the global minimum within 0.02 pp and 82–84 % of the global maximum (12.00/14.43/17.46 vs 14.39/17.13/21.17 %) **[measured]**; probe 20 §1's 4.25–17.17 % is a sum-set over the space **[artefact]** | The 20 % run's `attention_share_shift −0.0071` is consistent with the forced first move but is not evidence that lower attention scored better; the endpoint alone cannot separate the two. R10/E11's "the split is a searched quantity" survives weakly (the control moves it both ways), but the quoted range is a space range, not a trajectory, and the high-attention extreme is not reached | Record `per_type` per generation; report the first-move direction and the reachable range for that start; either add a budget-exact cross-type move / a start-position control, or phrase the claim as "the split moves, but the first move is one-way at 10/20 % and the endpoint is not identified as a KL preference"; relabel probe 20's range "space, not trajectory" | Re-run this probe; require both sign pairs at every target, and quote the per-generation split of one seed |
| **S2** | **High** | Static arms are scored at 8 K, searching arms at 64 K, in the same `fitness` column | `experiments.py:152` (`stage_fns` only if `searching`); `run:1063-1073`; `experiments.py:229`; stub demo: static `best_fitness=100` from the `flat_8k` tag, hybrid `=30` from `final_64k` **[measured]**; flat run's same allocation: 0.3837 (8 K, block A) → 0.3820 (32 K) → 0.3803 (64 K, block B) **[artefact]** | Any arm table that prints `fitness`/KL mixes metrics *and* blocks; the 8 K→64 K shift on one allocation is 0.0034 nats, above the 0.0012–0.0022 matching price and comparable to a materiality floor | Score each static allocation on the finalist stage (one extra high-fidelity eval per static run) or add `fitness_fidelity` to every record and never compare the column; use test KL/PPL for the arm claim | Re-run the 9 static rows; their `best.fitness` must move to the 64 K value |
| **S3** | **High** | The random arm samples `mutate(start)`, a one-step shell, not random feasible allocations | `random_search:765,781`; `random_search_staged:827,835`; 600 draws: L1 4.5 (max 9) vs 152.4 (max 196); per-block rung coverage 3.71 (2–5) vs 10.50 (8–13); distinct 596 vs 600 **[measured]**; B06 cites EvoPress uniform sampling **[paper]** | The comparator cannot reach most of the feasible space, so a poor random row may be a sampler artefact rather than evidence about search | Draw `random_allocation(rng)` per child (it already band-repairs), or report both rows (`random-shell`, `random-uniform`) and keep the shell only as an ablation | One target/seed rerun; compare the uniform row against the shell |
| **S4** | **High** | Arms are not paired on the initial allocation; `fixed_operator` starts uniform instead of random ×3; starts differ by ~140 L1 steps | `run:1076-1078` special-cases `fixed_operator`; starts at 20 %: prune L1 141, SVD 137 from hybrid, random 0; with 3 restarts on a probe surrogate, hybrid 167, random 167, prune 141, SVD 137 **[measured]** | The reported final is 5–29 % of the start, so the start sets the scale the search removes 71–95 % of; a fixed-target start gap is unmeasured (the quoted 0.567 vs 0.626 pair is 20 % vs 10 %, S5), so arm differences cannot be attributed to the operator search alone **[unverified]** | Draw one rung vector per (target, seed) and project it into each arm's allowed operator set; give `fixed_operator` the same random ×3 start as the other searching arms; report each arm's start KL | Starts identical on rungs across arms; A02 rerun with matched starts |
| **S5** | **High** | E10's evidence sentence mixes a 20 % pre-C1 pair with a 10 % post-C1 number | `CONTRACT.md:772-773`; `ADVISER_PACK.md:120-121`; 2.865 (`probe20_20gen_hybrid`, `9a4d0c9e`, 20 %), 0.567 (`probe20_fixedrule`, `9a4d0c9e`, 20 %), 0.626 (`init_random_smoke`, `5f62dc21`, 10 %) **[artefact]** | The binding contract attributes all three numbers to "the 10 % budget" and uses them to justify an adviser-accepted decision; only 2.865 vs 0.567 is a same-build/same-target pair, and both are on the pre-C1 database the freeze gate lists as never-quote | Re-measure fixed-rule vs random ×3 on one build and one target; replace the sentence with that pair; keep the old within-build 2.865 vs 0.567 only as the proxy-retirement evidence, labelled | One fixed-rule allocation + one random ×3 start at 20 % on `1c7c0d02`; quote both with the hash |
| **S6** | **Medium** | E06's "five 200-generation runs" includes a 120-generation checkpoint with `status: running` | `hybrid15_t020_s0.json`: `status running`, `generations_run 120`, `n_unique_evals -1`, no test, `search_hash 52ba2167` **[artefact]**; its last-50 gain is 7.90 %, outside the quoted 0.085–1.51 % **[measured]** | The cap-binds evidence is four completed 0.5B runs; the 1.5B run never reached 200, so it cannot show the cap binding, and the quoted range silently excludes it | Correct the row to "four completed 200-generation runs on 0.5B; one 120-generation 1.5B checkpoint"; finish or drop the 1.5B run; state which runs the range covers | Recount `status`/`generations_run`; quote the range with its run set |
| **S7** | **Medium** | `patience=40` was one generation from firing at 10 % | `hybrid_t010_s0` longest non-improving streak 39 **[measured]**; `patience` at `:638` | "Never fired" is a 1-generation margin; a rerun can stop early and truncate the trajectory the cap argument rests on | Report the max streak per run; raise patience or state the margin; do not use the rule as convergence evidence | Recompute on the grid; seed 1 |
| **S8** | **Medium** | `init_fitness` and `history[0]` are different fidelities in one record | `run` uses the flat fitness for `start_chromosome` `:1080`; `evolve_staged` measures the parent at the last stage `:688`; retimed record: `init_fitness_screen 1.49838` vs `history[0] 1.48972` **[artefact]** | A reader computing start→best gain mixes 8 K and 64 K; E10's "starting KL" and the convergence curve are not one scale | Name the stage in both fields (`init_fitness_screen`, `history_0_stage`) and add `init_fitness_final`; quote the matching pair in prose | Assert the tags on one staged run |
| **S9** | **Medium** | The random arm's reported 64 K fitness is the **8 K winner**, not the 64 K best of its sample | `random_search_staged:833-851`: `best` is updated on `best_screen`, then escalated once; 3,200 screening draws at 8 K **[code]**; probe 18 measures 8 K sign accuracy for a one-rung move at 0.80 **[artefact]** | The random comparator is selected at the screening fidelity and reported at the finalist fidelity, so its number is not the best of its sample under the metric it is quoted on; the searching arms select at 64 K. The size of the bias is not quantified here | Escalate the top-k screening draws (k = 4 or 16) and report the best at 64 K; no steering is added, because the sampler still ignores fitness | Rerun the random arm; compare its 64 K value with the 8 K winner's |
| **M1** | Low | "Budget-neutral by construction" is rung-neutral, not MAC-exact | Mixed: 586/967, 679/966, 624/957 exact-zero by target; SVD: 559/967, 682/966, 638/957; prune: 859/967, 921/966, 933/957; max 17,280 MACs = 0.0035 pp; 33–43/1,000 rejected **[measured]**; `basis_for_the_two_thresholds` line 74 says "budget-neutral" | Wording only; the band is 0.5 pp, so no result changes, but E03's paper quote claims the constraint is preserved exactly | Reword to "rung-neutral; measured MAC residual ≤17,280 (≤0.0035 pp), rejected if the band is hit" | Probe table |
| **M2** | Low | `search_hash` covers the config dict, not runtime overrides | `config.py:99`; a run with `p_op_switch=0.9` reports the same `search_hash` `6e24924f` as the config's 0.3 **[measured]** | E18's "(seed, config, db hash)" reproducibility holds only if the executed config is the file; a CLI override leaves the hash unchanged | Fold effective overrides into the search hash, or refuse them on the grid path | Two override runs differ in hash |
| **M3** | Low | `mutation_counts` counts candidate mutations, not accepted children | Incremented inside `mutate` `:489-505`, before any evaluation; retimed 956 cross-type over 3,200 children **[artefact]** | Cannot attribute the final allocation to a mutation; the outcome field is the right evidence | Record accepted-child counts if the trajectory is discussed | Instrument the accept branch |
| **M4** | Low | E07's "16 parents / 64 offspring" misreads EvoPress Algorithm 1 | The algorithm has one parent `x(t)` and λ offspring; Table 6 uses 16 offspring in the super-fast setting **[paper]** | The inherited value is defensible; the parenthetical is not, and a panel that opens the paper sees the error | Say "λ = 16 offspring per generation; EvoPress's super-fast setting also uses 16" | Quote Alg. 1 |

---

## 5. Measurements

### 5.1 Where a random start lands, and whether both split directions fit

The band is **2,469,807 MACs** at every target. One cross-type step (one MLP rung 1,290,240 minus one
attention rung 114,688) is **1,175,552 MACs**, so the band is **2.10 steps** wide and the window in
which a single move fits in either direction is only 118,703 MACs (4.8 % of the band).

| Target | Random starts drawn | Offset from ceiling, mean (min…max) | Both directions fit | Cost-increase only | Cost-decrease only |
|---|---|---|---|---|---|
| 10 % | 200 | −1,826,259 (−2,466,022…−1,176,550) | **18 (9.0 %)** | 182 (91.0 %) | 0 |
| 20 % | 200 | −1,798,215 (−2,458,700…−38,988) | **9 (4.5 %)** | 185 (92.5 %) | 6 (3.0 %) |
| 30 % | 200 | −278,853 (−2,410,675…−2,483) | **0** | 12 (6.0 %) | 188 (94.0 %) |

`both_directions_fraction` is the share of random starts from which a 1.175 M move fits **up and
down without repair**. The repair can create room on the high side (by compressing other blocks) but
not on the low side (decompression is undone), which is why the accepted-move table below shows both
directions at 30 % even though no start has the headroom **[deduced from the tables]**.

### 5.2 Cross-type acceptance and direction, 1,000 draws per parent

Signs are **MAC deltas**, `attention` then `MLP`: `-+` = attention cheaper, MLP dearer (attention
share falls); `+-` = attention dearer, MLP cheaper (attention share rises); `++` = both dearer.

| Target | Parent | Offset | Accepted | Rejected | `-+` | `++` | `+-` | Share shift, mean |
|---|---|---|---|---|---|---|---|---|
| 10 % | random start | −1,460,966 | 631 | 369 | 516 | 115 | **0** | −0.000526 |
| 10 % | uniform allocation | −168,678 | 1,000 | 0 | 483 | 0 | 495 | +0.000236 |
| 20 % | random start | −2,407,244 | 878 | 122 | 512 | 366 | **0** | −0.000385 |
| 20 % | uniform allocation (at floor) | −2,456,268 | 505 | 495 | 505 | 0 | **0** | −0.001029 |
| 30 % | random start | −85,043 | 1,000 | 0 | 533 | 0 | 467 | +0.000342 |
| 30 % | uniform allocation | −99,763 | 1,000 | 0 | 483 | 0 | 495 | +0.000355 |

At the two uniform parents, 22 further children are `-0` (attention cheaper, MLP total exactly
unchanged): a within-type repair, not a split move. They are omitted from the sign columns above.

The 200-generation 20 % run reports `attention_share_shift = −0.00710` **[artefact]**. Its first
cross-type move could not have been `+-`; the negative shift is consistent with that constraint.
The control in §5.3 shows later moves can go either way, and the record has no per-generation split,
so the endpoint alone cannot say which happened.

### 5.3 The space range vs what the mutation reaches

The global set of per-type MAC totals is an exact sum-set over 24 blocks × ladder rungs. Recomputed on
`1c7c0d02` (audit arithmetic, same method as probe 20 §1). The last two columns are an 80-generation
`evolve` run from the production start with `p_cross_type=1`, `p_op_switch=0` and a **synthetic**
objective that maximises or minimises attention's share; they are a reachability control on the
mutation graph, not KL results.

| Target | Global reachable share | Start share | 80-gen maximise | 80-gen minimise | First accepted move |
|---|---|---|---|---|---|
| 10 % | 3.57 – 14.39 % | 9.12 % | 12.00 % (83 % of max) | 3.57 % (global min) | no `+-`; only `-+`/`++` |
| 20 % | 4.25 – 17.13 % | 10.90 % | 14.43 % (84 % of max) | 4.27 % (min 4.25) | no `+-`; only `-+`/`++` |
| 30 % | 5.27 – 21.17 % | 13.08 % | 17.46 % (82 % of max) | 5.27 % (global min) | both `+-` and `-+` |

The wide range is real and the mutation can traverse most of it over a run; it is not a frozen split.
But the **first** cross-type move from the production start is one-way at 10/20 %, and the
high-attention extreme is not reached by the 80-generation control (82–84 % of the range). A single
endpoint shift therefore cannot be read as a KL preference without the per-generation trace; it is
also not evidence that the split is fixed, which the minimiser and maximiser both contradict.

### 5.4 What the random arm samples vs what a random allocation looks like

600 draws each, same problem (20 % target, 48 blocks, max rung 12 attention / 7 MLP):

| Sampler | Mean L1 rung distance from start | Max | Per-block rung coverage, mean | Distinct allocations |
|---|---|---|---|---|
| `mutate(start)` (the arm) | **4.5** | 9 | **3.71** of 8–13 | 596 / 600 |
| `random_allocation` repaired | **152.4** | 196 | **10.50** | 600 / 600 |

The mutation shell is structurally bounded: 1–3 same-type swaps (≤6 rung-steps) plus at most one
cross-type move (2) plus repair. The 3,200 draws of the real arm cannot leave that neighbourhood.

### 5.5 Stored runs: start-to-final share, plateaus, fidelity

| File | Status / gens | `history[0]` | best | Search removes | Final is | Longest no-improve streak | Last-50 gain | `init_fitness_screen` |
|---|---|---|---|---|---|---|---|---|
| `hybrid_t010_s0` | done / 200 | 2.7468 | 0.1376 | 95.0 % | 5.0 % of start | **39** | 0.085 % | — |
| `hybrid_t030_s0` | done / 200 | 8.9159 | 0.7936 | 91.1 % | 8.9 % | 15 | 0.195 % | — |
| `f61_flat8k_t020_s0` | done / 200 | 1.3271 | 0.3837 | 71.1 % | 28.9 % | 11 | 0.665 % | 1.3271 |
| `f61_staged_t020_s0` | done / 200 | 1.2824 | 0.3647 | 71.6 % | 28.4 % | 19 | 1.506 % | 1.3271 |
| `f61_staged_retimed_t020_s0` | done / 200 | 1.4897 | 0.3486 | 76.6 % | 23.4 % | 10 | 1.508 % | 1.4984 |
| `hybrid15_t020_s0` | **running / 120** | 2.9442 | 0.3085 | 89.5 % | 10.5 % | 3 | **7.900 %** | — |

"Final is x % of start" is `best/h0`: the start supplies the scale the search removes, not a
component of the final. What the stored runs do **not** give is a same-target start gap: the only
quoted pair (0.567 vs 0.626) is a 20 % fixed-rule result against a 10 % random result on another
build, so it cannot be used to size the start confound. That is S5, and it is why S4's remedy is a
paired start rather than another arithmetic correction **[unverified]**.

### 5.6 Production dispatch, demonstrated with tagged stub fidelities

| Call | `meta["staged"]` | `best_fitness` | Fitness function that produced it |
|---|---|---|---|
| `uniform_prune` (static) | False | 100.0 | `flat_8k` only |
| `hybrid` (searching) | True | 30.0 | `final_64k` (after `flat_8k` for the 3 init restarts and `screen_8k`/`mid_32k` per generation) |
| `random` (searching) | True | stage-3 value | the **8 K winner**, escalated once (`best_screen` at `:839`, escalation at `:848-851`) |

`fixed_operator`: `init="fixed"`, `init_restarts=1`, start attention share 0.1281, initial allocation
is the uniform fixed-rule allocation **[measured]**. `search_hash` with `p_op_switch=0.9` equals the
config hash at 0.3 **[measured]**.

### 5.7 Level swaps: rung-neutral, not MAC-exact

| Target / operators | Exact zero | Non-zero | Max abs delta | Rejected |
|---|---|---|---|---|
| 10 % mixed | 586 / 967 | 381 | 17,280 MACs (0.0035 pp) | 33 / 1,000 |
| 20 % mixed | 679 / 966 | 287 | 17,280 | 34 / 1,000 |
| 30 % mixed | 624 / 957 | 333 | 17,280 | 43 / 1,000 |
| 10 / 20 / 30 % all-SVD | 559 / 682 / 638 | 408 / 284 / 319 | 17,280 | same |
| 10 / 20 / 30 % all-prune | 859 / 921 / 933 | 108 / 45 / 24 | 768 | same |

The residuals are the prune↔SVD pairing deltas at the raised/lowered rungs; the all-prune row's 768
appears when a dense block is raised and the random operator happens to be SVD. Relative to the
0.5 pp band this is 0.0035 pp — no result changes, but the sentence is wrong.

---

## 6. Basis — what the literature rows actually support

| Row | Source (verified in the local PDF) | What the source supports | What it does **not** support |
|---|---|---|---|
| E01 | EvoPress arXiv:2410.14649, §3, Algorithm 1: one parent `x(t)`, λ offspring, `selectTopKFittest`, elitism appends the parent at the last step | A (1+λ) hill climber with a KL-to-dense objective and multi-step selection | Thm 3.1's convergence guarantee: it assumes a linear fitness and a uniform step size; the register says this and must keep saying it |
| E03 | Same, §3: "a second unit is sampled until one with a matching level step size is found, and its compression level is decreased" | The constraint-preserving swap device | Our within-type restriction is an adaptation: EvoPress has no attention/MLP step-size split; the matching step is automatic here, not sampled. Our swap is MAC-exact only for equal-cost steps (M1) |
| E07 | Same, Algorithm 1 and Table 6: 16 offspring in the "super-fast" setting; Table 8 uses 32 for depth pruning | λ = 16 offspring is a published setting | "16 parents / 64 offspring": there is one parent; 64 appears in the paper's illustrative sentence, not the algorithm |
| E14 | Same, §3 and Table 8: tokens grow as survivors shrink | The schedule shape (screen cheap, escalate survivors, final on the largest block) | The exact 16/4/1 sizes are ours; the row's LIT-A + OWN-E split is correct |
| B06 | Same, Algorithm 1 initialization: `sampleUniformly()` over `initialCandidates`, then top-1 | A *uniform random initial allocation* is the published start | The random **arm** in this repo draws mutations of one such start, not uniform allocations (S3) |
| E10 | Same initialization; plus our H3 measurement | Random ×3 is a uniform-sample-then-select-top-1 start | The contract's three-number set is not one comparison (S5) |

Two wording consequences follow from the table, and both are small edits:

1. E03's "budget-neutral by construction" → "rung-neutral; the measured MAC residual is ≤17,280
   (≤0.0035 pp), and a draw that leaves the band is rejected". The band's rationale does not need
   exactness — 0.0035 pp is 140× below the 0.5 pp width — but the current sentence makes a stronger
   claim than the code delivers.
2. B06's LIT-A citation should be attached to the **initial draw** (`random_allocation`), not to the
   random arm's sampler. The arm as built is a local random walk; that is a legitimate comparator
   only if it is named as one and, preferably, paired with the uniform row.

---

## 7. Power, initialisation and what the grid can show

The nine checks in `references/experiment-validity-checks.md`, answered for this search:

| Check | Answer |
|---|---|
| 1. Equal opportunity (scope, objective, curvature, calibration, completeness, compute, decision pathway) | Scope/objective/calibration yes (B02, tests); **compute schedule no** at the reporting stage (S2) and in the random arm's finalist escalation (S9); decision pathway yes — no stored error steers a choice (`_operator_for` is a declared rule) |
| 2. Stored diagnostic predicts the executed function | Not applicable to the search; the probe uses `block_error` only as a labelled surrogate and no production path reads it |
| 3. Search space is what the chromosome claims | The chromosome represents 48 genes; the mutation reaches the global split minimum and 82–84 % of the global maximum over 80 generations, but the first move is one-way at 10/20 % and the endpoint is not a KL identification (S1) |
| 4. Effect > selection optimism | Handled by the staged schedule and probe 18 (0.80/0.93/1.00 sign accuracy at 8/32/64 K) for the searching arms; **not** for the random arm, whose reported value is selected at 8 K (S9); not re-measured here |
| 5. Effect at every budget | The 10 % geometry is different: only 9 % of random starts have headroom for a two-way move, and the accepted first move is one-way at 10/20 % (S1) |
| 6. Realised-cost matching | `matching.py` implements the anchor rule; the F7 audit owns it. This audit only notes that the arms' starts are not matched (S4) |
| 7. Can the criterion fire? | `patience=40` nearly fired at 10 % (39); the 200-generation cap binds on the four completed runs (S6/S7) |
| 8. Evaluation sample is what it says | Whole-stream 2,048 test protocol is the current path (V13/D07); not re-run here |
| 9. Fitness resolved for the moves | Probe 18 is the evidence; the staged schedule is the remedy |

**What the grid can show.** With 3 seeds and per-seed starts, the arm comparison can detect an effect
larger than the seed + start spread. It cannot attribute a small effect to the operator bit while the
starts differ and the fixed-target start gap is unmeasured (S4), and it cannot support "the split is
searched in both directions" at 10/20 % (S1). The honest pre-grid statement is: *the hybrid is
compared against restricted searches from independent random starts; the split result is the
direction the mutation can reach at that budget, and the start contribution is reported per arm.*
Anything stronger needs the S1 and S4 fixes.

---

## 8. Defence question bank

| # | Question | Strongest available answer | Still needed |
|---|---|---|---|
| 1 | "At 20 % your attention share only falls. How is that a search over the split?" | The first move is not a free choice: the band is 2.1 steps wide and the random start sits at the floor, so the first accepted move cannot be `+-`; it is `-+` or `++`. But the split is searchable — an 80-generation control with a share-maximising objective reaches 14.43 % from 10.90 % — so what we cannot do is read the endpoint alone as a KL preference | Record the per-generation split; S1 rewording or a budget-exact move |
| 2 | "Is the random arm a real random search?" | As built, no: it is a mutation shell around one uniform start. The uniform-repaired sampler is implemented and is the fair variant. Its reported 64 K value is also the 8 K max, so it is selected at the wrong fidelity | Rerun, relabel, or escalate top-k |
| 3 | "Are the static baselines scored on the same metric?" | Not today: 8 K vs 64 K. The same allocation moves 0.0034 nats between them | S2 one-line fix |
| 4 | "Did every arm start from the same allocation?" | No. Same seeds, different starts; prune/SVD differ by ~140 L1 steps. Experiment 6.1 paired starts; the grid does not | S4 pairing |
| 5 | "How much of the result is the search and how much is the start?" | The search removes 71–95 % of the start KL; the reported final is 5–29 % of the start. A same-target start gap is unmeasured, so the size of the confound is open | Per-seed start table |
| 6 | "Why 3 seeds?" | E09; three seeds bound the seed spread, not the start spread. The grid's spread is the evidence | Run the grid |
| 7 | "Does the 200-generation cap bind?" | On four completed 0.5B runs, yes: last-50 gain 0.085–1.51 %, stagnation never fires. The 1.5B file is a 120-generation checkpoint | Correct E06; finish or drop the 1.5B run |
| 8 | "Why does patience never fire?" | It nearly did: 39 generations without improvement at 10 %, one short of 40 | Report the streak or raise patience |
| 9 | "Is a level swap budget-neutral?" | Rung-neutral. MAC residual ≤17,280 (0.0035 pp) from the SVD/prune pairing; 3–4 % of draws are rejected at the band edge | Reword |
| 10 | "Where does 4.25–17.17 % come from?" | It is the global sum-set of per-type MACs. The 80-generation control reaches 82–100 % of that range in each direction, but the first move from the start is one-way at 10/20 % | Relabel and add the trajectory |
| 11 | "Is λ = 16 from EvoPress?" | Yes, as the offspring count in the super-fast setting; there is one parent, not 16 | Fix E07's parenthetical |
| 12 | "Can I reproduce a run from the JSON?" | Yes, with the provenance commit and the config; overrides are recorded but not in `search_hash` | M2 fix |

---

## 9. Staged roadmap

**Blocking the grid**

1. S1: record the per-generation split and phrase the endpoint correctly. The split is searchable —
   the 80-generation control moves it both ways — but the first move is one-way at 10/20 %, so an
   endpoint shift alone is not a KL preference. Either add a budget-exact move / start-position
   control, or restrict R10's wording. The reporting half is free; the wording half changes a
   contribution sentence and is an adviser item.
2. S2: score the static arms on the finalist stage (one eval each, ~9 runs). This is a one-line
   dispatch change and removes a mixed-fidelity column.
3. S4: pair starts across arms per (target, seed), and give `fixed_operator` the same random ×3
   start. This changes `search_hash` for every run, so it lands before the grid or not at all.

**Before freeze**

4. S5: re-measure the fixed-rule vs random ×3 start on one build/target; replace CONTRACT
   §"Initial parent" and ADVISER_PACK §2.2's three-number sentence.
5. S6/S7: correct E06's run set and add the 39-generation streak to E08's evidence.
6. S8: name the fidelity in `init_fitness`/`history[0]`; add `fitness_fidelity` to every run record.

**Before the grid (reporting, no hash change if optional fields)**

7. Record the per-generation split (`per_type` per generation) so a one-way trajectory is visible.
8. Record accepted-child mutation counts, or drop the trajectory claim that needs them.
9. S9: escalate the top-k random screening draws (k = 4 or 16) and report the best at 64 K; this
   keeps the arm no-selection and removes the 8 K winner's curse.
10. Fold runtime overrides into `search_hash` or refuse them on the grid path.

**Optional / extension**

11. Re-derive the band width from the exact cross-type step (2.1 moves) rather than the repair
    inset; the 0.5 pp width currently leaves a 4.8 % window for two-way moves. This is the clean
    version of S1 if the exact-budget move is adopted.

---

## 10. Reproducing the numbers

```bash
cd C:/Users/joshua/vsjycode/thesis-evolutionary-pruning
PYTHONPATH=src .venv/Scripts/python.exe docs/audit/probes/probe_search_audit.py
# writes docs/audit/probes/out/probe_search_audit.json and its .txt summary
PYTHONPATH=src .venv/Scripts/python.exe -m pytest \
  tests/test_search_budget.py tests/test_staged_search.py tests/test_housekeeping.py -q
# 25 passed in 22.42s at faadcda
```

The probe reads the database's stored entries and the result JSONs only: no model, no GPU, no
calibration pass. It asserts `config.build_hash == db.build_hash` before measuring, and records the
`algorithm.py` SHA-256 and the git commit in the output. Two inputs are synthetic and labelled: the
block-error surrogate in §5.6's start-pairing demonstration, and the ±attention-share objective in
§5.3's split control. Neither is a quality result; the second is a reachability control on the
mutation graph, and §5.3 uses it only to show that the split is not frozen.

**One command per ranked issue**

| Issue | Command that would settle it |
|---|---|
| S1 | Re-run the probe after the cross-type fix; require both sign pairs at 10/20/30 % |
| S2 | `experiments.py --arms uniform_prune uniform_svd fixed_rule --targets 0.2 --n-fitness 192`; inspect `best.fitness` |
| S3 | One target/seed with `random_allocation` as the sampler; compare to the shell row |
| S4 | Print `start_chromosome` rungs for all arms at one (target, seed); require equality |
| S5 | One fixed-rule allocation + one random ×3 start at 20 % on `1c7c0d02`; quote both with the hash |
| S6 | `grep -l '"status": "running"' outputs/results/*.json`; recount `generations_run` |
| S7 | Recompute the longest non-improving streak from `history` in every result JSON |
| S8 | Compare `init_fitness_screen` and `history[0]` on one staged run; assert their stage labels |
| S9 | Escalate the top-4 random screening draws and compare their 64 K best with the current single escalation |
