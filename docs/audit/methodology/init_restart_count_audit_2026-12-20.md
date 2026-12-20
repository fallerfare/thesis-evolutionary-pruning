# Initialisation restart count — random ×3 vs random ×1

**Date:** 2026-12-20
**Object:** why the search starts from the best of three random feasible allocations
(`search.init = "random"`, `search.init_restarts = 3`) rather than a single random draw;
whose decision it is; its literature basis; the cost of `init_restarts = 1`; and whether ×3 is
a fairness or rigour improvement.
**Audited against:** `AGENTS.md` (alignment-v2), `CONTRACT.md` §IV.E, `08_SEARCH` E10/E18,
`0_DECISION_MATRIX`, `ADVISER_PACK` §2.2 + §7, `14_FREEZE_GATE`, Ch. 3 §3.5.4 / Algorithm 2 /
Table 3.8, `arbitrary_decision_values_audit_2026-12-16` V51, `methodology_audit_2026-12-10` §H3,
`evolutionary_search_audit_2026-12-17` S4/S5, `initialization_fairness_audit_2026-12-20`, and the
source at `814e822` (`src/evohybrid/algorithm.py`, `experiments.py`, `config.py`).
**Reproduction:** static code reads, stored result records, and the local EvoPress PDF text
(`scratch/refs/txt/evopress.txt`). No model forward pass and no search were run: the question here
is design provenance and cost, not a performance comparison. Timing arithmetic is in §5.
**Not checked:** any search-performance difference between ×3 and ×1 (no such measurement exists in
the repository; see §8).

---

## 1. Verdict

| Question | Answer |
|---|---|
| Why is it ×3 and not ×1? | It removes a bad single draw at negligible cost. H3 (`methodology_audit` §H3) established that the starting allocation dominated the reported result (proxy start 2.865 vs fixed-rule 0.567 KL at 20 %) and required the proxy-steered start to go; the implemented answer was a uniform random start with three restarts keeping the lowest-fitness draw (`08_SEARCH` E10; `methodology_audit` §K.1). |
| Is ×3 literature-backed? | **No.** E10 is class **OWN-E**. EvoPress's Algorithm 1 initialisation is `sampleUniformly()` over `initialCandidates` and then `selectTopKFittest(..., K = 1)` — the *pattern* (random candidates, keep the fittest) is published, and EvoPress's text says "around 32" initial configurations (16 in its brute-force example). DarwinLM initialises from a **deterministic** uniform level sample (`UniformLevelSample()`), not random restarts. Ch. 3 Table 3.8 already says exactly this: "Sieberling et al. (2024); the restart count is this study's". |
| Which decision items declare it? | E10 in `08_SEARCH` (OWN-E, Decided adviser-accepted 2026-12-13); `0_DECISION_MATRIX` row E10 and the 2026-12-13 log entry; `CONTRACT.md` §IV.E ("Initial parent (approved 2026-12-13; E10)"); `ADVISER_PACK` §2.2 and §7 item 5; `14_FREEZE_GATE` row "Random initial parent, 3 restarts"; `AGENTS.md` Search; Ch. 3 §3.5.4, Algorithm 2 (`n_0 = 3`) and Table 3.8; `arbitrary_decision_values_audit` V51. E18 covers why it is `search_hash`-visible. |
| Cost of random ×1? | **Compute:** two fewer screening evaluations per (target, seed). At the measured 0.934 s median evaluation that is 1.87 s per shared start, ≈17 s over the 9 planned start cells, ≈0.004 % of the 0.5B grid. **Design:** it changes `search_hash` (`config.py:99` hashes the whole `search` dict), so existing records are no longer comparable and E10 must be reopened; the adviser-accepted wording in `CONTRACT` §IV.E, `ADVISER_PACK` and Ch. 3 §3.5.4 / Alg. 2 / Table 3.8 must be rewritten. **Risk:** unmeasured; a single draw can be a poor start, and the 200-generation cap binds on every recorded run so a poor start is not recovered by extra generations (final fitness is 5–29 % of start KL in the stored runs). |
| Does ×1 hurt the methodology? | Not structurally. A single shared random draw is a clean, declared design. What is lost is robustness against an unlucky start and the (weak) connection to EvoPress's multi-candidate initialisation. Nothing in the repository measures that loss, so the claim "×3 is needed" is also unproven — the evidence supports *random* vs *proxy-steered*, not 3 vs 1. |
| Is ×3 fairer or more rigorous? | **Fairer between arms: no.** Since 2026-12-20 the grid draws one shared start per (target, seed) and gives the same rung vector to every searching arm (`experiments.py:156-170`), so ×3 and ×1 treat all arms identically; sharing, not the count, is what makes the start fair. **More rigorous: only weakly.** ×3 reduces the chance that all arms in a cell share a pathological draw and is closer to EvoPress's published initialisation than ×1; but the count 3 is untuned and unmeasured, and selecting the lowest-fitness of three puts a small selection-optimism bias into the reported start fitness (`init_fitness_screen`), which is a min-of-3 statistic. |

**Recommendation.** Keep `init: random`, `init_restarts: 3`. It is adviser-accepted, hash-visible,
costs seconds, and has no measured counter-evidence. Do not claim the count is literature-backed;
the chapter's current wording ("the restart count is this study's") is the honest one.

---

## 2. What the code does

- `SearchProblem.start_chromosome(rng, fitness)` (`src/evohybrid/algorithm.py:710-729`): for
  `init == "random"`, `init_restarts > 1` and a fitness function, it draws `init_restarts` uniform
  random feasible allocations (`random_allocation`, band-repaired), evaluates each once at the
  screening fidelity, and returns the lowest-fitness draw with
  `{"init": "random", "init_restarts": n, "init_fitness": best_fit}`. With `init_restarts == 1` it
  returns `init_chromosome(rng)` with no screening evaluation and `init_fitness: None`.
- `random_allocation` (`algorithm.py:643-671`): one rung drawn uniformly per block from its ladder,
  an operator drawn uniformly from the arm's allowed operators above rung 0, band repair if needed.
  This is the uniform draw EvoPress's `sampleUniformly()` describes; there is no locality restriction.
- All four configs carry `"init": "random", "init_restarts": 3`
  (`configs/qwen05_probe.json:141-142`, `qwen05_smoke.json`, `qwen15_probe.json`, `qwen15_smoke.json`);
  `validate_config` accepts any integer `init_restarts >= 1` (`config.py:406-410`);
  `test_init_restarts_keeps_the_best_start` asserts exactly 3 calls and the min (`tests/test_block_error_proxy.py:157-171`).
- **Grid path (current code):** `experiments.py:137-170` draws one shared start per (target, seed)
  from a `hybrid` reference problem (`start_chromosome(np.random.default_rng([seed, 0x1F17]), fitness)`),
  which pays the 3 screening evaluations once per cell, and passes that chromosome to every
  searching arm (`adopt_allocation` projects it onto each arm's operators). `fixed_operator` now
  receives it (S4 fixed); the `hybrid_fixed_init` ablation is deliberately excluded
  (`initialization_fairness_audit_2026-12-20` §1). Recorded `init` is `"shared"`, `init_restarts: 1`,
  `init_fitness: null` on the arm records; the draw itself was ×3.
- `init_restarts` lives inside `search`, which is inside `search_hash` (`config.py:99`), so changing
  it is a hash event (E18).

---

## 3. Provenance — why three

1. `methodology_audit_2026-12-10` §H3 ("Initialisation dominates the result", High): the default
   proxy-steered start put the hybrid arm at its own worst point; the options listed were
   "Randomise the initial allocation (EvoPress samples uniformly); or run ≥3 inits per seed and
   report the distribution; or fix the init to the repaired proxy"; and "if init variance ≫ seed
   variance, restarts are mandatory".
2. Task 1.6 / §K.1 implemented `init: random` with `init_restarts: 3`, keeping the lowest-fitness
   draw; `08_SEARCH` decision log 2026-12-10 records "E10 changed to random ×3 (in code,
   adviser-gated)". No note explains why 3 rather than 2, 4 or EvoPress's ~32; it is the smallest
   count that is a selection over draws, matching the audit's "≥3 inits" language. The 200-generation
   cap was not involved.
3. `ADVISER_PACK` §2.2 put "random ×3" to the adviser as a declaration of an already-coded setting;
   §7 item 5 records acceptance on 2026-12-13. `CONTRACT.md:770-776` is the binding wording.
4. Note the option H3 actually named as a variance check ("run ≥3 inits per seed and report the
   distribution") is not what was built: the code keeps the best of three instead of reporting all
   three, so the variance across inits is not reported anywhere.

---

## 4. Literature basis

| Source | What it says | What it supports |
|---|---|---|
| EvoPress (arXiv:2410.14649), §3 / Alg. 1, verified in the local PDF text | `for i ← 1 to initialCandidates do candidate ← sampleUniformly(); …; x(1) ← selectTopKFittest(candidates, initialTokens, K = 1)` | The *pattern*: uniform random initial candidates, scored, fittest kept. Our `start_chromosome` is this mechanism with `initialCandidates = 3`. |
| EvoPress, §3 text / depth-pruning example | "we produce a number of initial configurations (around 32) … and take the fittest one"; "16 candidates for initialization" in an example | The count is the source's to set; ours (3) is **smaller** than the published setting, so ×3 is conservative relative to EvoPress, not an import of it. |
| DarwinLM (arXiv:2502.07780), §3.2 / Algorithm | Initialises from a deterministic uniform level sample (`UniformLevelSample()`) | No support for random restarts, and no contradiction of them — DarwinLM simply does not use this device. |
| `15_SOURCE_REGISTER` row 37 | EvoPress initialisation when the target falls between two levels: random candidates snapped to the neighbouring levels, fittest selected | Same pattern (random candidates, fitness selection); our band repair plus best-of-3 is a variant of it. |

E10 is classed **OWN-E**, not LIT-A: the decision row's basis says "Random starts are also what
EvoPress samples", which backs the random start, not the 3. Ch. 3 Table 3.8's basis cell already
separates the two ("Sieberling et al. (2024); the restart count is this study's").

---

## 5. Cost of random ×1

Measured anchors: `f61_staged_retimed_t020_s0.json` — 200-generation staged run, 11,248.6 s
(3.1246 h), median evaluation 0.934 s over 4,200 evaluations, of which 3,203 are screening;
`audit_fixedop_v4_t020_s0/hybrid_t0.20_s0.json` — 10,869 s (3.019 h), median 0.879 s. The screening
evaluation is the majority stage, so the median is a reasonable cost per screening draw.

| Item | random ×3 | random ×1 | Difference |
|---|---:|---:|---:|
| Screening evals per (target, seed) — shared start | 3 | 1 | −2 |
| Start wall time per cell (at 0.934 s) | 2.80 s | 0.93 s | **−1.87 s** |
| Per 200-generation run (11,248.6 s) | — | — | **0.0166 %** |
| Whole 0.5B grid: 9 shared starts (36 evolutionary + 9 random + 6 static runs; ≈116–120 h) | — | — | **≈17 s ≈ 0.004 %** |

These are `[calc]` from the stored timings; **no result number changes from the time saving**.

Non-compute costs of switching:
- **Hash:** `config.py:99` hashes the whole `search` dict, so `init_restarts` is in `search_hash`
  (E18). Every record made under the current hash (the v4 seed-0 runs, `audit_fixedop_v4_t020_s0`,
  the fixed-init ablation) would no longer be same-configuration comparable; the grid has not run, so
  nothing is lost if it happens before the grid.
- **Decision reopening:** E10 is adviser-accepted and `CONTRACT` §IV.E is binding; a change needs a
  new adviser item (or at least a recorded decision), plus edits to `08_SEARCH` E10,
  `0_DECISION_MATRIX`, `14_FREEZE_GATE`, `ADVISER_PACK` §2.2/§7, `AGENTS.md`, Ch. 3 §3.5.4,
  Algorithm 2 (`n_0 = 3`), Table 3.8, V51 and `Appendices-EG`.
- **Risk (unmeasured):** the search removes 71–95 % of the start KL and the final is 5–29 % of the
  start (`evolutionary_search_audit_2026-12-17` §5.5); with the 200-generation cap binding on every
  recorded run (E06), a bad single draw is not recovered by extra generations. How much worse ×1
  is on average is not measured (see §8). Conversely, ×1 is not worse by any measured margin either.

---

## 6. Fairness and rigour

- **Between-arm fairness — unaffected.** Under the current grid every searching arm (`hybrid`,
  `prune`, `svd`, `fixed_operator`, `random`) gets the same rung vector per (target, seed)
  (`experiments.py:156-170`; `initialization_fairness_audit_2026-12-20` §1). The count of restarts
  changes the distribution of that shared start, not who receives it. ×3 does not favour or
  disadvantage any arm relative to ×1.
- **Within-cell robustness — improved by ×3, unquantified.** Min-of-3 shrinks the chance that the
  whole cell is started from an unusually poor draw. Since the start sets the scale the search
  removes, this is a plausible improvement, but no stored measurement sizes it.
- **Literature fidelity — ×3 is closer, still not the source's count.** EvoPress samples several
  (≈32) initial candidates and keeps the fittest; ×1 is further from that procedure than ×3. The
  chapter already attributes only the random start to the source and calls the count this study's.
- **Selection optimism — a small cost of ×3 on a reported number.** The reported start fitness
  (`init_fitness_screen`) for a ×3 start is `min` of three screening draws, so it is biased low
  relative to the population of random starts; ×1 is one unbiased draw. This affects the quoted
  starting KL, not the held-out test KL or the arm-vs-arm comparison (all arms share the same start).
- **What is not rigorous either way:** the count 3 has no sensitivity check (no ×1 or ×5 arm), and
  the evidence cited for E10 in `CONTRACT.md:770-776` / `ADVISER_PACK` §2.2 is not a ×3-vs-×1
  comparison — it pairs a 20 % pre-C1 proxy-vs-fixed-rule pair (2.865 vs 0.567) with a 10 %
  different-build random-×3 value (0.626). The 2026-12-17 audit logged this as S5 and it is still
  open. `arbitrary_decision_values_audit` V51's "DEFENSIBLE (measured)" overstates the evidence for
  the count; the measurement supports random-initialisation vs proxy, not 3.

---

## 7. Recommendation

1. **Keep ×3** for the grid (E10 stands, adviser-accepted). Do not reopen it without a measurement.
2. **Fix the sentence, not the setting:** the wording should say the random start follows EvoPress's
   initialisation (uniform sampling, fittest of the initial candidates kept) and that three is this
   study's count; never imply 3 is published. The existing Ch. 3 §3.5.4 / Table 3.8 wording is
   already correct; `CONTRACT.md:770-776` should stop using the mixed-build three-number set (S5)
   and quote the same-build/target pair (or the re-measured v4 pair) only.
3. **If the count is ever defended empirically**, the cheapest measurement is the spread of
   screening KL over N uniform random starts at one build and target (it sizes what min-of-3 buys
   over min-of-1); that is a probe, not a grid arm, and belongs with the initialization-sensitivity
   question (`initialization_fairness_audit` §5), not the comparator set.
4. **Do not switch to ×1 for the grid.** It saves ≈17 s, changes `search_hash`, reopens an
   adviser-accepted decision, and the robustness it trades away is unmeasured in both directions.

---

## 8. Evidence limits

- No stored measurement compares ×3 and ×1 start fitness, final fitness, or test KL at the same
  build and target. The only measured initialization contrast in the repository is fixed-rule vs
  random ×3 (seed 0, 20 %, `fixed_init_hybrid_ablation_results_2026-12-20`), which is a different
  question.
- The 9 shared-start draws were made with mocked screening fitness in the 2026-12-20 fairness probe;
  their attention shares (7.7–15.4 %) show the spread of starts across seeds, not of fitness.
- E10's original evidence pair (2.865 vs 0.567) is on the pre-C1 database and pre-E11 mutation set;
  the 0.626 value is a 2-generation wiring check on a rebuilt database (`init_random_smoke.json`).
  None of the three is a v4 run.
