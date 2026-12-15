# Seeds, run-count arithmetic and the reproducibility claim — audit

**Date:** 2026-12-13 · **Branch:** `1.5b` (post-`bd8b892` "Apply F6") · **Model in scope:** both
**Scope:** what is actually decided about the number of seeds, what that number implies for the grid
size and its cost, and the four reproducibility claims that rest on it (E09, B10, E18/I09–I10, R05).
**Status:** documentation corrections applied in this commit (§4). Two items remain open and are
adviser-level, not documentation (§5).

**Claim tags.** **[code]** read at `path:line` · **[calc]** arithmetic on code/config values · **[measured]**
taken from a recorded probe or run artifact.

---

## 1. What the artifacts actually say

| Artifact | Statement | Status as written |
|---|---|---|
| `AGENTS.md` (design contract) | "Defaults: lambda = 16, 200 generations … >= 3 seeds" | stated as contract |
| `08_SEARCH` E09 | "3 (`seeds: [0,1,2]`); static arms run 1 seed… Keep 3 for searching arms" | **Proposed** |
| `11_BASELINES` B10 | "3 seeds for the four searching arms, 1 for the two static arms → **42 runs**" | **Proposed** |
| `CONTRACT.md`:912 | "Number of random seeds — at least three where applicable… Retain at least three independent seeds where computationally feasible" | **Proposed** |
| `01_RESEARCH_FORMULATION` R05 | falsification requires "≥3 seeds, non-overlapping paired-bootstrap intervals" | **Proposed** |
| `configs/qwen05_probe.json`:124, `qwen15_probe.json`:120 | `"seeds": [0, 1, 2]` **[code]** | implemented |
| `configs/*_smoke.json` | `"seeds": [0]`, 2 generations **[code]** | implemented (by design) |
| `config.py`:351 | `need(len(search["seeds"]) >= 1, …)` **[code]** | implemented |

**The number the paper will print is 3 for searching arms and 1 for static arms. Nothing in the
register, the contract, or the code freezes that number**, and the run count derived from it is wrong
in every place it appears (§2).

## 2. Findings

| # | Finding | Evidence | Severity |
|---|---|---|---|
| **S1** | **The seed count is unfrozen.** Three artifacts state it, all *Proposed*. `AGENTS.md` states ">= 3 seeds" as if it were contract, and **R05 — the falsification condition — is built on "≥3 seeds" while itself being *Proposed***. A panel can therefore attack the failure condition and the seed count in the same question | `08_SEARCH:19`, `11:18`, `CONTRACT:912`, `01:13` | High |
| **S2** | **42 ≠ 45.** "42" = 4 searching × 3 targets × 3 seeds (36) + **two** static arms × 3 × 1 (6). The default arm list has **three** static arms (`fixed_rule`, `uniform_prune`, `uniform_svd`) after B03 split the uniform arm → **45 runs** **[calc]** | `experiments.py:22-23,54,76` | High |
| **S3** | **The remedy is stale too.** "Run the 9 extra static seeds" fits two static arms; equalising three static arms to 3 seeds is **18 extra runs → 63** **[calc]** | `11:18`, `0_DECISION_MATRIX:111` | Medium |
| **S4** | **The cost table inherits the error, and overcounts the static arms even at 42.** 24.7 h / 66.1 h were computed as *N* runs × a *searching* per-run cost, so the 9 static arms were charged 3,201 evaluations each. Restated honestly: 36 searching runs × 3,201 evals × 0.59 h = **21.1 h** flat 8 K, and **56.7 h** staged at the register's own per-run staged cost; static arms add ≈9 min of forward passes + test | `13:34-35`; `sampling audit:433`; `[calc]` | Medium |
| **S5** | **"42" is written into a deliverable**, not just prose: the freeze board's housekeeping item literally says `"42 runs"` | `FREEZE_BOARD:23` | Low |
| **S6** | **Nothing enforces the seed claim.** Validation accepts `seeds: [0]` — the paper config and the 2-generation smoke config pass the same check, so "≥3 seeds" is an assertion about a file, not an invariant | `config.py:351` | High (cheap fix) |
| **S7** | **The static-arm exception exists only as one line of runner code** (`arm_seeds = seeds[:1] if arm in STATIC`). Defensible (static arms have no RNG; the seed is a label), but a DP arm would be in neither `SEARCHING` nor `STATIC`, so adding it as `dp` would silently run it 3×. (B09 was withdrawn on 2026-12-13, so the trap is now moot; the point stands for any future deterministic arm.) | `experiments.py:22-23,76` | Medium |
| **S8** | **The falsification instrument is underspecified.** R05 demands "non-overlapping paired-bootstrap intervals", while `11` says the paired bootstrap is over **windows** and "three seeds is a spread estimate, not a significance test — do not compute a t-test over three values". Nothing states whether the interval is per-seed, or pooled across seeds | `01:13`, `11:36-41`, `10_EVALUATION:22` | High (claim-level) |
| **S9** | **A seed-list change is a `search_hash` event and no row says so.** `search_hash` hashes the whole `search` dict, `seeds` included, so any change to the list makes every earlier run non-comparable — the same mechanism as the 2026-12-12 `p_cross_type` change, which *is* documented | `config.py:96`; precedent `08_SEARCH:21` | Low |

## 3. What is consistent (do not re-audit)

- **Split lineage is covered.** `split_seed: 0` sits under `build.calibration` **[code
  `configs/qwen05_probe.json`:49]**, so the calibration/fitness/test split indices are inside
  `build_hash`; changing them invalidates the database properly.
- **The seed reaches the record.** `result_to_dict` writes `"seeds": [meta["seed"]]` **[code
  `algorithm.py`:851]**; `I06`/`E18` describe reproducibility from `(seed, config, db hash)` correctly.
- **Initial parent and search use separate RNG streams** derived from one seed
  (`default_rng([seed, 0x1F17])` for the start chromosome, `default_rng(seed)` for the walk) **[code
  `algorithm.py`:967,578]** — so the initial draw is reproducible independently of the mutation walk.
- **Determinism has test coverage**: same seed ⇒ same result **[code
  `tests/test_search_budget.py:126`]**, and two database builds byte-identical (**probe 10**).
  `I09` correctly restricts the claim to the build, not to bf16 GPU kernels.
- **The one-seed caveat on every published number is stated** (`deviation_map` #12/#19, freeze-board
  F3 note, `14_FREEZE_GATE:41`).

## 4. Corrections applied in this commit

1. **45 everywhere**, with the arithmetic printed next to it: 4 searching × 3 targets × 3 seeds = 36,
   plus 3 static × 3 targets × 1 seed = 9 → **45** (`11` B10 + arm table, `08` E09, `0_DECISION_MATRIX`,
   `FREEZE_BOARD`, `13` cost table, `sampling audit` §1.1 S6 and §5).
2. **B10 promoted to *Decided* (the count only)** — the evidence exists (the runner's own arm list) and
   the open question was the number, which the recount closes. E09 and `CONTRACT`:912 stay *Proposed*:
   under `00_INDEX` §4 rule 4 a row changes to *Decided* only when the gate named in it clears, and the
   gate here is adviser sign-off.
3. **The B10 remedy is restated** as "equalise the static arms → 63 runs", with its cost, instead of
   "9 extra seeds".
4. **The cost table is restated twice**: 26.4 h / 70.8 h under the old (overcounting) convention that
   charges every run a full search, and **21.1 h / 56.7 h** with the static arms costed honestly.

## 5. Still open (adviser / code, not documentation)

| # | Action | Owner |
|---|---|---|
| O1 | **Freeze the seed count.** Sign E09/B10 off at 3 searching / 1 static, or adopt more (EvoPress used 16 seeds for its robustness claim, `15_SOURCE_REGISTER` #29). R05's failure condition depends on this number, so it must be signed before the grid | adviser |
| O2 | **Define the R05 interval**: per-arm, per-seed paired bootstrap over windows, reported as a range across seeds, with "non-overlapping" applied to the seed-level ranges. As written, R05 and §11 forbid each other | adviser + `10_EVALUATION` |
| O3 | **Code guard**: `len(search["seeds"]) >= 3` unless a `smoke: true` flag is set, plus a test; any deterministic arm added later must go in `STATIC` so its single seed is explicit rather than accidental (B09, which would have needed it, is withdrawn) | `config.py`, `experiments.py` |
| O4 | **One line in E18**: a change to the seed list changes `search_hash`, so it invalidates prior runs the same way `p_cross_type` did | `08_SEARCH` |

## 6. Arithmetic appendix

| Quantity | Value | Derivation |
|---|---|---|
| Searching arms | 4 — hybrid, prune, svd, random | `experiments.py:22,54` **[code]** |
| Static arms | 3 — fixed_rule, uniform_prune, uniform_svd | `experiments.py:23,54` **[code]** |
| Runs per target | 4×3 + 3×1 = **15** | **[calc]** |
| 0.5B grid, 3 targets | 15 × 3 = **45** | **[calc]** |
| "42" | 4×3×3 + 2×3 | the pre-B03 arm set |
| Equalised static (3 seeds) | 45 + 3×3×2 = **63** | **[calc]** |
| 1.5B scale check (1 seed) | 4×3×1 + 3×3×1 = **21**; total with 0.5B = 66 | `chapter3_methodology_audit:176` |
| Per searching run, flat 8 K | 3,201 evals × 0.59 h = **0.59 h** (0.66 s/eval) | `sampling audit` §5 **[measured]** |
| 36 searching runs, flat 8 K | **21.1 h** (in-loop 0.925 s/eval: 29.6 h) | **[calc]** |
| 45-run convention | 45 × 0.59 = **26.4 h** (old 42 × 0.59 = 24.6 h) | **[calc]** |
| Staged, per run | 66.1 h / 42 = 1.574 h | `13:35` arithmetic **[calc]** |
| 36 searching runs, staged | 36 × 1.574 = **56.7 h** (45-run convention: 70.8 h) | **[calc]** |

## 7. Verification commands

```bash
# the arm sets and the static-seed rule
grep -n "SEARCHING\|STATIC\|arm_seeds" src/evohybrid/experiments.py
# the seed list in the configs that will produce the paper's numbers
grep -n -A3 '"seeds"' configs/qwen05_probe.json configs/qwen15_probe.json
# the only enforcement of the seed count
grep -n "search.seeds" src/evohybrid/config.py
# determinism and the seed field in the record
grep -n "deterministic\|seeds" tests/test_search_budget.py
```

## Decision log

| Date | Change | Evidence |
|---|---|---|
| 2026-12-13 | Audit written. Run count corrected 42 → 45 in `08` E09, `11` B10 + arm table, `0_DECISION_MATRIX`, `FREEZE_BOARD`, `13` cost table, `sampling audit` §1.1 S6/§5; B10 → *Decided* (count); remedy restated as 63; cost restated at 21.1 h / 56.7 h (searching-only) | this file §2 S1–S9; `experiments.py:22-23,54,76` **[code]** |
| 2026-12-13 | Prior audits had already flagged the recount (`chapter3_methodology_audit` E09/B10 rows, `decision_items_audit` #191/#267, `methodology_v2_working_report` F-23); none had applied it to the register or the cost table, which is what this commit does | `chapter3_methodology_audit:176,235,267`; `decision_items_audit:191,267` |
