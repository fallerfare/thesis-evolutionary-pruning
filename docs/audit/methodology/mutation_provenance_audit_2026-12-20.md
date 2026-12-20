# Mutation provenance audit: our search vs EvoPress and DarwinLM (2026-12-20)

**Audit question.** How do our evolutionary-search mutations differ from EvoPress and DarwinLM,
especially the level switch and the cross-type move — and do either of the published methods have a
cross-type switch?

**State of this document.** Written against the working tree at `main` commit `3399922`
(2026-12-20 09:02 +08:00; `SEARCH_CODE_VERSION = 4`, `src/evohybrid/algorithm.py`), the EvoPress
upstream `main` at commit `a66a6974e91d27ede9043f07f885709732a9a9b1` (2026-06-14) and the DarwinLM
upstream `main` at commit `3596da3973224da83255363a4fbe6757d569dc8c` (2025-02-21). Both repositories
were cloned to `scratch/refs/` for this audit; the local DarwinLM copy at
`Documents/cruel-angels-thesis/code/DarwinLM-main` is byte-identical to the clone after line-ending
normalisation. The papers are the local PDFs
`docs/misc/sources/EvoPress-...2410_14649.pdf` and
`docs/misc/sources/DarwinLM-...2502_07780.pdf`. No code, config, model run or register row was
changed; this is a source audit with arithmetic on declared mutation parameters. Tags: **[code]**
`path:line` in the named repository, **[paper]** verified in the local PDF, **[deduced]** arithmetic
from the two, **[prior]** a stored audit result, **[unverified]** needs a run.

**Scope.** The mutation operators only: what is mutated, inside which type/group, with what
intensity, and how the budget is preserved. Selection, multi-fidelity token schedules, objectives and
DarwinLM's training-aware selection are out of scope except where they change what a mutation is.
Operator mathematics and the search's measured behaviour are in
`evolutionary_search_audit_2026-12-17.md` and `cross_type_redesign_audit_2026-12-17.md`; they are
not re-run here.

---

## 1. Verdict

**The level switch is the published construction in both methods; the cross-type move and the
operator switch are ours, and neither published repository has a cross-type switch.** The
expectation that EvoPress or DarwinLM "should" have one is not supported by the source: both go out
of their way to avoid moving budget between attention and MLP, and EvoPress explicitly names removing
that restriction as future work.

| Mutation | Ours (`src/evohybrid/algorithm.py`) | EvoPress (three search scripts) | DarwinLM (`evo_struct_prune_search.py`) | Finding |
|---|---|---|---|---|
| Within-type level switch | `_level_swap` `:481-499`; rung ±1 on two blocks of one block type, type drawn 50/50 | Depth: dropped↔kept swap inside one sub-block type, type drawn 50/50. Sparse: level ±1 on any two linear layers. Quant: bit-level ±1 inside one same-size layer group | level ±`step_size` on two layers of one projection-name group (q_proj, o_proj, gate_proj, up_proj, down_proj, …), group chosen proportional to its layer count | **Same construction in all three.** Equal-step exchange inside a pool; no cross-pool exchange |
| Cross-type move | `_cross_type_one_rung` `:501-562`; one rung up in one block type and one down in the other, band repair absorbs the remainder; kept only if the raised type's MAC total changed | **Depth: none.** Equal numbers of attention and MLP modules are removed, swaps are same-type only; the paper leaves relaxing the constraint for future work. **Sparse: no type in the chromosome** — every linear layer has the same 1M-weight step, so an ordinary level switch can move weight between an attention layer and an MLP layer; no type split is tracked or reported. **Quant: none by default** — swaps only between equal-weight projections (`--group_rule size`); a non-default `none` mode allows cross-size moves through a bit-target repair loop | **None.** Paper: "we never swap sparsity levels between an attention and an MLP module"; code only mutates inside one projection-name group | **Not present as an operator in either.** Ours is an adaptation forced by type-specific counted-MAC ladder steps (MLP rung 11.25× an attention rung at 0.5B), not a borrowed operator |
| Operator switch (prune ↔ SVD at a fixed rung) | `_op_swap` `:581-598`; probability 0.3, gated by `pairing_ok` | None — each run searches one compression family (depth, sparsity or quantization); the family is not a gene | None — one structured-pruning (column/head removal) family | **Ours only** |
| Crossover / recombination | None; one parent, λ = 16 offspring | None; one parent, `population_size` default 1; the paper argues against crossover | None; one parent, offspring produced by mutation | None in all three |
| Budget-preservation device | Band on actual counted MACs; repair on random starts and cross-type children; level/operator children checked and redrawn | Exact by construction: equal level steps (matching step size) or fixed per-type removal counts | Exact by construction: equal level steps within a group; attention and MLP step sizes differ but are never exchanged | EvoPress/DarwinLM do not need a band or repair for their level switch; ours does because the operator bit and the two ladders break exactness |

**Bottom line for the thesis.** The Chapter 3 sentence "The cross-type move and the operator switch
are this study's additions; the level switch is the published mutation" (`CSC198_Chapter3_draft.md`
§3.5.4) is supported by both repositories and both PDFs. The one factual error found is in the
decision register, not the chapter: `08_SEARCH.md` row E12 says "EvoPress's level-switch mutation
applies one swap per child" — EvoPress makes one `LevelSwitchMutation` call per offspring
(Algorithm 1), but each call draws `min(U1, U2)` with `U ~ U{1,3}`, i.e. 1–3 swaps at mean 1.56, and
its Appendix B.1 / Table 4 ablates exactly that distribution [paper].

---

## 2. Our mutation set, as built

Source: `src/evohybrid/algorithm.py` (commit `3399922`, `SEARCH_CODE_VERSION = 4`).

- **Chromosome.** One `(operator, rung)` pair per searchable block; 48 blocks on 0.5B (24 attention,
  24 MLP), 56 on 1.5B [code `:58-67`]. Two block types only: `attention` (q+o) and `mlp`
  (gate+up+down). Within a type the rungs are equal-cost by construction: one attention head is
  114,688 counted MACs, one MLP rung 1,290,240 at 0.5B (`AGENTS.md` §"Model and budget"; ratio 11.25;
  at 1.5B 10.50) [paper/contract].
- **Level switch** [code `:481-499`]: pick a block type with probability 0.5; pick a raisable block
  of that type (`rung < max_rung`) and a lowerable block of the same type (`rung > 0`); raise the
  first by one, lower the second by one; a block raised out of dense draws its operator uniformly
  among the arm's allowed operators, and a block lowered to rung 0 becomes dense. If the pick is the
  same block or the child leaves the MAC band, the draw returns nothing and is retried (up to 40
  attempts per level switch); no repair is applied to a level switch. Equal rungs within a type makes
  this rung-neutral; with mixed operators it is not MAC-exact because the SVD entry paired to a prune
  rung can differ (measured max 17,280 MACs on a child, 0.0035 pp) [prior, `evolutionary_search_audit_2026-12-17.md` §M1].
- **Number of level switches per child** [code `:605-612`]: `target_k = clip(Poisson(2), 1, 3)`, then
  each of `target_k` switches applied sequentially to the same copy, each with its own 40-attempt
  loop. Realised 1.94 level switches per child over 3,200 children in the recorded 200-generation run
  [prior, `08_SEARCH.md` E12 evidence].
- **Cross-type move** [code `:501-562`, `:613-623`]: attempted once per child with probability
  `p_cross_type = 0.3`; direction drawn 50/50 (raise attention/lower MLP, or the reverse); one rung
  up in the raised type and one rung down in the lowered type; if the child is outside the band the
  same `_repair` used for random starts moves single blocks toward the band, and the child is kept
  only if the raised type's actual MAC total changed (otherwise it is redrawn, up to 40 times). The
  direction, rejection reason and residual are recorded per draw (`_note_cross`, `cross_stats`).
- **Operator switch** [code `:581-598`, `:624-630`]: attempted once per child with probability 0.3;
  picks a compressed block whose allowed set has more than one operator and flips to another allowed
  operator at the same rung, gated by the stored `pairing_ok` flag for that (block type, rung);
  keeps the first feasible child.
- **No crossover.** Elitist (1+λ): one parent, 16 children (`lambda = 16`), parent survives; a child
  replaces the parent only with a strict fitness improvement above the 1e-12 margin.

---

## 3. EvoPress (arXiv:2410.14649; upstream `main` `a66a6974`)

EvoPress is one search algorithm instantiated three times; the mutation differs per instance because
the compression constraint does. Its paper introduces *level-switch mutation* in §3: "randomly
selecting one unit and increasing its compression level. Next, a second unit is sampled until one
with a matching level step size is found, and its compression level is decreased. This approach
ensures that 1) the compression constraint is preserved, and 2) the offspring model maintains high
similarity to the parent" [paper p. 4]. The uniformity assumption is stated earlier: layers are
compressed independently and "the difference between two compression levels should be consistent
across layers. This uniformity simplifies the optimization process, allowing for the free exchange
of compression levels" [paper §3, p. 4].

### 3.1 Depth pruning — `evo_drop_search.py`

- State: two boolean vectors per block (one attention, one MLP) over the same layer list; both
  start with `blocks_to_remove = int(sparsity * n_layers)` dropped [code `:334`, `:355-376`].
  `--drop_entire_block` sets the MLP vector equal to the attention vector [code `:368-369`]; that
  option is off in `scripts/run_drop_search.sh`.
- Mutation [code `:416-453`]: `num_flips = min(randint(1, max_mutations), randint(1, max_mutations))`
  with default `max_mutations = 3` [code `:228`, `:423-425`]; for each flip `remove_type` is drawn
  from {attention, MLP} [code `:427-431`], then a currently kept index in that type is set to
  dropped and a currently dropped index **of the same type** is restored [code `:433-442`];
  duplicates and states failing the legal mask are rejected [code `:447-451`]. When
  `--drop_entire_block` is on, the MLP vector is re-synchronised after the flip [code `:444-445`].
- **No cross-type move, and no attention/MLP split search.** The paper is explicit: "Initially
  remove an equal number of attention and MLP modules. During mutation, we allow compression level
  adjustments only between modules of the same type. We leave it open for future research to remove
  this constraint to allow flexibility in the number of removed attention and MLP modules"
  [paper §4.1, p. 6]. The code's two vectors each keep a fixed count equal to `blocks_to_remove` at
  every generation [code `:334`, `:441-442`] [deduced]. If a run wants fewer attention modules and
  more MLP modules removed, this implementation cannot express it.

### 3.2 Unstructured sparsity — `evo_prune_search.py`

- State: one integer level per pruned linear layer; `parent = [0] * n_layers` [code `:240`]. The
  prunable modules are all seven projection kinds (`q|k|v|o|gate|up|down`), layers of every size
  [code `scripts/run_sparse_gpt.sh`; `prune.py`].
- Mutation [code `:265-298`]: same `min(randint(1,3), randint(1,3))` flip-count [code `:270`]; each
  flip decreases one random layer's level and increases another random layer's level [code
  `:271-291`], only checking that the neighbouring level file exists. There is **no group and no
  type** in the sampling. The equal-step construction is the level ladder: `prune.py` is called with
  `--weights_diff 1000000 --num_levels 8` [code `scripts/run_sparse_gpt.sh`], i.e. each level is
  1M weights in every layer, and the paper says "we used a 'step size' of 1M weights uniformly. This
  approach enables the mutation of compression levels across all layers, independently of their
  size" [paper §4.2, p. 7]. An optional L1 cap on total deviation is checked (`--max_total_deviation`,
  default 99999) [code `:126-131`, `:295-297`].
- **Consequence for the cross-type question.** Because the chromosome has no attention/MLP bit, an
  ordinary level switch that raises an attention projection and lowers an MLP projection *does* move
  weight budget between the two halves of the model. But there is no distinct operator, no type
  totals, and no reporting: it is possible only because the step is the same 1M weights for every
  layer. Once the ladder is type-specific, as ours is, that shortcut disappears.

### 3.3 Quantization — `evo_quant_search.py`

- State: grouped by `--group_rule`, default `"size"` [code `:179-185`], i.e. layers with equal
  weight count share a group; step `step_size` = 1 bit [code `:193-197`]. Paper: "Since different
  layers may have different sizes, we allow swaps only between projections with the same number of
  weights" [paper §4.3, p. 8].
- Mutation, default path [code `:449-479`]: `min(randint(1,3), randint(1,3))` flips; per flip a
  group is drawn proportional to its layer count, one layer's level is decreased and another's in
  the same group increased by `step_size`; duplicates and the parent are rejected [code `:481-483`].
  **Same-size swaps cannot cross attention↔MLP** because those projections have different weight
  counts in the tested models (the attention size groups are q/o and k/v; gate/up/down share the
  MLP size group) [deduced].
- Non-default path `--group_rule none` [code `:393-447`]: flips draw any group, then a while-loop
  decreases levels until `offspring_bits <= target_bits`; rejected if more than 10 level changes or
  if added/removed bits ratio < 0.8. This permits cross-size moves, but as a budget-repair loop over
  bit counts, not as an attention/MLP switch; the paper's setup does not use it.

### 3.4 What EvoPress does not have

- **No crossover.** The paper discusses and rejects it: "Crossover, for instance, is only effective
  if population diversity is preserved … requires allocating resources to less promising regions,
  which slows down the progress" [paper §3, p. 4-5]. The code copies one parent per offspring
  (`random.choice(population)`, `population_size` default 1) [code `evo_drop_search.py:420`,
  `:197`; `evo_prune_search.py:268`; `evo_quant_search.py:389`].
- **No operator switch.** Each script searches one family; the family is chosen by the script, not
  by a gene. The three applications are separate runs, not a hybrid search.
- **Mutation-intensity default.** Appendix B.1/Table 4 ablates the number of mutations and uses
  `min(U1, U2)`, `U1, U2 ~ U(1, 3)` as its default [paper p. 20, Table 4]; the code hard-codes
  exactly that (or exposes it through `--max_mutations`, default 3, in the depth script) [code
  `evo_drop_search.py:228,423-425`; `evo_prune_search.py:270`; `evo_quant_search.py:391`].

---

## 4. DarwinLM (arXiv:2502.07780; upstream `main` `3596da39`)

- **Database and state.** One level per prunable projection module, saved under its full module name
  (e.g. `model.layers.L.self_attn.q_proj`) [code `struct_prune.py:28-43`; `src/struct_pruner.py:143-146`].
  Parent initialised uniformly at `int(target_level)` [code `evo_struct_prune_search.py:388`].
- **Grouping.** `group_layers(model, layer_names, "name")` with the comment "Only allow mutations
  between same type of layers" [code `:373`]; `group_layers` groups by the last dot-separated name
  component [code `src/model_utils.py:371-385`, `:377-378`]. On Llama/Qwen layer names this gives one
  group per projection kind (`q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, …), each across
  all layers. This is *narrower* than the paper's description: "For every mutation, we then sample
  whether to mutate MLPs or attention modules, which means the mutation only happens in the same
  blocks … we never swap sparsity levels between an attention and an MLP module" [paper §3.2, p. 4].
  In code a q_proj level can only swap with another layer's q_proj, not with an o_proj or a gate_proj.
- **Mutation** [code `:416-455`]: `num_flips = min(randint(1,3), randint(1,3))` [code `:419`]; per
  flip a group is drawn with probability proportional to its number of layers [code `:422-426`],
  then one layer in that group is lowered and another raised by `step_size` [code `:429-451`];
  duplicates and the parent are rejected [code `:453-454`]. `step_size` defaults to 1 level [code
  `:269-272`].
- **Why no cross-type move.** The level database is built so that the adjacent-level difference is
  equal in *inference time* within a family, and the paper states "all attention / MLPs employ the
  same step size, but the step size for attention differs from that of MLPs … We maintain target
  sparsity or speedup by increasing and decreasing an equal number of levels during mutation"
  [paper §3.2 "Level Database Generation", p. 6]. Equal-number ±1 is budget-preserving only within a
  step-size family; exchanging an attention step for an MLP step would not be. Together with the p. 4
  quote, this is a direct statement that the attention/MLP split is not searched by mutation.
- **No operator switch, no crossover.** The search is structured pruning only (columns of the output
  matrix, heads for attention; K/V not pruned under GQA) [paper §3.2, p. 5-6]; one parent copied per
  offspring, mutation only [code `:416-455`]. DarwinLM's distinctive selection is *training-aware*
  (each offspring briefly fine-tuned before fitness) [paper §3.2; code `:45-75`, `:457-484`]; that
  is a selection difference, not a mutation difference, and is already out of scope here.

---

## 5. Side-by-side summary of the mutation operators

| Property | Ours | EvoPress depth | EvoPress sparse | EvoPress quant | DarwinLM |
|---|---|---|---|---|---|
| Gene / unit | block: (operator, rung), 48 blocks | attention sub-block and MLP sub-block per layer (boolean dropped) | linear layer level, all 7 projection kinds | linear layer bit-level, grouped by weight count | projection module level, grouped by projection name |
| Within-type switch | rung ±1 on two blocks, same type | swap dropped/kept inside one sub-block type | ±1 level on two arbitrary layers | ±1 step inside one same-size group | ±step_size on two layers, same name group |
| Type/group choice | block type 50/50 | sub-block type 50/50 | none (untyped pool) | group ∝ number of layers in group | group ∝ number of layers in group |
| Swaps per child | clip(Poisson(2),1,3): mean 2.06 | min(U1,U2) on {1,2,3}: mean 1.56 | same, mean 1.56 | same, mean 1.56 | same, mean 1.56 |
| Additional mutations per child | cross-type attempt p = 0.3; operator attempt p = 0.3 | none | none | none | none |
| Attention↔MLP budget move | explicit cross-type move + band repair | none; counts equal and fixed; paper calls relaxing it future work | possible inside an ordinary switch because all layers share a 1M-weight step; untyped, unreported | none by default (same-size swaps); non-default `group_rule none` allows cross-size via bit repair | explicitly excluded ("never swap … attention and an MLP module"); code additionally excludes cross-projection swaps |
| Budget preservation | counted-MAC band; level child checked/redrawn; cross-type child repaired; operator pairing residual ≤17,280 MACs on a child | exact: fixed count per type; ±1 block swap | exact: equal 1M-weight levels | exact: equal bit steps within equal-size group | exact: equal level steps within a step-size group (attention and MLP step sizes differ) |
| Operator switch | yes, same rung, pairing-gated | no | no | no | no |
| Crossover | none | none | none | none | none |
| Fitness | KL to dense, no fine-tuning | KL or PPL | KL or PPL | KL, sparse-KL or PPL | training-aware KL/PPL (small fine-tune per candidate) |

---

## 6. Differences that matter, and why they exist

1. **The cross-type move is forced by the ladder, not borrowed.** EvoPress's level-switch is exact
   because every pool it exchanges within has one step size: dropped blocks, 1M weights, or 1 bit on
   equal-size layers. DarwinLM likewise exchanges equal-sparsity or equal-speed steps within a
   module family. Our counted-MAC ladder has no shared step: 114,688 MACs per attention head versus
   1,290,240 per MLP rung (11.25× at 0.5B, 10.50× at 1.5B). A one-for-one cross-type exchange is
   therefore never budget-neutral, which is why E11 pairs the exchange with the band repair (or would
   need a k-for-1 cost match, the variant rejected on 2026-12-18 in
   `p_cross_ab200_results_2026-12-18.md`). The published methods avoid this problem by not having two
   steps under one budget.
2. **The level switch is the same operator, with different intensity and a different pool.** Ours is
   a rung ±1 swap inside one of two block types, with `clip(Poisson(2),1,3)` swaps per child
   (P(1)=0.313, P(2)=0.313, P(3)=0.373, E=2.06). EvoPress and DarwinLM use `min(U1,U2)` on {1,2,3}
   (P(1)=0.556, P(2)=0.333, P(3)=0.111, E=1.56) — fewer and shorter moves per child. Ours also adds
   two independent attempts (cross-type, operator) at 0.3 each, so a child carries about 2.06 level
   swaps plus 0.6 further attempts before rejections, against 1.56 moves in the published methods.
   This is an exploration/exploitation difference, not a correctness one, and it is already declared
   in Chapter 3 §3.5.4 and `08_SEARCH.md` E12; only the "one swap per child" description of EvoPress
   in E12 is wrong.
3. **The operator switch has no analogue.** Both published methods restrict themselves to one
   compression family per search (EvoPress runs three separate searches; DarwinLM only does structured
   pruning). Searching the operator identity at a fixed rung is unique to this thesis, as Chapter 3
   and E04 already say. Even this switch is not exactly cost-neutral: the paired SVD rank differs from
   the prune entry by up to 6,528 MACs per rung pairing at 0.5B, which is why the operator switch is
   `pairing_ok`-gated and the level switch is checked against the band rather than assumed neutral.
4. **The within-type restriction is not an implementation shortcut we introduced.** EvoPress depth
   pruning and DarwinLM both *require* the restriction for their budget invariant, and both say so.
   EvoPress goes further and names its removal as future work [paper §4.1, p. 6]; DarwinLM states it
   never swaps attention and MLP levels [paper §3.2, p. 4]. Our decision to lift the restriction with
   a separate mutation is the novel part, and the paper trail supports calling it an adaptation.

---

## 7. Findings against our documents

| ID | Location | Current sentence | Verdict / action |
|---|---|---|---|
| P1 | `CSC198_Chapter3_draft.md` §3.5.4 (line 283) | "The cross-type move and the operator switch are this study's additions; the level switch is the published mutation." | **Supported.** No change required. Optionally add the two explicit source statements (`DarwinLM p. 4` "we never swap …"; `EvoPress §4.1 p. 6` leaving the constraint open) so the "they should have a cross-type switch too" question is answered in the text rather than only by this audit |
| P2 | `08_SEARCH.md` E03 basis | "DarwinLM uses the same construction ('increasing and decreasing an equal number of levels')" | **True but incomplete.** The equal-level exchange is within a projection-name group (code) and never attention↔MLP (paper); add that clause. The level-switch classification is unchanged |
| P3 | `08_SEARCH.md` E12 basis | "EvoPress's level-switch mutation applies one swap per child." | **False as written, code and paper.** EvoPress makes one `LevelSwitchMutation` call per offspring (Alg. 1) but draws 1–3 swaps inside it as `min(U1,U2)`, U ∈ {1,3}, E = 1.556; Table 4 ablates this distribution [paper p. 20; code `evo_drop_search.py:228,423`, `evo_prune_search.py:270`, `evo_quant_search.py:391`]. Rewrite as "EvoPress applies one level-switch mutation per child carrying 1–3 swaps (mean 1.56, `min` of two uniform draws); ours applies `clip(Poisson(2),1,3)` with mean 2.06, plus the cross-type and operator attempts, which is a different exploration/exploitation balance and is unvalidated." The conclusion of E12 survives |
| P4 | `08_SEARCH.md` E04 basis | "No published search treats operator identity as a gene." | **Confirmed for EvoPress and DarwinLM only** (neither has an operator switch). The broader "no published search" claim is not tested by this audit; scope it to the two sources cited here or leave `[unverified]` for the rest |
| P5 | `15_SOURCE_REGISTER.md` rows 17, 38 | "cost is kept invariant by construction … 'a second unit is sampled until one with a matching level step size is found …'" | **Accurate for EvoPress/DarwinLM**, but do not carry "by construction" to our hybrid level switch: with paired prune/SVD operators it has a measured residual up to 17,280 MACs on a child (0.0035 pp) [prior, `evolutionary_search_audit_2026-12-17.md` §M1]. Chapter 3 §3.5.4 already qualifies ours; the audit trail has the number |
| P6 | `CSC198_Chapter3_draft.md` §3.5.4 (line 226) | "level-switch mutation (Sieberling et al., 2024; Tang et al., 2025), extended with an operator gene and a mutation that moves budget between block types" | **Supported with one nuance worth a footnote.** EvoPress's unstructured-sparsity search has no attention/MLP partition at all (all 7 projection kinds, uniform 1M-weight steps), so its ordinary level switch can move weight budget between attention and MLP layers implicitly. EvoPress depth pruning fixes the split and leaves cross-type as future work; DarwinLM forbids it. The distinction that matters for the thesis is "a distinct mutation and a reported split", which only ours has |

---

## 8. Reproducing this audit

```bash
cd C:/Users/joshua/vsjycode/thesis-evolutionary-pruning
# reference repositories used here (scratch is gitignored)
git -C scratch/refs/EvoPress rev-parse HEAD        # a66a6974e91d27ede9043f07f885709732a9a9b1
git -C scratch/refs/DarwinLM rev-parse HEAD        # 3596da3973224da83255363a4fbe6757d569dc8c
# clauses cited above
sed -n '416,455p' scratch/refs/EvoPress/evo_drop_search.py       # depth mutation
sed -n '265,298p'  scratch/refs/EvoPress/evo_prune_search.py     # sparse mutation
sed -n '386,483p'  scratch/refs/EvoPress/evo_quant_search.py     # quant mutation
sed -n '416,455p'  scratch/refs/DarwinLM/evo_struct_prune_search.py
sed -n '371,385p'  scratch/refs/DarwinLM/src/model_utils.py      # group_layers
# paper quotes were extracted with
pdftotext -layout docs/misc/sources/EvoPress-...2410_14649.pdf scratch/refs/txt/evopress.txt
pdftotext -layout docs/misc/sources/DarwinLM-...2502_07780.pdf scratch/refs/txt/darwinlm.txt
```

Mutation-intensity arithmetic (`[deduced]`, computed for this audit):

```python
# ours: clip(Poisson(2), 1, 3) -> P(1)=P(2)=0.3130, P(3)=0.3739, E=2.061
# EvoPress / DarwinLM: min(U1, U2), U ~ U{1,2,3} -> P(1)=5/9=0.5556, P(2)=3/9=0.3333,
#                      P(3)=1/9=0.1111, E=1.556
```

**Not verified here.** No EvoPress or DarwinLM search was run; no GPU experiment was involved. The
EvoPress sparse-ladder claim uses the shipped `run_sparse_gpt.sh` (`WEIGHTS_DIFF=1000000`) and the
paper's §4.2 statement; a different ladder or `--weights_diff` would change it. The DarwinLM
implementation-versus-paper grouping difference (projection name vs attention/MLP) is read from
`src/model_utils.py:371-385` and the layer-name regex in `scripts/ziplm_llama2-7B.sh`; it was not
checked against an actual saved database.
